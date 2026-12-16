"""Run one outer fold. Each completed trial is persisted before starting another."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from torch.nn import functional as F
from model import PaperKAN

SPACE = dict(
    lr=[1e-4, 3e-4, 8e-4],
    batch_size=[128, 256, 512],
    hidden_dim=[128, 256, 384],
    latent_dim=[32, 64, 96],
    head_dim=[64, 128, 192],
    dropout=[0.05, 0.1, 0.2, 0.3],
    alpha=[0.0, 0.02, 0.05, 0.1, 0.2],
    weight_decay=[0.0, 1e-6, 1e-5, 1e-4],
    grid_size=[3, 5],
)
NETWORK = ["hidden_dim", "latent_dim", "head_dim", "dropout", "grid_size"]
THRESHOLDS = np.linspace(0.25, 0.75, 51)


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(file):
    with file.open("rb") as handle:
        h = hashlib.sha256()
        for buf in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(buf)
        return h.hexdigest()


def best_threshold(y, p):
    flag = p[:, None] >= THRESHOLDS
    f1 = 2 * (flag * y[:, None]).sum(0) / (flag.sum(0) + y.sum()).clip(min=1)
    j = int(f1.argmax())
    return float(f1[j]), float(THRESHOLDS[j])


def fold_stats(matrix, indices):
    # Accumulate moments in chunks to bound peak memory for wide panels.
    sums = torch.zeros(matrix.shape[1], device=matrix.device, dtype=torch.float64)
    counts, squares = torch.zeros_like(sums), torch.zeros_like(sums)
    for part in indices.split(256):
        x = matrix.index_select(0, part)
        counts += torch.isfinite(x).sum(0)
        x = torch.nan_to_num(x)
        sums += x.sum(0, dtype=torch.float64)
        squares += x.square().sum(0, dtype=torch.float64)
    mu = sums / counts.clamp_min(1)
    std = (squares / counts.clamp_min(1) - mu.square()).clamp_min(0).sqrt()
    return mu.float(), torch.where(std < 1e-6, 1.0, std).float()


class Run:
    def __init__(self, location, trait, mods, fold, device, seed, smoke=False):
        self.device = device
        self.cuda = str(device).startswith("cuda")
        self.seed, self.smoke = seed, smoke
        info = json.loads((location / "manifest.json").read_text())
        self.ds = info["cohort"]
        self.binary = self.ds in ("ALS", "AD")
        self.epochs = 2 if smoke else (60 if self.binary else 80)
        self.ntrials, self.members = (1, 1) if smoke else (12, 3)
        labels = pd.read_csv(location / "targets.csv")
        self.y = labels[trait].to_numpy(dtype=np.float32)
        ix = labels.fold.to_numpy()
        assert len(ix) == info["n"] and set(ix) == set(range(1, 6))
        self.train = np.flatnonzero(np.isfinite(self.y) & (ix != fold))
        self.test = np.flatnonzero(np.isfinite(self.y) & (ix == fold))
        if self.binary:
            assert set(self.y[self.train]) == {0, 1}
        if smoke:
            self.train = np.random.default_rng(seed).permutation(self.train)[:384]
        self.x, self.dim = {}, {}
        for name in mods.split("+"):
            arr = np.load(location / f"{name}.npy", mmap_mode="c")
            assert arr.shape == (len(ix), info["widths"][name]) and arr.dtype == np.float32
            assert hashlib.sha256(memoryview(arr)).hexdigest() == info["sha256"][name]
            self.x[name] = torch.from_numpy(arr).to(device)
            self.dim[name] = arr.shape[1]
        self.values = torch.as_tensor(self.y, device=device)
        self.config = dict(
            regression=not self.binary,
            dataset=self.ds,
            trait=trait,
            input=mods,
            outer=fold,
            seed=seed,
            dims=self.dim,
            train=len(self.train),
            test=len(self.test),
            manifest=digest(location / "manifest.json"),
            targets=digest(location / "targets.csv"),
            code={p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name("model.py")]},
            smoke=smoke,
            torch=str(torch.__version__),
            optuna=optuna.__version__,
            device_type="cuda" if self.cuda else "cpu",
            gamma=0.98,
            trials=self.ntrials,
            members=self.members,
            max_epochs=self.epochs,
            patience=10,
            search=SPACE,
        )
        self.stats = {}

    def prepare(self, tr, key):
        indices = torch.as_tensor(tr, device=self.device)
        if key not in self.stats:
            self.stats[key] = {m: fold_stats(x, indices) for m, x in self.x.items()}
        return indices, self.stats[key]

    def batch(self, indices, stats):
        return {
            m: torch.nan_to_num((x.index_select(0, indices) - stats[m][0]) / stats[m][1])
            for m, x in self.x.items()
        }

    def fit(self, tr, ev, params, seed, key, epochs=None):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        net = PaperKAN(self.dim, regression=not self.binary, **{k: params[k] for k in NETWORK}).to(
            self.device
        )
        optimizer = torch.optim.Adam(
            net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"], fused=self.cuda
        )
        schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98)
        indices, stats = self.prepare(tr, key)
        valid = torch.as_tensor(ev, device=self.device)
        a, b = (0.0, 1.0) if self.binary else (float(self.y[tr].min()), float(np.ptp(self.y[tr])))
        if b <= 0:
            raise ValueError("constant training response")
        y = (self.values - a) / b
        best, at, saved = -np.inf, 0, None
        size = int(params["batch_size"])
        for epoch in range(1, (epochs or self.epochs) + 1):
            net.train()
            shuffled = indices[torch.randperm(len(tr), device=self.device)]
            for rows in shuffled.split(size):
                batch = self.batch(rows, stats)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda):
                    pred, rec, _ = net(batch, reconstruct=params["alpha"] > 0)
                    fn = F.binary_cross_entropy_with_logits if self.binary else F.mse_loss
                    loss = fn(pred, y[rows]) + params["alpha"] * rec
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            schedule.step()
            if epochs and epoch != epochs:
                continue
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda):
                logits = torch.cat(
                    [net(self.batch(rows, stats), reconstruct=False)[0] for rows in valid.split(size)]
                )
                p = (logits.sigmoid() if self.binary else logits * b + a).cpu().numpy()
            if not np.isfinite(p).all():
                raise FloatingPointError("nonfinite prediction")
            if epochs:
                return p
            score = best_threshold(self.y[ev], p)[0] if self.binary else r2_score(self.y[ev], p)
            if score > best:
                best, at, saved = score, epoch, p
            if epoch - at >= 10:
                break
        return float(best), at, saved

    def run(self, dest):
        dest.mkdir(parents=True, exist_ok=True)
        config = dest / "config.json"
        if config.exists() and json.loads(config.read_text()) != self.config:
            raise ValueError(f"Configuration changed for {dest}. Use a new output directory.")
        write(config, self.config)
        if (dest / "metrics.json").exists():
            return
        splitter = StratifiedKFold if self.binary else KFold
        cv = splitter(n_splits=3, shuffle=True, random_state=self.seed)
        folds = [(self.train[a], self.train[b]) for a, b in cv.split(self.train, self.y[self.train])]
        for i in range(self.ntrials):
            file = dest / f"trial_{i:02d}.json"
            if file.exists():
                continue
            # Rebuild the in-memory study to make trial-wise restart deterministic.
            sampler = optuna.samplers.TPESampler(seed=self.seed + 100 + i, n_startup_trials=6)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            for j in range(i):
                prev = json.loads((dest / f"trial_{j:02d}.json").read_text())
                study.add_trial(
                    optuna.trial.create_trial(
                        params=prev["params"],
                        value=prev["score"],
                        distributions={
                            k: optuna.distributions.CategoricalDistribution(v) for k, v in SPACE.items()
                        },
                    )
                )
            trial = study.ask()
            params = {k: trial.suggest_categorical(k, v) for k, v in SPACE.items()}
            scores, epochs, probs, truth = [], [], [], []
            start = time.time()
            for f, (tr, va) in enumerate(folds):
                score, epoch, p = self.fit(tr, va, params, self.seed + 1000 * i + f, f)
                scores.append(score)
                epochs.append(epoch)
                probs.append(p)
                truth.append(self.y[va])
            th = best_threshold(np.concatenate(truth), np.concatenate(probs))[1] if self.binary else None
            write(
                file,
                dict(
                    score=float(np.mean(scores)),
                    inner=scores,
                    epochs=epochs,
                    params=params,
                    threshold=th,
                    seconds=time.time() - start,
                ),
            )
            print(dest, i, scores, epochs, round(time.time() - start, 1), flush=True)
        history = [json.loads((dest / f"trial_{i:02d}.json").read_text()) for i in range(self.ntrials)]
        best = max(history, key=lambda v: v["score"])
        n_epochs = int(np.median(best["epochs"]))
        seeds = [self.seed + 50000 + 97 * i for i in range(self.members)]
        preds = [
            self.fit(self.train, self.test, best["params"], s, "all", epochs=n_epochs) for s in seeds
        ]
        p = np.mean(preds, axis=0)
        y = self.y[self.test]
        if self.binary:
            hard = p >= best["threshold"]
            metrics = dict(
                F1=f1_score(y, hard),
                accuracy=accuracy_score(y, hard),
                precision=precision_score(y, hard, zero_division=0),
                recall=recall_score(y, hard),
                AUROC=roc_auc_score(y, p),
            )
        else:
            span = float(np.ptp(self.y[self.train]))
            metrics = dict(
                R2=r2_score(y, p),
                MSE=mean_squared_error(y, p),
                MSE_normalized=mean_squared_error(y, p) / span**2,
                PCC=float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else None,
            )
        np.savez_compressed(dest / "predictions.npz", rows=self.test, truth=y, pred=p, members=preds)
        write(
            dest / "metrics.json",
            dict(metrics=metrics, selected=best, refit_epochs=n_epochs, seeds=seeds),
        )
        print("DONE", dest, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["data", "out", "trait", "mods"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--seed", type=int, default=1521024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(1)
    obj = Run(Path(args.data), args.trait, args.mods, args.fold, args.device, args.seed, args.smoke)
    obj.run(Path(args.out))
