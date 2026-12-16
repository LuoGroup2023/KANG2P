"""Convert the bundled synthetic rice fixture to workflow 06 inputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    src = Path(__file__).resolve().parent / "plant" / "Rice18K"
    dst = src.parents[2] / "outputs" / "softmax_demo" / "inputs"
    dst.mkdir(parents=True, exist_ok=True)
    targets = pd.read_csv(src / "Grain_yield.txt", sep="\t", index_col="ID")
    assert targets.index.is_unique
    targets["fold"] = 0
    for k in range(1, 6):
        ids = (src / f"outer_fold_{k}_test_IDs.txt").read_text().split()
        train = (src / f"outer_fold_{k}_train_IDs.txt").read_text().split()
        assert len(ids) == len(set(ids)) and targets.loc[ids, "fold"].eq(0).all()
        assert len(train) == len(set(train)) and set(train) == set(targets.index) - set(ids)
        targets.loc[ids, "fold"] = k
    assert set(targets["fold"]) == set(range(1, 6))
    targets.to_csv(dst / "targets.csv", index=False)

    meta = {"cohort": "Rice18K", "n": len(targets), "widths": {}, "sha256": {}}
    for name, file in [("G", "X.txt"), ("PE", "PE.txt")]:
        frame = pd.read_csv(src / file, sep="\t", index_col="ID")
        assert frame.index.equals(targets.index)
        x = np.ascontiguousarray(frame.to_numpy(), dtype=np.float32)
        np.save(dst / f"{name}.npy", x)
        meta["widths"][name] = x.shape[1]
        meta["sha256"][name] = hashlib.sha256(memoryview(x)).hexdigest()
    (dst / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"Prepared {len(targets)} synthetic samples in {dst}")


if __name__ == "__main__":
    main()
