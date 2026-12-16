# 06. Train the KANG2P phenotype prediction model

Use [train.py](train.py) and [model.py](model.py) for within-cohort prediction
with **feature-wise softmax fusion**. The model accepts genotype features (G),
predicted expression (PE) and predicted protein abundance (PP). It supports
binary classification for ALS and AD and regression for quantitative traits.

| Entry point | Fusion | Prediction head |
| --- | --- | --- |
| [train.py](train.py) | Softmax across active modalities at each latent feature, followed by a weighted sum | Two FourierKAN layers |
| [dualkan_gated_fusion.py](dualkan_gated_fusion.py) (legacy) | Two sigmoid gates followed by concatenation of five vectors | Fourier or spline KAN |

## How the softmax model works

Each active modality has its own encoder, projection and reconstruction decoder.
For example, `--mods G+PE+PP` creates three separate branches. All columns in
each supplied matrix enter its encoder. The driver reads the input widths from
the manifest and checks them against the matrices.

[PaperKAN.fuse](model.py) stacks the projected embeddings into a tensor of
shape `[batch, modalities, latent_dim]`. A linear map of the flattened projections
produces one score per modality and latent feature. The gate applies
`softmax(dim=1)`, so the weights for each feature sum to one across modalities.
The weighted sum has width `latent_dim`. With one modality, its projection
passes directly to the head with unit weight. For classification, a sigmoid
converts the final logit to a probability.

The prediction loss is binary cross-entropy with logits for classification
and mean squared error (MSE) for regression. Each decoder uses self-attention
over eight groups of hidden units within an individual. Training adds
`alpha` times the mean of the per-modality reconstruction MSEs to the
prediction loss. When `alpha` is zero, training skips the decoders.

## Run a CPU check with the included demo

Run the commands below from the **repository root** in a Python environment.
The following versions were tested with Python 3.10.

```bash
python -m pip install numpy==2.2.6 pandas==2.3.3 scikit-learn==1.7.2 optuna==4.9.0 torch==2.6.0
```

This example converts the [synthetic rice data](../../demo_data/README.md)
to the format used by `train.py`. It preserves the supplied test folds and
checks the sample order. The demo contains 60 simulated lines, 20 genotype
columns and 10 predicted-expression columns.

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

src = Path("demo_data/plant/Rice18K")
dst = Path("outputs/softmax_demo/inputs")
dst.mkdir(parents=True, exist_ok=True)
targets = pd.read_csv(src / "Grain_yield.txt", sep="\t", index_col="ID")
assert targets.index.is_unique
targets["fold"] = 0
for k in range(1, 6):
    ids = (src / f"outer_fold_{k}_test_IDs.txt").read_text().split()
    assert len(ids) == len(set(ids)) and targets.loc[ids, "fold"].eq(0).all()
    targets.loc[ids, "fold"] = k
assert targets["fold"].between(1, 5).all()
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
PY

python workflows/06_Train_phenotype_prediction_model/train.py \
  --data outputs/softmax_demo/inputs --trait Grain_yield --mods G+PE \
  --fold 1 --device cpu --smoke --out outputs/softmax_demo/fold_1
```

Check `outputs/softmax_demo/fold_1/metrics.json` for the result. The
`--smoke` option limits the run to one trial, two epochs and one refit.
Use these scores only to verify the installation.

## Prepare a cohort and run a full outer fold

Use the same sample order in every input file. Align individuals by identifier
before removing identifier columns. The training script cannot detect a row
permutation from matrix dimensions alone.

| File | Required contents |
| --- | --- |
| `targets.csv` | An integer `fold` column with values 1 through 5 and a numeric column named by `--trait`. Leave missing targets blank. |
| `G.npy`, `PE.npy`, `PP.npy` | One C-contiguous float32 matrix per active modality. Rows are individuals and columns are features. Encode missing values as NaN. |
| `manifest.json` | `cohort`, sample count `n`, and dictionaries `widths` and `sha256` keyed by modality. Hash the matrix bytes in C order, excluding the NumPy file header, as in the demo. |

The exact cohort names `AD` and `ALS` select binary classification. Use labels
0 and 1 with both classes represented in each fold. Other cohort names select
regression. For example, to evaluate all three inputs in one AD fold, replace
the paths below with your own directories.

```bash
python workflows/06_Train_phenotype_prediction_model/train.py \
  --data /path/to/AD --trait AD --mods G+PE+PP \
  --fold 1 --seed 42 --device cuda:0 --out /path/to/results/AD/G+PE+PP/fold_1
```

Use `--device cpu` for CPU training. GPU training uses bfloat16 autocast.
Repeat for folds 1 through 5, using a separate output directory for every
cohort, trait, modality combination and fold. Record each seed. The example
seed is illustrative. An identical command resumes from saved trials or
returns immediately if the fold is complete.

## Model selection and outputs

- Each outer training set is split into three inner folds. Optuna evaluates
  12 configurations from `SPACE` in [train.py](train.py). Selection maximizes
  mean inner F1 for classification or predictive R² for regression.
- The driver fits imputation and scaling on each training partition. Regression
  targets are scaled to the training range and predictions are converted back
  to the original units. Upstream feature selection is separate. When it uses
  phenotype labels, its training partitions must also be checked for leakage.
- Training uses Adam with exponential learning-rate decay (0.98 per epoch),
  a gradient norm cap of 1 and early stopping after 10 epochs without
  improvement. The epoch limits are 60 for classification and 80 for regression.
- The classification threshold is selected from pooled inner validation
  predictions for the winning configuration. Three refits on the outer
  training set use the median selected epoch count. The driver averages
  predictions before scoring the held-out fold.

`config.json` records input dimensions, checksums and training settings.
`trial_*.json` stores inner validation scores and hyperparameters.
`metrics.json` contains the selected trial, refit seeds and outer scores.
Keep `predictions.npz` private because it contains individual row indices,
labels and predictions.

## Legacy DualKAN crop workflow

The earlier [crop launcher](run_all_crops.sh) calls
[dualkan_gated_fusion.py](dualkan_gated_fusion.py). It uses two encoders,
fold-specific feature selection and sigmoid gates. It reads the original
text files directly. To run its synthetic demo from the repository root, use

```bash
python -m pip install -r requirements/dualkan.txt
python workflows/06_Train_phenotype_prediction_model/dualkan_gated_fusion.py \
  --data_root demo_data/plant --datasets Rice18K --trait Rice18K:Grain_yield \
  --output_dir outputs/reviewer_demo --device cpu --disable_amp \
  --force_random_search --head_type fourier --smoke
```

For a full legacy run, set the data path and available GPU IDs.

```bash
DATA_ROOT=/secure/plant GPU_LIST=0,1,2,3 HEAD_TYPE=fourier N_TRIALS=12 \
  bash workflows/06_Train_phenotype_prediction_model/run_all_crops.sh
```

Set `TASK_LIST=Rice18K:Grain_yield` to select one legacy task. The legacy
workflow saves checkpoints, feature selections and an aggregated summary.
