# 06. Train the KANG2P phenotype prediction model

Use [train.py](train.py) and [model.py](model.py) for within-cohort prediction
with **feature-wise softmax fusion**. The model accepts genotype features (G),
predicted expression (PE) and predicted protein abundance (PP). It supports
binary classification for ALS and AD and regression for quantitative traits.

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

## GPU demo

Run these commands from the **repository root** with a CUDA-enabled build of
PyTorch and an NVIDIA GPU that supports bfloat16. The tested environment used
Python 3.10, PyTorch 2.6.0 with CUDA 12.4 and an NVIDIA A100.

```bash
python -m pip install -r requirements/phenotype.txt
export CUDA_VISIBLE_DEVICES=0
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))'
python demo_data/prepare_demo.py
python workflows/06_Train_phenotype_prediction_model/train.py \
  --data outputs/softmax_demo/inputs --trait Grain_yield --mods G+PE \
  --fold 1 --device cuda:0 --smoke --out outputs/softmax_demo/fold_1
```

Set `CUDA_VISIBLE_DEVICES` to the physical GPU you want to use. The single
visible GPU is addressed as `cuda:0` inside the process.

[prepare_demo.py](../../demo_data/prepare_demo.py) converts the
[synthetic rice data](../../demo_data/README.md) into two input matrices
with 20 genotype and 10 predicted-expression columns. It checks sample
alignment and the five predefined splits. Fold 1 uses 48 training and 12 test
samples. The short run uses three inner folds, one trial, at most two epochs
and one refit.

Verify that `outputs/softmax_demo/fold_1/config.json` records
`"device_type": "cuda"` and that `metrics.json` contains the outer scores.
These simulated data are for testing the installation only.

## Prepare a cohort and run a full outer fold

Use the same sample order in every input file. Align individuals by identifier
before removing identifier columns. The training script cannot detect a row
permutation from matrix dimensions alone.

| File | Required contents |
| --- | --- |
| `targets.csv` | An integer `fold` column with values 1 through 5 and a numeric column named by `--trait`. Leave missing targets blank. |
| `G.npy`, `PE.npy`, `PP.npy` | One C-contiguous float32 matrix per active modality. Rows are individuals and columns are features. Encode missing values as NaN. |
| `manifest.json` | `cohort`, sample count `n`, and dictionaries `widths` and `sha256` keyed by modality. Hash the matrix bytes in C order, excluding the NumPy file header, as in [prepare_demo.py](../../demo_data/prepare_demo.py). |

The exact cohort names `AD` and `ALS` select binary classification. Use labels
0 and 1 with both classes represented in each fold. Other cohort names select
regression. For example, to evaluate all three inputs in one AD fold, replace
the paths below with your own directories.

```bash
python workflows/06_Train_phenotype_prediction_model/train.py \
  --data /path/to/AD --trait AD --mods G+PE+PP \
  --fold 1 --seed 42 --device cuda:0 --out /path/to/results/AD/G+PE+PP/fold_1
```

GPU training uses bfloat16 autocast.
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
