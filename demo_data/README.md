# KANG2P demo data

This directory contains a small, deterministic synthetic dataset for checking
the KANG2P softmax phenotype prediction workflow without downloading controlled or
external biological data.

The `plant/Rice18K` fixture contains 60 synthetic samples:

- `X.txt`: 20 genotype features coded as 0, 1, or 2;
- `PE.txt`: 10 genetically anchored predicted-expression features;
- `Grain_yield.txt`: one synthetic quantitative trait;
- `outer_fold_*_train_IDs.txt` and `outer_fold_*_test_IDs.txt`: five
  non-overlapping outer folds.

## GPU demo

With the [workflow 06 dependencies](../requirements/phenotype.txt) installed,
run the following commands from the repository root on a CUDA GPU with
bfloat16 support.

```bash
python demo_data/prepare_demo.py
CUDA_VISIBLE_DEVICES=0 python workflows/06_Train_phenotype_prediction_model/train.py \
  --data outputs/softmax_demo/inputs --trait Grain_yield --mods G+PE \
  --fold 1 --device cuda:0 --smoke --out outputs/softmax_demo/fold_1
```

[prepare_demo.py](prepare_demo.py) verifies row order and split membership
before writing the matrices, targets and manifest. The original text files
stay unchanged. See the [training guide](../workflows/06_Train_phenotype_prediction_model/README.md)
for the expected outputs. The simulated scores have no biological interpretation.
