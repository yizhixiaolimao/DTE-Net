# DTE: Adaptive Dual-Stream Learning for Class-Imbalanced Semi-Supervised Medical Image Segmentation

This repository contains the official PyTorch implementation of **DTE** and the data splits used in our Synapse and AMOS experiments.

## Model overview

DTE uses a shared encoder to extract features from labeled and unlabeled volumes. The two streams exchange feature patches through a random swap mask. To address class imbalance, DTE uses distance-weighted estimates of false positives and false negatives to adjust the loss for each class.

[![DTE architecture showing the shared encoder, patch exchange, dual decoders, and distance-aware class reweighting](img/fig2.png)](img/fig2.pdf)

*The top panel shows the two training streams. The lower panels show how DTE computes class weights from segmentation errors.* [View the full-resolution PDF](img/fig2.pdf)

## Data preparation

1. Download Synapse or AMOS from the dataset's official website.
2. Set `base_dir` and `save_dir` for your dataset in [config.py](DTE/code/utils/config.py). Check the paths in the corresponding preprocessing script before running it.
3. Set `snapshot_path` in the training script to a writable location. Use separate directories for each experiment and seed to avoid overwriting checkpoints.

| Dataset | Preprocessing | Data splits | Training script |
| --- | --- | --- | --- |
| Synapse | [preprocess.py](DTE/code/data/preprocess.py) | [Synapse splits](DTE/code/data/synapse_splits/) | [train_synapse.py](DTE/code/train_synapse.py) |
| AMOS | [preprocess_amos.py](DTE/code/data/preprocess_amos.py) | [AMOS splits](DTE/code/data/amos_splits/) | [train_amos.py](DTE/code/train_amos.py) |

## Training and evaluation

The commands below use the default data splits for each dataset and specify the training schedules and random seeds used in our experiments.

| Dataset | Default labeled fraction | `max_epoch` | `base_lr` | Random seeds |
| --- | ---: | ---: | ---: | --- |
| Synapse | 10% | 1500 | 0.05 | 0, 1, 666 |
| AMOS | 5% | 500 | 0.03 | 0 |

Both datasets share the following hyperparameters.

```python
batch_size = 2
num_workers = 2
beta = 0.4
ema_w = 0.99
cps_w = 10
cps_rampup = True
consistency_rampup = None
```

From the repository root, change to the training directory.

```bash
cd DTE/code
```

### Synapse

Run one experiment per seed. The script defaults to `max_epoch=2125`, so each command sets it to `1500` to match our experiments.

```bash
python train_synapse.py --max_epoch 1500 --base_lr 0.05 --seed 0
python train_synapse.py --max_epoch 1500 --base_lr 0.05 --seed 1
python train_synapse.py --max_epoch 1500 --base_lr 0.05 --seed 666
```

### AMOS

```bash
python train_amos.py --max_epoch 500 --base_lr 0.03 --seed 0
```

### Checkpoint selection and testing

Each training script saves the checkpoint with the highest validation Dice score to `ckpts/best_model.pth` under `snapshot_path`. When training finishes, the script automatically reloads that checkpoint and evaluates it on the test set.
