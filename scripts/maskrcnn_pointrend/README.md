# PointRend Optuna Hyperparameter Optimization (B200)

Bayesian hyperparameter optimization for grape peduncle instance segmentation using Detectron2 with PointRend, optimized for NVIDIA B200 (192 GB HBM3e).

## Structure

```
detectron2/
  train_validate/
    optuna_pointrend_optimized.py       # Optuna search (200 trials)
    train_detectron2.py                 # Training script (called per trial)
    config_detectron2.yaml              # Base Detectron2 configuration
    submit_optuna_pointrend_optimized.slurm  # SLURM submission
  test/
    test_detectron2.py                  # Evaluation on test set
    submit_test_pointrend_trial_013.sh  # Test SLURM submission
    config.yaml                         # Test config
```

## Search Space

| Parameter | Range |
|-----------|-------|
| Resolution strategy | traditional [800, 1333] or dataset-optimized [1024, 1800] |
| Anchor strategy | standard COCO or peduncle-optimized (scaled for training res) |
| Batch size | 4 -- 16 |
| Base LR | 5e-5 -- 5e-3 (log) |
| Optimizer | AdamW, SGD |
| LR scheduler | StepLR, CosineAnnealing, Polynomial |
| ROI batch size | 32 -- 256 |
| PointRend subdivision points | 196 -- 1000 |
| PointRend importance sample ratio | 0.1 -- 0.9 |

12,000 max iterations per trial, early stopping patience 6 (eval every 750 iters).

## Usage

```bash
# Submit Optuna search to SLURM
sbatch scripts/detectron2/train_validate/submit_optuna_pointrend_optimized.slurm

# Or run directly
python scripts/detectron2/train_validate/optuna_pointrend_optimized.py

# Evaluate best model on test set
sbatch scripts/detectron2/test/submit_test_pointrend_trial_013.sh
```

## Output

Each trial produces:
- Trial config YAML
- Training logs and checkpoints
- `optuna_metrics.json` with segm AP, bbox AP, loss components, and timing

Results are stored in `optuna_pointrend_b200/` with an SQLite database for Optuna study persistence.
