import os
import json
import subprocess
import optuna

# optimizer is fixed to AdamW from RTX6000 best (trial_81, fitness=0.675)
_FIXED_OPTIMIZER = 'AdamW'


# B200 (192 GB HBM3e) safe batch ranges per resolution under AMP.
# Anchored on a constant pixel-batch budget so no trial is immediately
# OOM-pruned. Reference: img=1024 batch=64 ≈ 67M pixels fits comfortably.
# Upper bounds leave ~20% headroom for activations/optimizer state.
# T3 detectron2 sweep confirmed up to 2823px on B200; YOLO26x-seg has
# heavier per-pixel activation memory than PointRend, so cap at 2560.
BATCH_RANGES = {
    1024: (8, 24),    # smoke peak: 138,766 MB (76%) — kept, has headroom
    1280: (6, 14),    # smoke peak at b=16 was 181,740 MB (99%); b=14 ≈ 159k (87%)
    1536: (4, 8),     # smoke peak at b=10 was 180,500 MB (99%); b=8 ≈ 144k (79%)
    2048: (2, 5),     # smoke peak at b=6 was 182,028 MB (100%); b=5 ≈ 152k (83%)
    2560: (2, 3),     # smoke peak at b=4 was 182,614 MB (100%); b=3 ≈ 137k (75%)
}


def objective(trial):
    """
    Narrowed search space informed by RTX6000 best (trial_81, fitness=0.675).

    Fixed: optimizer=AdamW

    Active search (5 params, re-centred for B200 batch scale):
      img_size     — categorical over [1024, 1280, 1536, 2048, 2560]
      batch_size   — conditional on img_size (BATCH_RANGES); keeps pixel-batch
                     budget constant so no trial is immediately OOM-pruned
      lr0          — log-uniform [1e-5, 5e-3] (re-centred for B200 batch scale)
      dropout      — narrowed around RTX6000 best (0.115): [0.05, 0.25]
      weight_decay — narrowed around RTX6000 best (2.3e-5): [1e-6, 1e-4]
    """
    img_size = trial.suggest_categorical('img_size', list(BATCH_RANGES.keys()))
    bmin, bmax = BATCH_RANGES[img_size]

    params = {
        'img_size':     img_size,
        'batch_size':   trial.suggest_int('batch_size', bmin, bmax),
        'lr0':          trial.suggest_float('lr0', 1e-5, 5e-3, log=True),
        'dropout':      trial.suggest_float('dropout', 0.05, 0.25),
        'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-4, log=True),
    }

    # Construct output directory for this trial
    trial_dir = f"optuna_trials/trial_{trial.number}"
    os.makedirs(trial_dir, exist_ok=True)

    # Build command to run training script
    command = [
        "python", "scripts/yolo26xseg/train_validate/train_val_yolo26x-seg.py",
        "--data", "data/annotations/yolo26x-seg/data.yaml",
        "--output-dir", trial_dir,
        "--model", "yolo26x-seg.pt",
        "--epochs", "100",
        "--batch-size", str(params['batch_size']),
        "--optimizer", _FIXED_OPTIMIZER,
        "--dropout", str(params['dropout']),
        "--lr0", str(params['lr0']),
        "--weight-decay", str(params['weight_decay']),
        "--img-size", str(params['img_size']),
        "--patience", "15",
        "--workers", "16",
        "--amp",
        "--rect",
        "--device", "0"
    ]

    # Run training
    try:
        subprocess.run(command, check=True, timeout=3600 * 4)  # 4-hour per-trial wall-time guard
    except subprocess.TimeoutExpired:
        print(f"Trial {trial.number} timed out")
        raise optuna.TrialPruned("timeout")
    except subprocess.CalledProcessError as e:
        # OOM-killed processes show up as rc=-9 (SIGKILL) or rc=137 (128+9).
        # Treat these as TrialPruned so TPE doesn't learn "fitness=0" for the
        # whole region — they're capacity failures, not bad hyperparameters.
        # Real training failures (rc=1, etc.) still get fitness=0 so the
        # optimizer learns to avoid those configs.
        rc = e.returncode
        if rc in (-9, 137):
            print(f"Trial {trial.number} OOM-killed (rc={rc}) — marking as pruned")
            raise optuna.TrialPruned(f"OOM (rc={rc})")
        print(f"Training failed for trial {trial.number} (rc={rc})")
        return 0.0

    # Search for metrics.json in multiple possible locations
    possible_paths = [
        # Direct path
        os.path.join(trial_dir, "metrics.json"),
        # SLURM subdirectory with current job ID
        os.path.join(trial_dir, f"slurm_job_{os.environ.get('SLURM_JOB_ID', 'unknown')}", "metrics.json"),
    ]
    
    # Also check for any slurm_job_* subdirectories that might exist
    if os.path.exists(trial_dir):
        for item in os.listdir(trial_dir):
            item_path = os.path.join(trial_dir, item)
            if os.path.isdir(item_path) and item.startswith("slurm_job_"):
                possible_paths.append(os.path.join(item_path, "metrics.json"))
    
    # Try to find metrics.json in any of the possible locations
    metrics_path = None
    for path in possible_paths:
        if os.path.exists(path):
            metrics_path = path
            print(f"Found metrics.json for trial {trial.number} at: {path}")
            break
    
    if metrics_path is None:
        print(f"Warning: metrics.json not found for trial {trial.number} in any of these locations:")
        for path in possible_paths:
            print(f"  - {path}")
        # List what's actually in the trial directory
        if os.path.exists(trial_dir):
            print(f"Contents of {trial_dir}:")
            for item in os.listdir(trial_dir):
                item_path = os.path.join(trial_dir, item)
                if os.path.isdir(item_path):
                    print(f"  DIR: {item}/")
                    # List subdirectory contents
                    try:
                        sub_items = os.listdir(item_path)
                        for sub_item in sub_items[:5]:  # Limit to first 5 items
                            print(f"    - {sub_item}")
                        if len(sub_items) > 5:
                            print(f"    ... and {len(sub_items) - 5} more items")
                    except:
                        pass
                else:
                    print(f"  FILE: {item}")
        return 0.0

    try:
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        
        # Use the 'fitness' score as the primary objective, which is mask_map for segmentation
        fitness_value = metrics.get("fitness", 0.0)
        print(f"Trial {trial.number}: fitness = {fitness_value}")
        return fitness_value
        
    except Exception as e:
        print(f"Error reading metrics file for trial {trial.number}: {e}")
        return 0.0


def main():
    os.makedirs("optuna_trials", exist_ok=True)

    study = optuna.create_study(
        study_name="yolo26x_seg_optimization_b200",
        storage="sqlite:///yolo26x_seg_optimization_b200.db",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    # Warm-start: seed with RTX6000 best (trial_81, fitness=0.675) scaled for B200.
    # Only enqueue on a fresh study to avoid duplicates on resume.
    if len(study.trials) == 0:
        print("Enqueueing RTX6000-scaled warm-start trial...")
        study.enqueue_trial({
            # img_size matches RTX6000 best (1024).
            # batch scaled 4→16 (4x), constrained by BATCH_RANGES[1024]=(8,24).
            # lr scaled by linear rule: 4.45e-5 × 4 = 1.78e-4.
            'img_size':     1024,
            'batch_size':   16,
            'lr0':          1.78e-4,
            'dropout':      0.115,
            'weight_decay': 2.32e-5,
        })

    # 5 active params — 75 trials gives ~15 samples/dim, enough for TPE to converge
    study.optimize(objective, n_trials=75)

    # Save best trial
    with open("best_trial.json", "w") as f:
        json.dump(study.best_trial.params, f, indent=4)


if __name__ == "__main__":
    main()