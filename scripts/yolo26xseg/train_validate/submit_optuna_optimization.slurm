#!/bin/bash
#SBATCH --job-name=optuna_yolo26x_seg
#SBATCH --output=logs/yolo26x-seg/optuna_optimization_%j.out
#SBATCH --error=logs/yolo26x-seg/optuna_optimization_%j.err
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=96:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

# =============================================================================
# OPTUNA YOLOv26x-seg HYPERPARAMETER OPTIMIZATION (B200)
# =============================================================================
#
# B200-optimized Bayesian hyperparameter search for YOLOv26x-seg:
# - 75 trials (warm-started from RTX6000 best: trial_81, fitness=0.675)
# - Optimizer fixed to AdamW (best from RTX6000 search)
# - Image resolution: [1024, 1280, 1536, 2048, 2560] (searchable)
# - Batch size: conditional on img_size, calibrated from smoke runs
#   31408075 → 31566372. YOLO26's sem_loss + retina_masks pushes memory
#   to ~99% at the original caps; tightened to ~85% target:
#     1024 → 8–24,  1280 → 6–14, 1536 → 4–8,
#     2048 → 2–5,   2560 → 2–3
# - lr0: 1e-5 to 5e-3 (log scale, re-centred for B200 batch scale)
# - dropout: 0.05–0.25 (narrowed around RTX6000 best: 0.115)
# - weight_decay: 1e-6 to 1e-4 (log scale, narrowed around RTX6000 best: 2.3e-5)
# - Each trial trains for up to 100 epochs with patience=15
# - Expected runtime: ~30 GPU-hours
#
# =============================================================================

# Print job information
echo "========================================="
echo "🔬 OPTUNA YOLOv26x-seg OPTIMIZATION JOB (B200)"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "Planned Trials: 75 (warm-started from RTX6000 best)"
echo "Expected Runtime: ~30 GPU-hours"
echo "========================================="

# Create logs directory if it doesn't exist
mkdir -p logs/yolo26x-seg

# GPU and memory optimizations for B200 (192 GB HBM3e)
export CUDA_VISIBLE_DEVICES=0
export CUDA_CACHE_MAXSIZE=8589934592  # 8GB cache for B200
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:2048,expandable_segments:True,garbage_collection_threshold:0.8"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Set up environment
echo "🔧 Setting up environment..."

# Activate yolo26 conda environment
echo "🐍 Activating yolo26 environment..."
cd /workdir/data/grape/grape_pheno/grape_peduncle
module load conda 2>/dev/null || module load miniconda3 2>/dev/null || module load anaconda3 2>/dev/null || {
    echo "ERROR: could not load a conda module"
    exit 1
}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate yolo26

# Verify environment
echo "📋 Environment verification:"
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"

# Check if ultralytics and Optuna are available
echo "🔍 Checking required packages..."
python -c "
import ultralytics
import optuna
import yaml
print('✅ Ultralytics and Optuna successfully imported')
print(f'Ultralytics version: {ultralytics.__version__}')
print(f'Optuna version: {optuna.__version__}')
"

if [ $? -ne 0 ]; then
    echo "❌ Environment setup failed - exiting"
    exit 1
fi

# Verify required files exist
echo "📁 Verifying required files..."
TRAIN_SCRIPT="scripts/yolo26xseg/train_validate/train_val_yolo26x-seg.py"
OPTUNA_SCRIPT="scripts/yolo26xseg/train_validate/optuna_yolo26x_seg_search.py"
DATA_YAML="data/annotations/yolo26x-seg/data.yaml"

if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "❌ Training script not found: $TRAIN_SCRIPT"
    exit 1
fi

if [ ! -f "$OPTUNA_SCRIPT" ]; then
    echo "❌ Optuna optimization script not found: $OPTUNA_SCRIPT"
    exit 1
fi

if [ ! -f "$DATA_YAML" ]; then
    echo "❌ Data YAML not found: $DATA_YAML"
    exit 1
fi

echo "✅ All required files found"

# Print GPU information
echo "🖥️  GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

# Create output directory
mkdir -p optuna_trials

# Display hyperparameter search space
echo "🎯 Hyperparameter Search Space (B200-optimized, narrowed from RTX6000 best):"
echo "   optimizer:    AdamW (fixed)"
echo "   img_size:     [1024, 1280, 1536, 2048, 2560]"
echo "   batch_size:   conditional on img_size (tightened from smoke 31566372)"
echo "                   1024 → 8–24"
echo "                   1280 → 6–14"
echo "                   1536 → 4–8"
echo "                   2048 → 2–5"
echo "                   2560 → 2–3"
echo "   lr0:          1e-5 to 5e-3 (log scale)"
echo "   dropout:      0.05–0.25 (centred on RTX6000 best: 0.115)"
echo "   weight_decay: 1e-6 to 1e-4 (log scale, centred on RTX6000 best: 2.3e-5)"

# Start optimization
echo "========================================="
echo "🚀 STARTING OPTUNA OPTIMIZATION"
echo "========================================="
echo "Start time: $(date)"
echo "Optimization strategy: TPE (Tree-structured Parzen Estimator)"
echo "Primary metric: mask_map (maximize)"
echo "Trials planned: 75"

# Run the optimization with error handling
python "$OPTUNA_SCRIPT"
OPTIMIZATION_EXIT_CODE=$?

echo "========================================="
echo "📊 OPTIMIZATION COMPLETED"
echo "========================================="
echo "End time: $(date)"
echo "Exit code: $OPTIMIZATION_EXIT_CODE"

# Check if optimization was successful
if [ $OPTIMIZATION_EXIT_CODE -eq 0 ]; then
    echo "✅ Optimization completed successfully!"
    
    RESULTS_DB="yolo26x_seg_optimization_b200.db"
    BEST_TRIAL_FILE="best_trial.json"

    if [ -f "$BEST_TRIAL_FILE" ]; then
        echo "🏆 Best Trial Results:"
        cat "$BEST_TRIAL_FILE"
    else
        echo "⚠️  Could not find best_trial.json"
    fi

    if [ -f "$RESULTS_DB" ]; then
        echo "✅ Optimization database saved: $RESULTS_DB"
    fi
    
    # Display final GPU status
    echo "🖥️  Final GPU Status:"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
    
    # Recommendations for next steps
    echo "🎯 Next Steps:"
    echo "   1. Review best_trial.json for optimal hyperparameters"
    echo "   2. Run final training with best parameters on the full dataset"
    
else
    echo "❌ Optimization failed with exit code: $OPTIMIZATION_EXIT_CODE"
    echo "Check the error log for details: logs/yolo26x-seg/optuna_optimization_${SLURM_JOB_ID}.err"
fi

echo "========================================="
echo "🏁 OPTIMIZATION JOB COMPLETED"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Total runtime: $((SECONDS / 3600)) hours $((SECONDS % 3600 / 60)) minutes"
echo "End time: $(date)"

# Final environment cleanup
conda deactivate

exit $OPTIMIZATION_EXIT_CODE
