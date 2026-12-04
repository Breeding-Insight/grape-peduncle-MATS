#!/bin/bash
#SBATCH --job-name=optuna_peduncle_t3_native
#SBATCH --output=logs/detectron2_b200_t3/optuna_t3_%j.out
#SBATCH --error=logs/detectron2_b200_t3/optuna_t3_%j.err
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=120:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

# =============================================================================
# OPTUNA PEDUNCLE — T3 NATIVE RESOLUTION SWEEP (FRESH)
# =============================================================================
#
# Resolution FIXED at T3 native (MIN=[2200,2480] MAX=2823) — smoke test
# confirmed all tiers fit on B200 with no OOM.
#
# - 60 trials, fresh study (pointrend_b200_t3), no prior results loaded
# - Anchors rescaled for MAX=2823: [204, 341, 455, 626, 931]
# - batch_size search: 2-8 (full-native images are ~3x larger than [1024,1800])
# - base_lr search: 5e-5 to 1e-3 (re-centred for smaller effective batch)
# - Warm-start: batch=4, lr=2.0e-4 (RTX6000 best scaled by linear rule)
# - All other architecture choices fixed from RTX6000 prior (fpn=avg/GN,
#   PolynomialLR, AdamW, peduncle anchors, no deform, no rotation)
# - Each trial: up to 12000 iters, early stopping patience=6
# - Expected runtime: up to 120 hours (5hr timeout per trial)
#
# =============================================================================

echo "========================================="
echo "OPTUNA — T3 NATIVE RESOLUTION SWEEP"
echo "========================================="
echo "Job ID:    $SLURM_JOB_ID"
echo "Job Name:  $SLURM_JOB_NAME"
echo "Node:      $SLURMD_NODENAME"
echo "Start:     $(date)"
echo "Resolution: MIN=[2200,2480]  MAX=2823 (full native)"
echo "Anchors:   [204, 341, 455, 626, 931]"
echo "Batch:     2-8  LR: 5e-5 to 1e-3"
echo "Trials:    60  Study: pointrend_b200_t3"
echo "========================================="

mkdir -p logs/detectron2_b200_t3

# GPU and memory optimizations for B200 (192 GB HBM3e)
export CUDA_VISIBLE_DEVICES=0
export CUDA_CACHE_MAXSIZE=8589934592  # 8GB cache for B200
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:8192,expandable_segments:True,garbage_collection_threshold:0.9"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

module load conda 2>/dev/null || module load miniconda3 2>/dev/null || module load anaconda3 2>/dev/null || {
    echo "ERROR: could not load a conda module"
    exit 1
}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate detectron2

# Verify environment
echo "📋 Environment verification:"
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"

# Check if detectron2, PointRend, and Optuna are available
echo "🔍 Checking required packages..."
python -c "
import detectron2
from detectron2.projects.point_rend import add_pointrend_config
from detectron2.projects.point_rend.roi_heads import PointRendROIHeads
from detectron2.projects.point_rend.mask_head import PointRendMaskHead
import optuna
import yaml
print('✅ Detectron2, PointRend, and Optuna successfully imported')
print(f'Optuna version: {optuna.__version__}')
"

if [ $? -ne 0 ]; then
    echo "❌ Environment setup failed - exiting"
    echo "💡 Install missing packages with:"
    echo "   conda install -c conda-forge optuna"
    echo "   pip install optuna"
    exit 1
fi

cd "$SLURM_SUBMIT_DIR" || { echo "Cannot cd to $SLURM_SUBMIT_DIR"; exit 1; }

# Verify required files exist
echo "📁 Verifying required files..."
BASE_CONFIG="scripts/detectron2/train_validate/config_detectron2.yaml"
TRAIN_SCRIPT="scripts/detectron2/train_validate/train_detectron2.py"
OPTUNA_SCRIPT="scripts/detectron2/train_validate/optuna_pointrend_optimized.py"

if [ ! -f "$BASE_CONFIG" ]; then
    echo "❌ Base config file not found: $BASE_CONFIG"
    exit 1
fi

if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "❌ Training script not found: $TRAIN_SCRIPT"
    exit 1
fi

if [ ! -f "$OPTUNA_SCRIPT" ]; then
    echo "❌ Optuna optimization script not found: $OPTUNA_SCRIPT"
    exit 1
fi

echo "✅ All required files found"

# Display configuration summary
echo "📋 Optimization Configuration Summary:"
echo "Base config: $BASE_CONFIG"
echo "Training script: $TRAIN_SCRIPT"
echo "Optuna script: $OPTUNA_SCRIPT"
echo "Model architecture: ResNeXt-101 + PointRend"
echo "Output directory: optuna_pointrend_b200_t3/"
echo "Study name: pointrend_b200_t3 (fresh study)"
echo "Dataset: Full resolution peduncle segmentation (1 category)"
echo "Target: Multiple peduncles per image (elongated objects) at full resolution"

# Print GPU information
echo "🖥️  GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

# Print dataset information
echo "📊 Dataset Information:"
if [ -f "data/annotations/coco/train/_annotations.coco.json" ]; then
    echo "✅ training annotations found"
    TRAIN_SAMPLES=$(python -c "import json; data=json.load(open('data/annotations/coco/train/_annotations.coco.json')); print(len(data['images']))")
    echo "   Training samples: $TRAIN_SAMPLES"
else
    echo "❌  training annotations not found"
fi

if [ -f "data/annotations/coco/valid/_annotations.coco.json" ]; then
    echo "✅ validation annotations found"
    VAL_SAMPLES=$(python -c "import json; data=json.load(open('data/annotations/coco/valid/_annotations.coco.json')); print(len(data['images']))")
    echo "   Validation samples: $VAL_SAMPLES"
else
    echo "❌ validation annotations not found"
fi

# Create output directory (fresh T3 study)
mkdir -p optuna_pointrend_b200_t3

# Check for existing optimization progress
echo "Checking existing optimization progress..."
if [ -f "optuna_pointrend_b200_t3/pointrend_b200_t3_with_attributes.db" ]; then
    echo "Found existing T3 database - resuming"

    # Get current trial count using Python
    CURRENT_TRIALS=$(python -c "
import optuna
try:
    study = optuna.load_study(study_name='pointrend_b200_t3_with_attributes',
                             storage='sqlite:///optuna_pointrend_b200_t3/pointrend_b200_t3_with_attributes.db')
    completed_trials = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    total_trials = len(study.trials)
    print(f'{completed_trials}/{total_trials}')
except Exception as e:
    print('0/0')
")
    
    echo "   Current progress: $CURRENT_TRIALS trials completed"
    
    # Show best trial info if available
    BEST_TRIAL_INFO=$(python -c "
import optuna
try:
    study = optuna.load_study(study_name='pointrend_b200_t3_with_attributes',
                             storage='sqlite:///optuna_pointrend_b200_t3/pointrend_b200_t3_with_attributes.db')
    if study.best_trial:
        print(f'Trial {study.best_trial.number}: AP={study.best_value:.4f}')
    else:
        print('No completed trials yet')
except Exception as e:
    print('Could not load study info')
")
    
    echo "   Best trial: $BEST_TRIAL_INFO"
    echo "   Continuing optimization from trial $(($(echo $CURRENT_TRIALS | cut -d'/' -f2) + 1))"
    CONTINUING_EXISTING=true
else
    echo "No existing T3 database — starting fresh study"
    CURRENT_TRIALS="0/0"
    CONTINUING_EXISTING=false
fi

# Display hyperparameter search space
echo "Hyperparameter Search Space (T3 fixed resolution):"
echo "   resolution: FIXED MIN=[2200,2480] MAX=2823"
echo "   anchors:    FIXED [204,341,455,626,931] peduncle-optimized"
echo "   base_lr:    5e-5 to 1e-3 (log scale)"
echo "   batch_size: 2-8"
echo "   roi_batch_size: 64-256"
echo "   PointRend subdivision_points: 250-500; importance_sample_ratio: 0.3-0.65"
echo "   Augmentation: horizontal_flip 0.2-0.55, vertical_flip 0.0-0.2"
echo "   ROI positive/negative ratio; RPN positive/negative threshold"

# Start optimization
echo "========================================="
echo "🚀 STARTING OPTUNA OPTIMIZATION"
echo "========================================="
echo "Start time: $(date)"
echo "Optimization strategy: TPE (Tree-structured Parzen Estimator)"
echo "Primary metric: segm/AP (maximize)"

# Calculate remaining trials
if [ "$CONTINUING_EXISTING" = true ]; then
    TOTAL_PLANNED=60
    CURRENT_COUNT=$(echo $CURRENT_TRIALS | cut -d'/' -f2)
    REMAINING=$((TOTAL_PLANNED - CURRENT_COUNT))
    echo "Trials planned: $REMAINING additional (continuing from trial $CURRENT_COUNT)"
    export OPTUNA_N_TRIALS=$REMAINING
else
    echo "Trials planned: 60 (narrowed search space with RTX6000 warm-start)"
    export OPTUNA_N_TRIALS=60
fi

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
    
    # Display results directory contents
    RESULTS_DIR="optuna_pointrend_b200_t3"
    if [ -d "$RESULTS_DIR" ]; then
        echo "📁 Results directory overview:"
        echo "   Total trials conducted: $(ls -1 "$RESULTS_DIR"/trial_* 2>/dev/null | wc -l)"
        
        # Show optimization results if available
        ATTR_RESULTS="$RESULTS_DIR/optimization_results_with_attributes/optimization_with_attributes_results.json"
        if [ -f "$ATTR_RESULTS" ]; then
            echo "📊 Optimization Results:"
            echo "🏆 Best Trial Results:"
            python -c "
import json
data = json.load(open('$ATTR_RESULTS'))
print(f'  Best trial: {data[\"best_trial_number\"]}')
print(f'  Best AP:    {data[\"best_value\"]:.4f}')
print(f'  Params:     {json.dumps(data[\"best_params\"], indent=4)}')
"
        fi
        
        # Show SQLite database info
        if [ -f "$RESULTS_DIR/pointrend_b200.db" ]; then
            echo "✅ Optimization database saved: pointrend_b200.db"
            echo "   Database can be used to resume optimization or analyze results"
        fi
    fi
    
    # Display final GPU status
    echo "🖥️  Final GPU Status:"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
    
    # Recommendations for next steps
    echo "🎯 Next Steps:"
    echo "   1. Review best_trial.json for optimal hyperparameters"
    echo "   2. Run final training with best parameters"
    echo "   3. Consider extending optimization with more trials if needed"
    echo "   4. Analyze parameter importance for full resolution peduncle detection"
    
else
    echo "❌ Optimization failed with exit code: $OPTIMIZATION_EXIT_CODE"
    echo "Check the error log for details: logs/detectron2_b200_optuna/optuna_optimization_${SLURM_JOB_ID}.err"
    
    # Show partial results if any trials completed
    if [ -d "optuna_pointrend_b200" ]; then
        COMPLETED_TRIALS=$(ls -1 optuna_pointrend_b200/trial_* 2>/dev/null | wc -l)
        if [ $COMPLETED_TRIALS -gt 0 ]; then
            echo "⚠️  Partial results available: $COMPLETED_TRIALS trials completed"
            echo "   Check optuna_pointrend_b200/ for partial optimization results"
        fi
    fi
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