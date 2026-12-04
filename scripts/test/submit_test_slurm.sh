#!/bin/bash
#SBATCH --job-name=yolo26xseg_test_trial5
#SBATCH --output=logs/yolo26x_seg_test/yolo26xseg_test_trial5_%j.out
#SBATCH --error=logs/yolo26x_seg_test/yolo26xseg_test_trial5_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --partition=regular

# =============================================================================
# YOLOv26x-seg Testing Job - Grape Peduncle Segmentation
# =============================================================================
#
# This job runs YOLOv26x-seg testing using:
# - best.pt weights from Optuna Trial 5 (slurm_job_15855)
# - 1024x1024 image resolution for optimal segmentation
# - Comprehensive segmentation metrics and visualizations
# - GPU-accelerated inference with batch processing
#
# Expected outputs:
# - Detailed segmentation metrics (mAP, mAP50, mAP75)
# - Instance-level performance analysis
# - Visualization of segmentation results
# - Results saved to optuna_trials_yolo/trial_5_test/slurm_job_[JOB_ID]
#
# This configuration was optimized by Optuna hyperparameter tuning.
# - Image size: 1024x1024 (higher resolution for better segmentation)
# - Batch size: 5 (optimized for hardware)
# - Mask ratio: 4 (optimized mask resolution)
# - Attention: ECA (enhanced channel attention)
# - RepVGG: Enabled (improved backbone architecture)
#
# =============================================================================

# Print job information
echo "========================================="
echo "🚀 YOLOv26x-seg Testing Job - Optuna Trial 5"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "========================================="

# Create logs directory if it doesn't exist
mkdir -p logs/yolo26x_seg_test

# Set up environment
echo "🔧 Setting up environment..."

# Activate yolo26 conda environment
echo "🐍 Activating yolo26 environment..."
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

# Check if ultralytics YOLO is available
echo "🔍 Checking ultralytics YOLO availability..."
python -c "
from ultralytics import YOLO
print('✅ Ultralytics YOLO successfully imported')
"

if [ $? -ne 0 ]; then
    echo "❌ Environment setup failed - exiting"
    exit 1
fi

# Set working directory
cd /workdir/data/grape/grape_pheno/grape_peduncle

# Verify required files exist
echo "📁 Verifying required files..."
TEST_SCRIPT="scripts/yolo26xseg/test/test_yolo26_peduncle.py"
TEST_CONFIG="scripts/yolo26xseg/configs/test_config.yaml"
BEST_PT_SCRIPT="scripts/yolo26xseg/test/test_best_pt.py"

if [ ! -f "$TEST_SCRIPT" ]; then
    echo "❌ Test script not found: $TEST_SCRIPT"
    exit 1
fi

if [ ! -f "$TEST_CONFIG" ]; then
    echo "❌ Test config not found: $TEST_CONFIG"
    exit 1
fi

if [ ! -f "$BEST_PT_SCRIPT" ]; then
    echo "❌ Best.pt validation script not found: $BEST_PT_SCRIPT"
    exit 1
fi

echo "✅ All required files found"

# Display configuration summary
echo "📋 Testing Configuration Summary:"
echo "Test script: $TEST_SCRIPT"
echo "Test config: $TEST_CONFIG"
echo "Model: best.pt from Optuna Trial 5 (slurm_job_15855)"
echo "Image size: 1024x1024"
echo "Batch size: 5"
echo "Expected output: optuna_trials_yolo/trial_5_test/slurm_job_$SLURM_JOB_ID"

# Print GPU information
echo "🖥️  GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

# Print model file information
echo "📊 Model Information:"
MODEL_PATH="/workdir/data/grape/grape_pheno/grape_peduncle/optuna_trials_yolo/trial_5/slurm_job_15855/weights/best.pt"
if [ -f "$MODEL_PATH" ]; then
    echo "✅ Best.pt model found: $MODEL_PATH"
    echo "   Model size: $(du -h "$MODEL_PATH" | cut -f1)"
else
    echo "❌ Best.pt model not found: $MODEL_PATH"
    exit 1
fi

# Print dataset information
echo "📊 Dataset Information:"
if [ -f "data/annotations/yolo26x-seg/data.yaml" ]; then
    echo "✅ YOLO26x-seg dataset config found"
else
    echo "❌ YOLO26x-seg dataset config not found"
    exit 1
fi

# Pre-test validation
echo "========================================="
echo "🔍 PRE-TEST VALIDATION"
echo "========================================="
echo "Validating best.pt weights loading..."

# Run the quick validation test
python "$BEST_PT_SCRIPT"
VALIDATION_EXIT_CODE=$?

if [ $VALIDATION_EXIT_CODE -ne 0 ]; then
    echo "❌ Pre-test validation failed - exiting"
    exit 1
fi

echo "✅ Pre-test validation passed"

# Start testing
echo "========================================="
echo "🎯 STARTING YOLOv26x-seg TESTING"
echo "========================================="
echo "Start time: $(date)"

# Run the main test with error handling
python "$TEST_SCRIPT" \
    --config "$TEST_CONFIG" \
    --visualize

TESTING_EXIT_CODE=$?

echo "========================================="
echo "📊 TESTING COMPLETED"
echo "========================================="
echo "End time: $(date)"
echo "Exit code: $TESTING_EXIT_CODE"

# Check if testing was successful
if [ $TESTING_EXIT_CODE -eq 0 ]; then
    echo "✅ Testing completed successfully!"
    
    # Display output directory contents
    OUTPUT_DIR="/workdir/data/grape/grape_pheno/grape_peduncle/checkpoints/yolo26x_seg/slurm_job_$SLURM_JOB_ID"
    if [ -d "$OUTPUT_DIR" ]; then
        echo "📁 Output directory contents:"
        ls -la "$OUTPUT_DIR"
        
        # Check for important files
        if [ -f "$OUTPUT_DIR/test_metrics.json" ]; then
            echo "✅ Test metrics saved: test_metrics.json"
        fi
        
        if [ -d "$OUTPUT_DIR/visualizations" ]; then
            echo "✅ Visualizations saved: visualizations/"
            echo "   Number of visualization files: $(ls -1 "$OUTPUT_DIR/visualizations" | wc -l)"
        fi
        
        if [ -d "$OUTPUT_DIR/predictions" ]; then
            echo "✅ Predictions saved: predictions/"
        fi
        
        if [ -f "$OUTPUT_DIR/test_config.json" ]; then
            echo "✅ Test configuration saved: test_config.json"
        fi
    else
        echo "⚠️  Expected output directory not found: $OUTPUT_DIR"
        echo "Checking for any output directories..."
        find "checkpoints/yolo26x_seg" -name "*$SLURM_JOB_ID*" -type d 2>/dev/null
    fi
    
    # Display final GPU status
    echo "🖥️  Final GPU Status:"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
    
else
    echo "❌ Testing failed with exit code: $TESTING_EXIT_CODE"
    echo "Check the error log for details: logs/yolo26x_seg_test/yolo26xseg_test_trial5_${SLURM_JOB_ID}.err"
    
    # Check for any partial outputs
    if [ -d "checkpoints/yolo26x_seg" ]; then
        echo "Checking for partial outputs..."
        find "checkpoints/yolo26x_seg" -name "*$SLURM_JOB_ID*" -type d 2>/dev/null
    fi
fi

echo "========================================="
echo "🏁 JOB COMPLETED"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Total runtime: $SECONDS seconds"
echo "End time: $(date)"

# Final environment cleanup
conda deactivate

exit $TESTING_EXIT_CODE
