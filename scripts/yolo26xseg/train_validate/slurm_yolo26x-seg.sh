#!/bin/bash
#SBATCH --job-name=yolo26x_seg_train
#SBATCH --output=logs/yolo26x-seg/yolo26x_seg_640_%j.out
#SBATCH --error=logs/yolo26x-seg/yolo26x_seg_640_%j.err
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b200:1
#SBATCH --mem=200G
#SBATCH --partition=hpg-b200

# ============================================================================
# YOLO26X-SEG TRAINING SLURM SCRIPT
# ============================================================================
# This script is optimized for training YOLO26x-seg models for grape peduncle segmentation
# ============================================================================

# Activate conda environment
source $HOME/.bashrc
conda activate yolo26

# ============================================================================
# GPU AND MEMORY OPTIMIZATIONS FOR YOLO26X-SEG
# ============================================================================

# General GPU settings
export CUDA_VISIBLE_DEVICES=0
export CUDA_CACHE_DISABLE=0
export CUDA_CACHE_MAXSIZE=8589934592  # 8GB cache for B200

# Enhanced memory optimizations for YOLO26x-seg
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:2048,expandable_segments:True,garbage_collection_threshold:0.8"

# YOLO-specific optimizations
export TORCH_CUDNN_V8_API_ENABLED=1
export TORCH_CUDNN_V8_API_DISABLED=0

# CPU threading optimizations (use only what is allocated)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Network optimizations (disable IB if not needed)
export NCCL_P2P_LEVEL=NVL
export NCCL_SOCKET_IFNAME=^lo,docker
export NCCL_IB_DISABLE=1

# General performance settings
export PYTHONUNBUFFERED=1
export MALLOC_TRIM_THRESHOLD_=0

# ============================================================================
# JOB INFORMATION AND MONITORING
# ============================================================================

echo "============================================================================"
echo "YOLO26X-SEG TRAINING"
echo "============================================================================"
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"
echo "Allocated Memory: $SLURM_MEM_PER_NODE"
echo "Allocated GPU: $CUDA_VISIBLE_DEVICES"
echo "============================================================================"

# Display GPU information
echo "GPU Information:"
nvidia-smi
echo "============================================================================"

# Display system information
echo "System Information:"
echo "CPU: $(nproc) cores"
echo "Memory: $(free -h | grep Mem | awk '{print $2}')"
echo "Disk space: $(df -h . | tail -1 | awk '{print $4}') available"
echo "============================================================================"

# ============================================================================
# ENVIRONMENT VERIFICATION
# ============================================================================

echo "Environment Verification:"
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(f"PyTorch {torch.__version__}")')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "CUDA version: $(python -c 'import torch; print(torch.version.cuda)')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"
echo "GPU name: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
echo "Ultralytics version: $(python -c 'import ultralytics; print(ultralytics.__version__)')"
echo "============================================================================"

# ============================================================================
# DIRECTORY SETUP AND NAVIGATION
# ============================================================================

# Navigate to project directory
cd /workdir/data/grape/grape_pheno/grape_peduncle

# Create log directories if they don't exist
mkdir -p logs/yolo26x_seg

echo "Working directory: $(pwd)"
echo "============================================================================"

# ============================================================================
# MODEL ARCHITECTURE INFORMATION
# ============================================================================

echo "Model Architecture: YOLO26x-seg"
echo "Features:"
echo "  - YOLO26x segmentation model"
echo "  - Optimized for grape peduncle segmentation"
echo "  - Early stopping with patience=15 epochs"
echo "  - Segmentation-specific loss weights"
echo "  - Retina masks for high-resolution segmentation"
echo "  - Mask overlap support for multi-instance segmentation"
echo "============================================================================"

# ============================================================================
# TRAINING EXECUTION
# ============================================================================

echo "Starting YOLO26x-seg training..."
echo "Training script: scripts/yolo26xseg/train_validate/train_val_yolo26x-seg.py"
echo "Data config: data/annotations/yolo26x-seg/data.yaml"
echo "============================================================================"

# Run the YOLO26x-seg training script
python scripts/yolo26xseg/train_validate/train_val_yolo26x-seg.py \
    --data data/annotations/yolo26x-seg/data.yaml \
    --output-dir checkpoints/train_yolo26x_seg_peduncle \
    --model yolo26x-seg.pt \
    --epochs 500 \
    --batch-size 16 \
    --img-size 1024 \
    --workers 16 \
    --device 0 \
    --optimizer AdamW \
    --patience 15 \
    --min-delta 0.001 \
    --amp \
    --save-period 5 \
    --verbose

# Capture the exit code
EXIT_CODE=$?

# ============================================================================
# JOB COMPLETION AND CLEANUP
# ============================================================================

echo "============================================================================"
echo "Training completed at: $(date)"
echo "Exit code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: YOLO26x-seg peduncle training completed successfully!"
    echo "Check the checkpoints/train_yolo26x_seg_peduncle directory for saved models."
    echo "Best model: checkpoints/train_yolo26x_seg_peduncle/weights/yolo26x-seg_best.pt"
    echo "Final model: checkpoints/train_yolo26x_seg_peduncle/weights/yolo26x-seg_final.pt"
else
    echo "ERROR: Training failed with exit code $EXIT_CODE"
    echo "Check the error logs for details."
fi

echo "============================================================================"

# Final GPU status
echo "Final GPU status:"
nvidia-smi
echo "============================================================================"

# Exit with the same code as the training script
exit $EXIT_CODE 