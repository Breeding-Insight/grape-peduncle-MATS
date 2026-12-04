#!/bin/bash
#SBATCH --job-name=smoke_highres_pointrend
#SBATCH --output=logs/smoke_highres/smoke_highres_%j.out
#SBATCH --error=logs/smoke_highres/smoke_highres_%j.err
#SBATCH --partition=regular
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

# =============================================================================
# HIGH-RESOLUTION SMOKE TEST — PointRend trial_013 weights
# =============================================================================
#
# Steps through three resolution tiers on 5-10 images each to verify:
#   1. No OOM before launching full training at higher res
#   2. Mask quality improvement worth the memory/time cost
#   3. Per-image inference time at each tier
#
# Tiers (short-side min / max-side cap):
#   T1 — [1600, 2000] / MAX 2200  (~70% native)
#   T2 — [2000, 2400] / MAX 2500  (~90% native)
#   T3 — [2200, 2480] / MAX 2823  (full native; expected ~2480×2210)
#
# Native dataset stats:
#   count: 312  avg_w: 2480  avg_h: 2211
#   min_w/max_w: 1991/2823   min_h/max_h: 1484/2523
#
# If T3 OOMs, drop to T2 for the full run.
# =============================================================================

echo "========================================="
echo "SMOKE TEST — HIGH RESOLUTION"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
echo "Start:  $(date)"

mkdir -p logs/smoke_highres

# Load conda — adjust module name to match your cluster (conda, miniconda3, anaconda3)
module load conda 2>/dev/null || module load miniconda3 2>/dev/null || module load anaconda3 2>/dev/null || {
    echo "ERROR: could not load a conda module. Check 'module avail conda'"
    exit 1
}

conda activate detectron2

echo "Python:  $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA:    $(python -c 'import torch; print(torch.cuda.is_available())')"

python -c "
import detectron2
from detectron2.projects.point_rend import add_pointrend_config
import yaml, cv2
print('detectron2, PointRend, cv2 OK')
"
[ $? -ne 0 ] && echo "Environment check failed" && exit 1

WORKDIR=/workdir/data/grape/grape_pheno/grape_peduncle
cd "$WORKDIR" || { echo "ERROR: cannot cd to $WORKDIR"; exit 1; }
echo "Working directory: $(pwd)"

SCRIPT="scripts/detectron2/test/test_detectron2.py"
CONFIG="scripts/detectron2/test/config_highres_smoketest.yaml"
WEIGHTS="optuna_pointrend_optuna_8-10/trial_013_best/model_final.pth"

[ ! -f "$CONFIG" ]  && echo "Config not found: $CONFIG"   && exit 1
[ ! -f "$SCRIPT" ]  && echo "Script not found: $SCRIPT"   && exit 1
[ ! -f "$WEIGHTS" ] && echo "Weights not found: $WEIGHTS" && exit 1

echo ""
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
echo ""

# ---------------------------------------------------------------------------
# Helper — run one tier, capture exit code and peak GPU memory
# ---------------------------------------------------------------------------
run_tier() {
    local TIER=$1
    local MIN_SIZES=$2   # e.g. "1600 2000"
    local MAX_SIZE=$3
    local OUTDIR="smoke_highres_${TIER}"

    echo "========================================="
    echo "TIER ${TIER}  MIN_SIZE_TEST=[${MIN_SIZES}]  MAX_SIZE_TEST=${MAX_SIZE}"
    echo "========================================="

    mkdir -p "$OUTDIR"

    python "$SCRIPT" \
        --config "$CONFIG" \
        --weights "$WEIGHTS" \
        --output_dir "$OUTDIR" \
        --dataset custom_test \
        --max_images 8 \
        --create_visualizations \
        --confidence_threshold 0.3 \
        --max_predictions_per_image 3 \
        --opts INPUT.MIN_SIZE_TEST "[${MIN_SIZES}]" INPUT.MAX_SIZE_TEST ${MAX_SIZE}

    local EXIT=$?

    echo ""
    echo "Tier ${TIER} exit code: ${EXIT}"
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
    echo ""

    return $EXIT
}

# ---------------------------------------------------------------------------
# Tier 1 — [1600, 2000] / MAX 2200
# ---------------------------------------------------------------------------
run_tier "T1_1600-2000" "1600, 2000" 2200
T1_EXIT=$?

# ---------------------------------------------------------------------------
# Tier 2 — [2000, 2400] / MAX 2500
# ---------------------------------------------------------------------------
run_tier "T2_2000-2400" "2000, 2400" 2500
T2_EXIT=$?

# ---------------------------------------------------------------------------
# Tier 3 — [2200, 2480] / MAX 2823 (full native)
# ---------------------------------------------------------------------------
run_tier "T3_2200-2480" "2200, 2480" 2823
T3_EXIT=$?

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo "========================================="
echo "SMOKE TEST SUMMARY"
echo "========================================="
echo "End time: $(date)"
echo ""
echo "  T1 [1600-2000 / MAX 2200]: $([ $T1_EXIT -eq 0 ] && echo PASS || echo FAIL)"
echo "  T2 [2000-2400 / MAX 2500]: $([ $T2_EXIT -eq 0 ] && echo PASS || echo FAIL)"
echo "  T3 [2200-2480 / MAX 2823]: $([ $T3_EXIT -eq 0 ] && echo PASS || echo FAIL)"
echo ""

if [ $T3_EXIT -eq 0 ]; then
    echo "All tiers passed. Recommend launching at T3 (full native)."
elif [ $T2_EXIT -eq 0 ]; then
    echo "T3 OOM or failed. Recommend launching at T2 [2000-2400 / MAX 2500]."
elif [ $T1_EXIT -eq 0 ]; then
    echo "T2 and T3 failed. Recommend launching at T1 [1600-2000 / MAX 2200]."
else
    echo "All tiers failed. Check memory, image paths, and model weights."
fi

echo ""
echo "Visualizations written to smoke_highres_T*/prediction_*.png"
echo "========================================="

conda deactivate

# Exit 0 if at least T1 passed (smoke test purpose is to find the ceiling)
[ $T1_EXIT -eq 0 ] && exit 0 || exit 1
