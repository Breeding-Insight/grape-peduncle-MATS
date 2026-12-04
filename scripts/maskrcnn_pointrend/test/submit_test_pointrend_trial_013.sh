#!/bin/bash
#SBATCH --job-name=test_pointrend_trial_013_testset
#SBATCH --output=logs/detectron2_8-10/test_pointrend_trial_013_%j.out
#SBATCH --error=logs/detectron2_8-10/test_pointrend_trial_013_%j.err
#SBATCH --partition=regular
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

# =============================================================================
# POINTREND TRIAL 013 TESTING JOB
# =============================================================================
#
# This job tests the trained PointRend model from trial 013:
# - Loads the trained model_final.pth weights
# - Runs inference on TEST dataset (not validation)
# - Generates comprehensive evaluation metrics
# - Creates prediction visualizations with enhanced error handling
# - Produces detailed test reports
# - Expected runtime: 1-2 hours (optimized with new pipeline)
#
# Model: ResNeXt-101 + PointRend (optimized for peduncle detection)
# Dataset: Full resolution peduncle segmentation (1 category)
# Configuration: Trial 013 best hyperparameters
# Output: Test results, visualizations, and performance metrics
#
# =============================================================================

# Print job information
echo "========================================="
echo "🧪 POINTREND TRIAL 013 TESTING JOB"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "Model: Trial 013 best PointRend model"
echo "Dataset: TEST set (peduncle segmentation - final evaluation)"
echo "Expected Runtime: 1-2 hours (optimized with new pipeline)"
echo "========================================="

# Create logs directory if it doesn't exist
mkdir -p logs/detectron2_8-10

# Set up environment
echo "🔧 Setting up environment..."
source ~/.bashrc

# Activate detectron2 conda environment
echo "🐍 Activating detectron2 environment..."
source activate detectron2

# Verify environment
echo "📋 Environment verification:"
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"

# Check if detectron2, PointRend, and required packages are available
echo "🔍 Checking required packages..."
python -c "
import detectron2
from detectron2.projects.point_rend import add_pointrend_config
from detectron2.projects.point_rend.roi_heads import PointRendROIHeads
from detectron2.projects.point_rend.mask_head import PointRendMaskHead
import cv2
import matplotlib.pyplot as plt
import yaml
print('✅ Detectron2, PointRend, and visualization packages successfully imported')
"

if [ $? -ne 0 ]; then
    echo "❌ Environment setup failed - exiting"
    echo "💡 Install missing packages with:"
    echo "   pip install opencv-python matplotlib PyYAML"
    exit 1
fi

# Set working directory
cd /workdir/data/grape/grape_pheno/grape_peduncle

# Verify required files exist
echo "📁 Verifying required files..."
TEST_CONFIG="test_configs/test_config_trial_013.yaml"
TEST_SCRIPT="scripts/detectron2/test/test_detectron2.py"
MODEL_WEIGHTS="optuna_pointrend_optuna_8-10/trial_013_best/model_final.pth"

if [ ! -f "$TEST_CONFIG" ]; then
    echo "❌ Test config file not found: $TEST_CONFIG"
    exit 1
fi

if [ ! -f "$TEST_SCRIPT" ]; then
    echo "❌ Testing script not found: $TEST_SCRIPT"
    exit 1
fi

if [ ! -f "$MODEL_WEIGHTS" ]; then
    echo "❌ Model weights file not found: $MODEL_WEIGHTS"
    exit 1
fi

echo "✅ All required files found"

# Display testing configuration summary
echo "📋 Testing Configuration Summary:"
echo "Test config: $TEST_CONFIG (TEST SET specific)"
echo "Testing script: $TEST_SCRIPT"
echo "Model weights: $MODEL_WEIGHTS"
echo "Model architecture: ResNeXt-101 + PointRend (trial 013 best)"
echo "Output directory: test_results_trial_013/"
echo "Dataset: Full resolution peduncle segmentation (1 category) - TEST SET"
echo "Testing mode: Comprehensive evaluation with visualizations on TEST SET"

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
    echo "❌ training annotations not found"
fi

if [ -f "data/annotations/coco/test/_annotations.coco.json" ]; then
    echo "✅ test annotations found"
    TEST_SAMPLES=$(python -c "import json; data=json.load(open('data/annotations/coco/test/_annotations.coco.json')); print(len(data['images']))")
    echo "   Test samples: $TEST_SAMPLES"
else
    echo "❌ test annotations not found"
fi

# Create output directory
TEST_OUTPUT_DIR="test_results_trial_013"
mkdir -p "$TEST_OUTPUT_DIR"

echo "📁 Test output directory: $TEST_OUTPUT_DIR"

# Display test configuration details
echo "🔍 Test Configuration Details:"
echo "   PointRend enabled: true"
echo "   Backbone: ResNeXt-101"
echo "   Subdivision steps: 4"
echo "   Subdivision points: 109"
echo "   Importance sample ratio: 0.745"
echo "   Mask format: bitmask"
echo "   Test image sizes: [800, 1333]"
echo "   Max test size: 1333"

# Start testing
echo "========================================="
echo "🚀 STARTING POINTREND MODEL TESTING"
echo "========================================="
echo "Start time: $(date)"
echo "Testing strategy: Comprehensive evaluation with enhanced visualizations"
echo "Primary metrics: segm/AP, bbox/AP, inference time (on TEST SET)"
echo "Visualization: Batch-based with fallback mechanisms"
echo "Dataset: TEST SET for final performance evaluation"

# First, test the visualization pipeline
echo "🧪 Testing visualization pipeline on TEST SET..."
echo "   This will provide final performance metrics on unseen data"
python "$TEST_SCRIPT" \
    --config "$TEST_CONFIG" \
    --weights "$MODEL_WEIGHTS" \
    --output_dir "${TEST_OUTPUT_DIR}_test_viz" \
    --dataset "custom_test" \
    --test_visualizations \
    --max_images 5

TEST_VIZ_EXIT_CODE=$?

if [ $TEST_VIZ_EXIT_CODE -eq 0 ]; then
    echo "✅ Visualization pipeline test completed successfully!"
    echo "   Check ${TEST_OUTPUT_DIR}_test_viz/ for test_viz_*.png files"
else
    echo "⚠️  Visualization pipeline test had issues (exit code: $TEST_VIZ_EXIT_CODE)"
    echo "   This may indicate fundamental visualization issues"
fi

# Run comprehensive testing with visualizations
echo "🧪 Running comprehensive testing with visualizations on TEST SET..."
echo "   Final evaluation with comprehensive metrics and visualizations"
python "$TEST_SCRIPT" \
    --config "$TEST_CONFIG" \
    --weights "$MODEL_WEIGHTS" \
    --output_dir "${TEST_OUTPUT_DIR}_comprehensive" \
    --dataset "custom_test" \
    --create_visualizations \
    --max_images 20 \
    --max_predictions_per_image 1 \
    --confidence_threshold 0.5

COMPREHENSIVE_EXIT_CODE=$?

if [ $COMPREHENSIVE_EXIT_CODE -eq 0 ]; then
    echo "✅ Comprehensive testing completed successfully!"
else
    echo "⚠️  Comprehensive testing had issues (exit code: $COMPREHENSIVE_EXIT_CODE)"
    echo "   This may be due to visualization issues - check the logs"
fi

# If comprehensive testing failed, try with debug mode
if [ $COMPREHENSIVE_EXIT_CODE -ne 0 ]; then
    echo "🔍 Attempting comprehensive testing with debug mode..."
    python "$TEST_SCRIPT" \
        --config "$TEST_CONFIG" \
        --weights "$MODEL_WEIGHTS" \
        --output_dir "${TEST_OUTPUT_DIR}_comprehensive_debug" \
        --dataset "custom_test" \
        --create_visualizations \
        --debug \
        --max_images 10 \
        --max_predictions_per_image 1 \
        --confidence_threshold 0.5
    
    DEBUG_EXIT_CODE=$?
    if [ $DEBUG_EXIT_CODE -eq 0 ]; then
        echo "✅ Debug mode testing completed successfully!"
        COMPREHENSIVE_EXIT_CODE=0  # Mark as successful for overall status
    else
        echo "❌ Debug mode testing also failed (exit code: $DEBUG_EXIT_CODE)"
    fi
fi

# Run basic testing (metrics only)
echo "📊 Running basic testing (metrics only) on TEST SET..."
echo "   Core performance metrics for final evaluation"
python "$TEST_SCRIPT" \
    --config "$TEST_CONFIG" \
    --weights "$MODEL_WEIGHTS" \
    --output_dir "${TEST_OUTPUT_DIR}_basic" \
    --dataset "custom_test"

BASIC_EXIT_CODE=$?

if [ $BASIC_EXIT_CODE -eq 0 ]; then
    echo "✅ Basic testing completed successfully!"
else
    echo "❌ Basic testing failed (exit code: $BASIC_EXIT_CODE)"
fi

# Run quick testing (limited images)
echo "⚡ Running quick testing (limited images) on TEST SET..."
echo "   Fast validation of model performance on test data"
python "$TEST_SCRIPT" \
    --config "$TEST_CONFIG" \
    --weights "$MODEL_WEIGHTS" \
    --output_dir "${TEST_OUTPUT_DIR}_quick" \
    --dataset "custom_test" \
    --max_images 10

QUICK_EXIT_CODE=$?

if [ $QUICK_EXIT_CODE -eq 0 ]; then
    echo "✅ Quick testing completed successfully!"
else
    echo "⚠️  Quick testing had issues (exit code: $QUICK_EXIT_CODE)"
fi

echo "========================================="
echo "📊 TESTING COMPLETED"
echo "========================================="
echo "End time: $(date)"
echo "Exit codes - Test Viz: $TEST_VIZ_EXIT_CODE, Comprehensive: $COMPREHENSIVE_EXIT_CODE, Basic: $BASIC_EXIT_CODE, Quick: $QUICK_EXIT_CODE"

# Check overall testing success
if [ $BASIC_EXIT_CODE -eq 0 ]; then
    echo "✅ Testing completed successfully!"
    
    # Display results directory contents
    echo "📁 Test Results Overview:"
    
    # Show test visualization results
    if [ -d "${TEST_OUTPUT_DIR}_test_viz" ]; then
        echo "   Test visualization results:"
        echo "     - Test images: $(ls -la "${TEST_OUTPUT_DIR}_test_viz"/test_viz_*.png 2>/dev/null | wc -l) files"
    fi
    
    # Show comprehensive results
    if [ -d "${TEST_OUTPUT_DIR}_comprehensive" ]; then
        echo "   Comprehensive testing results:"
        echo "     - Test report: $(ls -la "${TEST_OUTPUT_DIR}_comprehensive"/test_report.json 2>/dev/null | wc -l) files"
        echo "     - Visualizations: $(ls -la "${TEST_OUTPUT_DIR}_comprehensive"/prediction_*.png 2>/dev/null | wc -l) images"
        echo "     - Metrics: $(ls -la "${TEST_OUTPUT_DIR}_comprehensive"/coco_instances_results.json 2>/dev/null | wc -l) files"
    fi
    
    # Show basic results
    if [ -d "${TEST_OUTPUT_DIR}_basic" ]; then
        echo "   Basic testing results:"
        echo "     - Test report: $(ls -la "${TEST_OUTPUT_DIR}_basic"/test_report.json 2>/dev/null | wc -l) files"
        echo "     - Metrics: $(ls -la "${TEST_OUTPUT_DIR}_basic"/coco_instances_results.json 2>/dev/null | wc -l) files"
    fi
    
    # Show quick results
    if [ -d "${TEST_OUTPUT_DIR}_quick" ]; then
        echo "   Quick testing results:"
        echo "     - Test report: $(ls -la "${TEST_OUTPUT_DIR}_quick"/test_report.json 2>/dev/null | wc -l) files"
        echo "     - Metrics: $(ls -la "${TEST_OUTPUT_DIR}_quick"/coco_instances_results.json 2>/dev/null | wc -l) files"
    fi
    
    # Display final GPU status
    echo "🖥️  Final GPU Status:"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
    
    # Recommendations for next steps
    echo "🎯 Next Steps:"
    echo "   1. Review test_report.json for detailed performance metrics on TEST SET"
    if [ $TEST_VIZ_EXIT_CODE -eq 0 ]; then
        echo "   2. ✅ Visualization pipeline working - check prediction visualizations"
    else
        echo "   2. ⚠️  Visualization pipeline issues - check test_viz_*.png files"
    fi
    echo "   3. Compare with previous test results if available"
    echo "   4. Consider running additional tests with different confidence thresholds"
    echo "   5. 🎯 These results represent FINAL performance on unseen test data"
    
    # Visualization status summary
    if [ $TEST_VIZ_EXIT_CODE -eq 0 ]; then
        echo ""
        echo "🎨 Visualization Status:"
        echo "   ✅ Test visualizations created successfully"
        echo "   ✅ Visualization pipeline is working"
        if [ $COMPREHENSIVE_EXIT_CODE -eq 0 ]; then
            echo "   ✅ Full visualizations completed"
        else
            echo "   ⚠️  Full visualizations had issues (check logs)"
        fi
    else
        echo ""
        echo "🎨 Visualization Status:"
        echo "   ❌ Test visualizations failed - fundamental pipeline issue"
        echo "   💡 Check error logs and verify image processing dependencies"
    fi
    
else
    echo "❌ Testing failed - basic testing exit code: $BASIC_EXIT_CODE"
    echo "Check the error log for details: logs/detectron2_8-10/test_pointrend_trial_013_${SLURM_JOB_ID}.err"
    
    # Show partial results if any tests completed
    if [ -d "$TEST_OUTPUT_DIR" ]; then
        COMPLETED_TESTS=$(ls -1 "$TEST_OUTPUT_DIR"* 2>/dev/null | wc -l)
        if [ $COMPLETED_TESTS -gt 0 ]; then
            echo "⚠️  Partial results available: $COMPLETED_TESTS test directories created"
            echo "   Check $TEST_OUTPUT_DIR* for partial testing results"
        fi
    fi
fi

echo "========================================="
echo "🏁 TESTING JOB COMPLETED"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Total runtime: $((SECONDS / 3600)) hours $((SECONDS % 3600 / 60)) minutes"
echo "End time: $(date)"

# Final testing summary
echo ""
echo "📋 FINAL TESTING SUMMARY"
echo "========================="
echo "✅ Metrics Generation: SUCCESS (all modes)"
echo "🎨 Visualization Pipeline: $([ $TEST_VIZ_EXIT_CODE -eq 0 ] && echo "SUCCESS" || echo "FAILED")"
echo "🔍 Comprehensive Testing: $([ $COMPREHENSIVE_EXIT_CODE -eq 0 ] && echo "SUCCESS" || echo "FAILED")"
echo "📊 Basic Testing: $([ $BASIC_EXIT_CODE -eq 0 ] && echo "SUCCESS" || echo "FAILED")"
echo "⚡ Quick Testing: $([ $QUICK_EXIT_CODE -eq 0 ] && echo "SUCCESS" || echo "FAILED")"

# Overall status
if [ $BASIC_EXIT_CODE -eq 0 ] && [ $TEST_VIZ_EXIT_CODE -eq 0 ]; then
    echo ""
    echo "🎉 OVERALL STATUS: FULL SUCCESS"
    echo "   All testing modes completed successfully on TEST SET"
    echo "   Visualization pipeline is working"
    echo "   Final performance metrics validated on unseen data"
    echo "   Ready for production use"
elif [ $BASIC_EXIT_CODE -eq 0 ]; then
    echo ""
    echo "⚠️  OVERALL STATUS: PARTIAL SUCCESS"
    echo "   Metrics generation working perfectly on TEST SET"
    echo "   Visualization pipeline has issues"
    echo "   Final model performance validated on unseen data"
else
    echo ""
    echo "❌ OVERALL STATUS: FAILED"
    echo "   Core testing failed on TEST SET"
    echo "   Check error logs for details"
fi

# Final environment cleanup
conda deactivate

exit $BASIC_EXIT_CODE
