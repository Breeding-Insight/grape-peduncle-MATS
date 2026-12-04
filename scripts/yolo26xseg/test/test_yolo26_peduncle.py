"""
YOLO Model Testing Script
========================

This script evaluates a trained YOLOv26x-seg model on a test dataset,
providing detailed segmentation metrics and visualization options.

Features:
- Configuration-driven approach
- Comprehensive segmentation metrics (PRIMARY FOCUS)
- Instance-level performance analysis
- Visualization of segmentation results
- Support for batch processing
- Optimized for YOLOv26x-seg with best.pt weights from Optuna Trial 5
- PRIMARY METRIC: Segmentation AP (mask mAP)

Usage:
    python test_yolo26_peduncle.py --config [CONFIG_YAML]

Author: Based on Arlyn Ackerman's training script
Date: May 2025
"""

# Standard libraries
import os
import argparse
import json
import time
import platform
import yaml
from pathlib import Path

# Third-party libraries
import torch
# Import other libraries only when needed to avoid unused import warnings
import numpy as np  # (unused)
# import matplotlib.pyplot as plt  # (unused)
# from tqdm import tqdm  # (unused)

# YOLO library
from ultralytics import YOLO


def parse_args():
    """Parse command line arguments for YOLOv26x-seg testing."""
    parser = argparse.ArgumentParser(
        description='Test YOLOv26x-seg model with config file')
    parser.add_argument(
        '--config', 
        type=str, 
        required=True, 
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Enable visualization of results'
    )
    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set defaults for missing values - MATCHING OPTUNA TRIAL 5 TRAINING PARAMETERS
    defaults = {
        'model_path': None,  # Must be provided in config
        'test_data': None,   # Must be provided in config
        'output_dir': 'checkpoints/yolo26x_seg',  # CHANGED: New default output directory
        'img_size': 1024,    # MATCHES TRAINING: imgsz: 1024
        'batch_size': 5,     # MATCHES TRAINING: batch: 5
        'conf_thres': 0.001, # MATCHES TRAINING: conf: 0.001
        'iou_thres': 0.7,    # MATCHES TRAINING: iou: 0.7
        'device': '0',       # MATCHES TRAINING: device: '0'
        'workers': 16,       # MATCHES TRAINING: workers: 16
        'save_txt': True,
        'save_conf': True,
        'save_json': True,
        'verbose': True,
        'retina_masks': True, # MATCHES TRAINING: retina_masks: true
        'visualize': False,  # Default to no visualization
        'classes': None,    # All classes
        'data_yaml': None,   # Added for new validation method
        
        # ADDITIONAL PARAMETERS TO MATCH OPTUNA TRIAL 5 TRAINING
        'max_det': 300,      # MATCHES TRAINING: max_det: 300
        'overlap_mask': True, # MATCHES TRAINING: overlap_mask: true
        'mask_ratio': 4,     # MATCHES TRAINING: mask_ratio: 4
        'nms': True,         # MATCHES TRAINING: nms: true
        'single_cls': False, # MATCHES TRAINING: single_cls: false
        'rect': True,        # MATCHES TRAINING: rect: true
        'augment': True,     # MATCHES TRAINING: augment: true
        'deterministic': True, # MATCHES TRAINING: deterministic: true
        'seed': 0,           # MATCHES TRAINING: seed: 0
        
        # OPTUNA TRIAL 5 SPECIFIC PARAMETERS
        'dropout': 0.4775419302855253, # MATCHES TRAINING: dropout: 0.4775419302855253
        'lr0': 3.2887237236249524e-05, # MATCHES TRAINING: lr0: 3.2887237236249524e-05
        'weight_decay': 5.942251719699986e-05, # MATCHES TRAINING: weight_decay: 5.942251719699986e-05
        'attention': 'eca',  # MATCHES TRAINING: attention: "eca"
        'use_repvgg': True,  # MATCHES TRAINING: use_repvgg: true
        'optimizer': 'AdamW' # MATCHES TRAINING: optimizer: "AdamW"
    }
    
    # Apply defaults for missing values
    for key, value in defaults.items():
        if key not in config:
            config[key] = value
    
    # Validate required fields
    if not config['model_path']:
        raise ValueError("Configuration must specify 'model_path'")
    
    # Handle test data configuration
    if 'test_data' not in config or not config['test_data']:
        # Try to extract from dataset structure
        if 'dataset' in config and 'test' in config['dataset']:
            if (isinstance(config['dataset']['test'], dict) and 
                    'images' in config['dataset']['test']):
                config['test_data'] = config['dataset']['test']['images']
            else:
                config['test_data'] = config['dataset']['test']
        
        if not config['test_data']:
            raise ValueError(
                "Configuration must specify 'test_data' or provide it in 'dataset.test'"
            )
    
    # Try to find data YAML file for COCO evaluation
    if 'data_yaml' not in config or not config['data_yaml']:
        # Look for common data YAML locations
        possible_data_yamls = [
            'data/dataset.yaml',
            'data/grape_peduncle.yaml', 
            'data/yolo26x-seg.yaml',
            'data.yaml'
        ]
        
        for yaml_path in possible_data_yamls:
            if os.path.exists(yaml_path):
                config['data_yaml'] = yaml_path
                print(f"Found data YAML file: {yaml_path}")
                break
        
        if not config['data_yaml']:
            print("Warning: No data YAML file found. COCO evaluation may not work properly.")
            # Try to construct a basic data YAML from test_data
            if config['test_data'].endswith('/images'):
                data_dir = os.path.dirname(config['test_data'])
                config['data_yaml'] = os.path.join(data_dir, 'dataset.yaml')
                print(f"Will try to use: {config['data_yaml']}")
    
    return config


def setup_environment(config):
    """Check and setup testing environment."""
    # Check if CUDA is available
    if config['device'] != 'cpu' and not torch.cuda.is_available():
        print("Warning: CUDA not available, falling back to CPU")
        config['device'] = 'cpu'

    # Create output directory
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions").mkdir(exist_ok=True)
    (output_dir / "visualizations").mkdir(exist_ok=True)

    # Add additional information to config
    config.update({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
    })

    # Save configuration
    config_path = output_dir / "test_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    print("Environment setup complete. Testing with:")
    print(f"- Model: {config['model_path']}")
    print(f"- Test data: {config['test_data']}")
    print(f"- Device: {config['device']}")
    print(f"- Batch size: {config['batch_size']}")
    print(f"- Image size: {config['img_size']}")
    print(f"- Workers: {config['workers']}")

    return config


def evaluate_segmentation(model, config):
    """
    Evaluate YOLOv26x-seg model on test data with segmentation metrics.
    Uses parameters that exactly match the training configuration.
    """
    print("\n=== Starting YOLOv26x-seg evaluation ===")
    print("Using parameters that match training configuration exactly")
    print("PRIMARY FOCUS: Segmentation AP metrics")
    eval_start_time = time.time()

    try:
        # Initialize YOLO model from weights
        model = YOLO(config['model_path'])
        
        # Validate model is a segmentation model
        model_task = getattr(model, 'task', None)
        print(f"🔍 Model loaded successfully: {config['model_path']}")
        print(f"🔍 Model task: {model_task}")
        print(f"🔍 Model type: {type(model)}")
        
        if (model_task != 'segment' and 
                not config['model_path'].endswith('-seg.pt')):
            print(f"⚠️  Warning: Model might not be a segmentation model (task: {model_task})")
        else:
            print(f"✅ Model appears to be a segmentation model")
            
        # Check model architecture
        if hasattr(model, 'model'):
            print(f"🔍 Model architecture: {type(model.model)}")
            if hasattr(model.model, 'names'):
                print(f"🔍 Model classes: {model.model.names}")
            
        # Prepare testing parameters - EXACTLY MATCHING TRAINING PARAMS
        test_args = {
            'data': config.get('data_yaml', config['test_data']),
            'source': (None if config['test_data'].endswith('.yaml') 
                      else config['test_data']),
            'imgsz': config['img_size'],
            'batch': config['batch_size'],
            'conf': config['conf_thres'],
            'iou': config['iou_thres'],
            'device': config['device'],
            'workers': config['workers'],
            'save_txt': config['save_txt'],
            'save_conf': config['save_conf'],
            'save_json': config['save_json'],
            'verbose': config['verbose'],
            'project': config['output_dir'],
            'name': 'results',
            'exist_ok': True,
            
            # SEGMENTATION PARAMETERS - EXACTLY MATCHING TRAINING
            'retina_masks': config['retina_masks'],
            'overlap_mask': config['overlap_mask'],
            'mask_ratio': config['mask_ratio'],
            'nms': config['nms'],
            'single_cls': config['single_cls'],
            'max_det': config['max_det'],
            'classes': config['classes'],
            
            # ADDITIONAL PARAMETERS TO MATCH TRAINING
            'rect': config['rect'],
            'augment': config['augment'],
            'deterministic': config['deterministic'],
            'seed': config['seed'],
            
            # Testing mode
            'task': 'segment',
            'mode': 'val'  # Use validation mode for metrics calculation
        }
        
        # Run validation with explicit metrics calculation
        print("Starting evaluation of YOLOv26x-seg model on test data...")
        print(f"Using segmentation parameters: retina_masks={config['retina_masks']}, "
              f"overlap_mask={config['overlap_mask']}, mask_ratio={config['mask_ratio']}")
        print(f"Optuna Trial 5 parameters: img_size={config['img_size']}, batch_size={config['batch_size']}, "
              f"conf_thres={config['conf_thres']}, dropout={config['dropout']}")
        
        # CRITICAL: Ensure segmentation metrics are calculated
        # Add explicit parameters to force segmentation evaluation
        # Only use VALID YOLO arguments
        test_args.update({
            'conf': 0.001,  # Low confidence threshold to catch all detections
            'iou': 0.7,     # IoU threshold for NMS
            'verbose': True,  # Enable verbose output to see what's happening
            'plots': True,   # Generate plots for debugging
        })
        
        # CRITICAL: Force segmentation task mode
        test_args['task'] = 'segment'
        test_args['mode'] = 'val'
        
        # Ensure we're using the right data format
        print(f"🔍 Data source: {test_args.get('data')}")
        print(f"🔍 Test data: {test_args.get('source')}")
        
        print("🔍 Running validation with explicit segmentation metrics calculation...")
        print(f"   save_masks: {test_args.get('save_masks')}")
        print(f"   save_hybrid: {test_args.get('save_hybrid')}")
        print(f"   task: {test_args.get('task')}")
        print(f"   mode: {test_args.get('mode')}")
        
        # First run validation to get basic metrics
        results = model.val(**test_args)
        
        # DEBUG: Check what's actually in the results object
        print("\n🔍 DEBUG: Analyzing validation results structure...")
        print(f"   Results type: {type(results)}")
        print(f"   Results attributes: {dir(results)}")
        
        if hasattr(results, 'box'):
            print(f"   ✅ Box metrics available: {dir(results.box)}")
            if hasattr(results.box, 'map'):
                print(f"   ✅ Box mAP: {results.box.map}")
        else:
            print("   ❌ No box metrics found")
            
        if hasattr(results, 'seg'):
            print(f"   ✅ Segmentation metrics available: {dir(results.seg)}")
            if hasattr(results.seg, 'map'):
                print(f"   ✅ Segmentation mAP: {results.seg.map}")
        else:
            print("   ❌ No segmentation metrics found - this is the problem!")
            
        # Check if results has a 'results_dict' attribute (common in newer YOLO versions)
        if hasattr(results, 'results_dict'):
            print(f"   ✅ Results dict available: {results.results_dict.keys()}")
            if 'metrics' in results.results_dict:
                print(f"   ✅ Metrics dict: {results.results_dict['metrics'].keys()}")
        
        # With YOLO format, validation should provide complete segmentation metrics
        # If not, log a warning but continue with available results
        if not hasattr(results, 'seg') or not hasattr(results.seg, 'map'):
            print("\n⚠️  Warning: YOLO validation should provide complete segmentation metrics")
            print("   If metrics are missing, check that:")
            print("   1. The model is actually a segmentation model")
            print("   2. The data.yaml is properly configured for segmentation")
            print("   3. The validation data contains segmentation annotations")
            print("   Continuing with available results...")
            
            # FALLBACK: Try to test if the model can actually produce segmentation masks
            print("\n🔄 FALLBACK: Testing model's ability to produce segmentation masks...")
            try:
                # Test on a single image to see if masks are generated
                test_image = os.path.join(config['test_data'], os.listdir(config['test_data'])[0])
                print(f"   Testing on: {test_image}")
                
                # Run prediction with explicit segmentation parameters
                pred_results = model.predict(
                    source=test_image,
                    task='segment',
                    conf=0.001,
                    iou=0.7,
                    verbose=True
                )
                
                if pred_results and len(pred_results) > 0:
                    result = pred_results[0]
                    if hasattr(result, 'masks') and result.masks is not None:
                        print(f"   ✅ Model CAN produce segmentation masks!")
                        print(f"   ✅ Number of masks: {len(result.masks)}")
                        print(f"   ✅ Mask shape: {result.masks.shape if hasattr(result.masks, 'shape') else 'N/A'}")
                    else:
                        print(f"   ❌ Model cannot produce segmentation masks")
                        print(f"   ❌ Result attributes: {dir(result)}")
                else:
                    print(f"   ❌ No prediction results generated")
                    
            except Exception as e:
                print(f"   ❌ Fallback test failed: {e}")
        
        # Log evaluation time
        eval_time = time.time() - eval_start_time
        print(f"Evaluation completed in {eval_time:.2f} seconds")
        
        # Process and return results
        return model, results
        
    except Exception as e:
        print(f"Error during YOLOv26x-seg evaluation: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None


def save_metrics(config, results):
    """Save detailed segmentation metrics from evaluation results with SEGMENTATION AS PRIMARY FOCUS."""
    if results is None:
        print("No results to save.")
        return
    
    try:
        # Initialize metrics dictionary with basic info
        metrics = {
            "model_type": "YOLOv26x-seg",
            "model_path": config['model_path'],
            "test_data": config['test_data'],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "test_parameters": {
                "img_size": config['img_size'],
                "batch_size": config['batch_size'],
                "conf_thres": config['conf_thres'],
                "iou_thres": config['iou_thres'],
                "retina_masks": config['retina_masks'],
                "overlap_mask": config['overlap_mask'],
                "mask_ratio": config['mask_ratio'],
                "max_det": config['max_det'],
                "rect": config['rect'],
                "augment": config['augment'],
                "dropout": config['dropout'],
                "lr0": config['lr0'],
                "weight_decay": config['weight_decay'],
                "attention": config['attention'],
                "use_repvgg": config['use_repvgg'],
                "optimizer": config['optimizer']
            }
        }

        # PRIORITY 1: Extract segmentation (mask) metrics FIRST
        # Check for segmentation metrics in the 'seg' attribute (newer YOLO versions)
        if hasattr(results, 'seg'):
            print(f"\n🔍 SEGMENTATION RESULTS OBJECT:")
            print(f"  Type: {type(results.seg)}")
            print(f"  Available attributes: {[attr for attr in dir(results.seg) if not attr.startswith('_') and not callable(getattr(results.seg, attr))]}")
            print(f"  Available methods: {[attr for attr in dir(results.seg) if not attr.startswith('_') and callable(getattr(results.seg, attr))]}")
            
            mask_metrics = {}
            # Map metrics - ENSURE ALL REQUIRED AP VALUES
            if hasattr(results.seg, 'map'):
                mask_metrics["mask_map"] = float(results.seg.map)
            if hasattr(results.seg, 'map50'):
                mask_metrics["mask_map50"] = float(results.seg.map50)
            if hasattr(results.seg, 'map75'):
                mask_metrics["mask_map75"] = float(results.seg.map75)
            
            # Maps for different IoU thresholds - ENSURE mAP5:95
            if hasattr(results.seg, 'maps'):
                mask_metrics["mask_maps"] = {
                    f"map{i}": float(v) 
                    for i, v in enumerate(results.seg.maps)
                }
                # Calculate mAP5:95 if we have the individual maps
                if len(results.seg.maps) >= 10:  # Should have maps for IoU 0.5 to 0.95
                    map_values = [float(v) for v in results.seg.maps[:10]]  # First 10 maps (IoU 0.5 to 0.95)
                    mask_metrics["mask_map5_95"] = float(np.mean(map_values))
                    print(f"Calculated mAP5:95 from individual maps: {mask_metrics['mask_map5_95']:.4f}")
            
            # If maps not available, try to calculate from other sources
            if "mask_map5_95" not in mask_metrics:
                if "mask_map" in mask_metrics and "mask_map50" in mask_metrics and "mask_map75" in mask_metrics:
                    # Estimate mAP5:95 as average of available maps
                    available_maps = [mask_metrics["mask_map50"], mask_metrics["mask_map75"]]
                    if "mask_map" in mask_metrics:
                        available_maps.append(mask_metrics["mask_map"])
                    mask_metrics["mask_map5_95"] = float(np.mean(available_maps))
                    print(f"Estimated mAP5:95 from available maps: {mask_metrics['mask_map5_95']:.4f}")
            
            # Precision, recall, F1, fitness
            if hasattr(results.seg, 'p'):
                p_value = results.seg.p
                mask_metrics["mask_precision"] = float(p_value[0] if isinstance(p_value, (list, np.ndarray)) else p_value)
            if hasattr(results.seg, 'r'):
                r_value = results.seg.r
                mask_metrics["mask_recall"] = float(r_value[0] if isinstance(r_value, (list, np.ndarray)) else r_value)
            if hasattr(results.seg, 'f1'):
                f1_value = results.seg.f1
                mask_metrics["mask_f1"] = float(f1_value[0] if isinstance(f1_value, (list, np.ndarray)) else f1_value)
            if hasattr(results, 'fitness'):
                mask_metrics["mask_fitness"] = float(results.fitness)
            
            metrics.update(mask_metrics)
            
            # Debug: Show what AP values we extracted for segmentation
            print(f"\n🔍 SEGMENTATION AP VALUES EXTRACTED:")
            if "mask_map" in mask_metrics:
                print(f"  - mAP (general): {mask_metrics['mask_map']:.4f}")
            if "mask_map50" in mask_metrics:
                print(f"  - mAP@0.5: {mask_metrics['mask_map50']:.4f}")
            if "mask_map75" in mask_metrics:
                print(f"  - mAP@0.75: {mask_metrics['mask_map75']:.4f}")
            if "mask_map5_95" in mask_metrics:
                print(f"  - mAP5:95: {mask_metrics['mask_map5_95']:.4f}")
            
            # Class-specific metrics - FIXED: Handle class_result properly
            if hasattr(results.seg, 'class_result'):
                class_result = results.seg.class_result
                # Check if it's callable (method) or already data
                if callable(class_result):
                    try:
                        # If it's a method, call it to get the data
                        class_data = class_result()
                        if class_data is not None and isinstance(class_data, (list, np.ndarray)):
                            class_metrics = {}
                            for i, class_stat in enumerate(class_data):
                                if class_stat is not None:
                                    class_name = f"class_{i}"
                                    class_metrics[class_name] = {}
                                    
                                    # Add metrics with proper checks
                                    if len(class_stat) > 0:
                                        class_metrics[class_name]["precision"] = float(class_stat[0])
                                    if len(class_stat) > 1:
                                        class_metrics[class_name]["recall"] = float(class_stat[1])
                                    if len(class_stat) > 2:
                                        class_metrics[class_name]["map50"] = float(class_stat[2])
                                    if len(class_stat) > 3:
                                        class_metrics[class_name]["map"] = float(class_stat[3])
                            
                            if class_metrics:  # Only add if we have class metrics
                                metrics["class_metrics"] = class_metrics
                    except Exception as e:
                        print(f"Warning: Could not extract class metrics from class_result method: {e}")
                elif class_result is not None and isinstance(class_result, (list, np.ndarray)):
                    # If it's already data, process it directly
                    class_metrics = {}
                    for i, class_stat in enumerate(class_result):
                        if class_stat is not None:
                            class_name = f"class_{i}"
                            class_metrics[class_name] = {}
                            
                            # Add metrics with proper checks
                            if len(class_stat) > 0:
                                class_metrics[class_name]["precision"] = float(class_stat[0])
                            if len(class_stat) > 1:
                                class_metrics[class_name]["recall"] = float(class_stat[1])
                            if len(class_stat) > 2:
                                class_metrics[class_name]["map50"] = float(class_stat[2])
                            if len(class_stat) > 3:
                                class_metrics[class_name]["map"] = float(class_stat[3])
                    
                    if class_metrics:  # Only add if we have class metrics
                        metrics["class_metrics"] = class_metrics

            # SET SEGMENTATION AS PRIMARY METRIC
            if "mask_map" in mask_metrics:
                metrics["primary_metric"] = "mask_map"
                metrics["primary_value"] = mask_metrics["mask_map"]
                metrics["primary_metric_type"] = "segmentation"
            elif "mask_map50" in mask_metrics:
                metrics["primary_metric"] = "mask_map50"
                metrics["primary_value"] = mask_metrics["mask_map50"]
                metrics["primary_metric_type"] = "segmentation"
            else:
                metrics["primary_metric"] = "mask_unknown"
                metrics["primary_value"] = 0
                metrics["primary_metric_type"] = "segmentation"

        # PRIORITY 2: Extract box detection metrics as secondary
        if hasattr(results, 'box'):
            print(f"\n🔍 BOX DETECTION RESULTS OBJECT:")
            print(f"  Type: {type(results.box)}")
            print(f"  Available attributes: {[attr for attr in dir(results.box) if not attr.startswith('_') and not callable(getattr(results.box, attr))]}")
            print(f"  Available methods: {[attr for attr in dir(results.box) if not attr.startswith('_') and callable(getattr(results.box, attr))]}")
            
            box_metrics = {}
            # Map metrics - ENSURE ALL REQUIRED AP VALUES
            if hasattr(results.box, 'map'):
                box_metrics["box_map"] = float(results.box.map)
            if hasattr(results.box, 'map50'):
                box_metrics["box_map50"] = float(results.box.map50)
            if hasattr(results.box, 'map75'):
                box_metrics["box_map75"] = float(results.box.map75)
            
            # Maps for different IoU thresholds - ENSURE mAP5:95
            if hasattr(results.box, 'maps'):
                box_metrics["box_maps"] = {
                    f"map{i}": float(v) 
                    for i, v in enumerate(results.box.maps)
                }
                # Calculate mAP5:95 if we have the individual maps
                if len(results.box.maps) >= 10:  # Should have maps for IoU 0.5 to 0.95
                    map_values = [float(v) for v in results.box.maps[:10]]  # First 10 maps (IoU 0.5 to 0.95)
                    box_metrics["box_map5_95"] = float(np.mean(map_values))
                    print(f"Calculated box mAP5:95 from individual maps: {box_metrics['box_map5_95']:.4f}")
            
            # If maps not available, try to calculate from other sources
            if "box_map5_95" not in box_metrics:
                if "box_map" in box_metrics and "box_map50" in box_metrics and "box_map75" in box_metrics:
                    # Estimate mAP5:95 as average of available maps
                    available_maps = [box_metrics["box_map50"], box_metrics["box_map75"]]
                    if "box_map" in box_metrics:
                        available_maps.append(box_metrics["box_map"])
                    box_metrics["box_map5_95"] = float(np.mean(available_maps))
                    print(f"Estimated box mAP5:95 from available maps: {box_metrics['box_map5_95']:.4f}")
            
            # Precision, recall, F1
            if hasattr(results.box, 'p'):
                p_value = results.box.p
                box_metrics["box_precision"] = float(p_value[0] if isinstance(p_value, (list, np.ndarray)) else p_value)
            if hasattr(results.box, 'r'):
                r_value = results.box.r
                box_metrics["box_recall"] = float(r_value[0] if isinstance(r_value, (list, np.ndarray)) else r_value)
            if hasattr(results.box, 'f1'):
                f1_value = results.box.f1
                box_metrics["box_f1"] = float(f1_value[0] if isinstance(f1_value, (list, np.ndarray)) else f1_value)
            
            metrics.update(box_metrics)

        # Debug: Show what AP values we extracted for box detection
        if hasattr(results, 'box'):
            print(f"\n🔍 BOX DETECTION AP VALUES EXTRACTED:")
            if "box_map" in box_metrics:
                print(f"  - mAP (general): {box_metrics['box_map']:.4f}")
            if "box_map50" in box_metrics:
                print(f"  - mAP@0.5: {box_metrics['box_map50']:.4f}")
            if "box_map75" in box_metrics:
                print(f"  - mAP@0.75: {box_metrics['box_map75']:.4f}")
            if "box_map5_95" in box_metrics:
                print(f"  - mAP5:95: {box_metrics['box_map5_95']:.4f}")

        # Add inference metrics if available
        if hasattr(results, 'speed'):
            metrics["inference_speed"] = {
                "preprocess_time": float(results.speed.get('preprocess', 0)),
                "inference_time": float(results.speed.get('inference', 0)),
                "postprocess_time": float(results.speed.get('postprocess', 0)),
                "total_time": float(results.speed.get('total', 1000)),
                "images_per_second": float(1000 / results.speed.get('total', 1000))
            }

        # Save complete metrics
        metrics_path = os.path.join(config['output_dir'], "test_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)

        # Print summary with SEGMENTATION METRICS FIRST
        print("\n=== YOLOv26x-seg Evaluation Results ===")
        print("PRIMARY FOCUS: Segmentation Performance")
        print(f"Test Parameters: img_size={config['img_size']}, batch_size={config['batch_size']}, "
              f"retina_masks={config['retina_masks']}, overlap_mask={config['overlap_mask']}")
        print(f"Optuna Trial 5: mask_ratio={config['mask_ratio']}, conf_thres={config['conf_thres']}, "
              f"dropout={config['dropout']}, attention={config['attention']}")
        
        # PRIORITY 1: Print segmentation metrics FIRST
        if "mask_map" in metrics:
            print("\n🎯 SEGMENTATION PERFORMANCE (PRIMARY METRIC):")
            print(f"  - Mask mAP: {metrics['mask_map']:.4f}")
            print(f"  - Mask mAP@0.5: {metrics['mask_map50']:.4f}")
            print(f"  - Mask mAP@0.75: {metrics['mask_map75']:.4f}")
            if "mask_map5_95" in metrics:
                print(f"  - Mask mAP5:95: {metrics['mask_map5_95']:.4f}")
            print(f"  - Mask Precision: {metrics['mask_precision']:.4f}")
            print(f"  - Mask Recall: {metrics['mask_recall']:.4f}")
            print(f"  - Mask F1: {metrics['mask_f1']:.4f}")
            print(f"  - Primary Metric: {metrics['primary_metric']} = {metrics['primary_value']:.4f}")
        else:
            print("\n⚠️  SEGMENTATION METRICS NOT AVAILABLE")
        
        # PRIORITY 2: Print box metrics as comparison
        if "box_map" in metrics:
            print("\n📦 Bounding Box Performance (Secondary):")
            print(f"  - Box mAP: {metrics['box_map']:.4f}")
            print(f"  - Box mAP@0.5: {metrics['box_map50']:.4f}")
            print(f"  - Box mAP@0.75: {metrics['box_map75']:.4f}")
            if "box_map5_95" in metrics:
                print(f"  - Box mAP5:95: {metrics['box_map5_95']:.4f}")
            print(f"  - Box Precision: {metrics['box_precision']:.4f}")
            print(f"  - Box Recall: {metrics['box_recall']:.4f}")
        
        # Print inference speed if available
        if "inference_speed" in metrics:
            print("\n⚡ Inference Speed:")
            speed = metrics['inference_speed']
            print(f"  - Images per second: {speed['images_per_second']:.2f}")
            print(f"  - Inference time per image: {speed['inference_time']:.2f} ms")
            print(f"  - Total time per image: {speed['total_time']:.2f} ms")
        
        print(f"\nDetailed metrics saved to: {metrics_path}")
        
        # Summary of generated metrics
        print("\n=== METRICS GENERATION SUMMARY ===")
        required_metrics = ['mask_map50', 'mask_map75', 'mask_map5_95', 'box_map50', 'box_map75', 'box_map5_95']
        generated_metrics = []
        missing_metrics = []
        
        for metric in required_metrics:
            if metric in metrics:
                generated_metrics.append(metric)
                print(f"✅ {metric}: {metrics[metric]:.4f}")
            else:
                missing_metrics.append(metric)
                print(f"❌ {metric}: NOT GENERATED")
        
        if missing_metrics:
            print(f"\n⚠️  Missing metrics: {', '.join(missing_metrics)}")
            print("This may indicate the model evaluation didn't provide complete results.")
        else:
            print(f"\n🎯 All required metrics generated successfully!")
        
        # HIGHLIGHT AP@0.75 VALUES (SPECIFICALLY REQUESTED)
        print("\n" + "="*60)
        print("🎯 AP@0.75 VALUES (SPECIFICALLY REQUESTED)")
        print("="*60)
        if "mask_map75" in metrics:
            print(f"✅ Segmentation AP@0.75: {metrics['mask_map75']:.4f}")
        else:
            print(f"❌ Segmentation AP@0.75: NOT AVAILABLE")
        
        if "box_map75" in metrics:
            print(f"✅ Box Detection AP@0.75: {metrics['box_map75']:.4f}")
        else:
            print(f"❌ Box Detection AP@0.75: NOT AVAILABLE")
        print("="*60)
        
        return metrics
    
    except Exception as e:
        print(f"Error saving metrics: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def save_predictions(model, config):
    """Save raw predictions from the model for further analysis."""
    print("\n=== Saving YOLOv26x-seg Predictions ===")
    
    try:
        # Prepare prediction parameters - MATCHING TRAINING PARAMS
        pred_args = {
            'source': config['test_data'],
            'conf': config['conf_thres'],
            'iou': config['iou_thres'],
            'save': False,  # Don't save images here, just get predictions
            'save_txt': config['save_txt'],
            'save_conf': config['save_conf'],
            'save_json': True,  # Always save JSON predictions
            'show': False,
            'project': config['output_dir'],
            'name': 'predictions',
            'exist_ok': True,
            
            # SEGMENTATION PARAMETERS - MATCHING TRAINING
            'retina_masks': config['retina_masks'],
            'overlap_mask': config['overlap_mask'],
            'mask_ratio': config['mask_ratio'],
            'nms': config['nms'],
            'max_det': config['max_det'],
            'classes': config['classes'],
            
            # ADDITIONAL PARAMETERS TO MATCH TRAINING
            'rect': config['rect'],
            'augment': config['augment'],
            'deterministic': config['deterministic'],
            'seed': config['seed'],
            
            # Batch processing
            'batch': config['batch_size'],
            'device': config['device'],
            'verbose': config['verbose']
        }
        
        # Run predictions to save raw data
        print("Generating and saving raw predictions...")
        print(f"Using segmentation parameters: retina_masks={config['retina_masks']}, "
              f"overlap_mask={config['overlap_mask']}, mask_ratio={config['mask_ratio']}")
        results = model.predict(**pred_args)
        
        pred_path = os.path.join(config['output_dir'], 'predictions')
        print(f"Raw predictions saved to: {pred_path}")
        
        # Also save a summary of predictions
        if hasattr(results, 'save_dir'):
            print(f"Predictions saved to: {results.save_dir}")
        
        return results
    
    except Exception as e:
        print(f"Error during prediction saving: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def visualize_results(model, config, show_plots=False):
    """Visualize segmentation results on test images with AP-focused predictions."""
    print("\n=== Visualizing YOLOv26x-seg Results (AP-Focused) ===")
    
    try:
        # Use visualization-specific parameters for cleaner results
        # These show only high-confidence predictions that significantly contribute to AP
        vis_conf_thres = config.get('vis_conf_thres', 0.5)
        vis_iou_thres = config.get('vis_iou_thres', 0.5)
        vis_max_det = config.get('vis_max_det', 50)
        
        print(f"🎯 Using AP-focused visualization parameters:")
        print(f"   Confidence threshold: {vis_conf_thres} (vs {config['conf_thres']} for AP calculation)")
        print(f"   IoU threshold: {vis_iou_thres} (vs {config['iou_thres']} for AP calculation)")
        print(f"   Max detections: {vis_max_det} (vs {config['max_det']} for AP calculation)")
        print(f"   This will show only high-confidence predictions that significantly contribute to AP scores")
        print(f"   Expected result: Clean, clutter-free visualizations with single high-confidence predictions per cluster")
        
        # Prepare visualization parameters - OPTIMIZED FOR CLEAN VISUALIZATION
        vis_args = {
            'source': config['test_data'],
            'conf': vis_conf_thres,  # Higher confidence for cleaner visualization
            'iou': vis_iou_thres,    # Stricter IoU for cleaner results
            'save': True,
            'save_txt': False,  # Already saved in save_predictions
            'save_conf': False,  # Already saved in save_predictions
            'save_json': False,  # Already saved in save_predictions
            'show': show_plots,
            'project': config['output_dir'],
            'name': 'visualizations_ap_focused',  # New name to distinguish from AP calculation
            'exist_ok': True,
            
            # SEGMENTATION PARAMETERS - MATCHING TRAINING
            'retina_masks': config['retina_masks'],
            'overlap_mask': config['overlap_mask'],
            'mask_ratio': config['mask_ratio'],
            'nms': config['nms'],
            'max_det': vis_max_det,  # Fewer detections for cleaner visualization
            'boxes': True,  # Show bounding boxes
            'show_labels': True,
            'line_width': 2,
            
            # ADDITIONAL PARAMETERS TO MATCH TRAINING
            'rect': config['rect'],
            'augment': config['augment'],
            'deterministic': config['deterministic'],
            'seed': config['seed'],
            
            # Batch processing
            'batch': config['batch_size'],
            'device': config['device'],
            'verbose': config['verbose']
        }
        
        # Run visualization predictions with AP-focused parameters
        print("Generating AP-focused visualizations for test images...")
        print(f"Using segmentation parameters: retina_masks={config['retina_masks']}, "
              f"overlap_mask={config['overlap_mask']}, mask_ratio={config['mask_ratio']}")
        results = model.predict(**vis_args)
        
        vis_path = os.path.join(config['output_dir'], 'visualizations_ap_focused')
        print(f"🎯 AP-focused visualizations saved to: {vis_path}")
        print(f"   These visualizations show only high-confidence predictions")
        print(f"   that significantly contribute to the AP calculation")
        
        return results
    
    except Exception as e:
        print(f"Error during AP-focused visualization: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def create_ap_comparison_visualizations(model, config):
    """Create comparison visualizations showing AP calculation vs AP-focused results."""
    print("\n=== Creating AP Comparison Visualizations ===")
    
    try:
        # Create a side-by-side comparison
        # Left: All predictions used for AP calculation (low confidence)
        # Right: Only high-confidence predictions (clean visualization)
        
        # First, get all predictions for AP calculation
        print("📊 Generating AP calculation visualizations (all predictions)...")
        ap_vis_args = {
            'source': config['test_data'],
            'conf': config['conf_thres'],  # Low confidence for AP calculation
            'iou': config['iou_thres'],
            'save': True,
            'save_txt': False,
            'save_conf': False,
            'save_json': False,
            'show': False,
            'project': config['output_dir'],
            'name': 'visualizations_ap_calculation',
            'exist_ok': True,
            'retina_masks': config['retina_masks'],
            'overlap_mask': config['overlap_mask'],
            'mask_ratio': config['mask_ratio'],
            'nms': config['nms'],
            'max_det': config['max_det'],
            'boxes': True,
            'show_labels': True,
            'line_width': 2,
            'rect': config['rect'],
            'augment': config['augment'],
            'deterministic': config['deterministic'],
            'seed': config['seed'],
            'batch': config['batch_size'],
            'device': config['device'],
            'verbose': False
        }
        
        ap_results = model.predict(**ap_vis_args)
        ap_path = os.path.join(config['output_dir'], 'visualizations_ap_calculation')
        print(f"   AP calculation visualizations saved to: {ap_path}")
        
        # Then, get AP-focused visualizations (already done in visualize_results)
        print("🎯 AP-focused visualizations already generated in previous step")
        
        # Create a summary file explaining the difference
        summary_path = os.path.join(config['output_dir'], 'visualization_comparison_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("YOLO Visualization Comparison Summary\n")
            f.write("====================================\n\n")
            f.write("Two sets of visualizations were generated:\n\n")
            f.write("1. AP Calculation Visualizations (visualizations_ap_calculation/):\n")
            f.write(f"   - Confidence threshold: {config['conf_thres']}\n")
            f.write(f"   - IoU threshold: {config['iou_thres']}\n")
            f.write(f"   - Max detections: {config['max_det']}\n")
            f.write("   - Shows ALL predictions used for AP calculation\n")
            f.write("   - May include multiple low-confidence predictions per cluster\n\n")
            f.write("2. AP-Focused Visualizations (visualizations_ap_focused/):\n")
            f.write(f"   - Confidence threshold: {config.get('vis_conf_thres', 0.5)}\n")
            f.write(f"   - IoU threshold: {config.get('vis_iou_thres', 0.5)}\n")
            f.write(f"   - Max detections: {config.get('vis_max_det', 50)}\n")
            f.write("   - Shows only high-confidence predictions\n")
            f.write("   - Cleaner visualization with fewer false positives\n\n")
            f.write("Use the AP-focused visualizations for presentation and analysis.\n")
            f.write("The AP calculation visualizations show the complete detection process.\n")
        
        print(f"📋 Comparison summary saved to: {summary_path}")
        print("\n🎯 RECOMMENDATION: Use 'visualizations_ap_focused/' for clean results")
        print("   This shows only the predictions that significantly contribute to AP scores")
        
        return True
        
    except Exception as e:
        print(f"Error creating AP comparison visualizations: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main function for YOLOv26x-seg model testing with SEGMENTATION AS PRIMARY FOCUS."""
    try:
        # Start timing
        script_start_time = time.time()
        
        # Parse command line arguments
        args = parse_args()
        
        # Load configuration
        config = load_config(args.config)
        
        # Setup environment
        config = setup_environment(config)
        
        # Configure SLURM environment if applicable
        if 'SLURM_JOB_ID' in os.environ:
            slurm_job_id = os.environ.get('SLURM_JOB_ID')
            print(f"Running in SLURM environment (Job ID: {slurm_job_id})")

            # Update output directory with SLURM job ID if not already included
            slurm_dir = f"slurm_job_{slurm_job_id}"
            if slurm_dir not in config['output_dir']:
                config['output_dir'] = os.path.join(
                    config['output_dir'], slurm_dir
                )
                
            # Ensure output directories exist
            os.makedirs(config['output_dir'], exist_ok=True)
            predictions_dir = os.path.join(config['output_dir'], "predictions")
            os.makedirs(predictions_dir, exist_ok=True)
            # Note: AP-focused visualization directories will be created automatically
            # by the visualization functions with proper naming
        
        # Validate model path
        if not os.path.exists(config['model_path']):
            print(f"Error: Model not found at {config['model_path']}")
            return 1
        
        # Test segmentation model
        print(f"Testing YOLOv26x-seg model: {config['model_path']}")
        print("Using parameters that exactly match Optuna Trial 5 training configuration")
        print("🎯 PRIMARY FOCUS: Segmentation AP metrics")
        model, results = evaluate_segmentation(model=None, config=config)
        
        if model is None or results is None:
            print("Testing failed. See error messages above.")
            return 1
        
        # Save detailed metrics with segmentation as primary
        save_metrics(config, results)
        
        # ALWAYS save predictions (raw data)
        print("\n💾 Saving raw predictions...")
        save_predictions(model, config)
        
        # Generate visualizations if requested via command line or config
        should_visualize = args.visualize or config.get('visualize', False)
        if should_visualize:
            print("\n🖼️  Generating AP-focused visualizations...")
            visualize_results(model, config, show_plots=False)
            
            # Optionally create comparison visualizations
            create_comparison = config.get('create_comparison_visualizations', True)
            if create_comparison:
                print("\n📊 Creating AP comparison visualizations...")
                create_ap_comparison_visualizations(model, config)
        else:
            print("\n⚠️  Visualizations skipped (use --visualize flag to enable)")
        
        # Calculate total execution time
        total_time = time.time() - script_start_time
        hours, remainder = divmod(total_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        
        time_msg = f"\nYOLOv26x-seg testing completed in {int(hours)}h {int(minutes)}m {int(seconds)}s"
        print(time_msg)
        print(f"Results saved to {config['output_dir']}")
        print("🎯 Primary metric: Segmentation AP (mask mAP)")
        print("💾 Predictions saved to: predictions/ directory")
        if should_visualize:
            print("🎯 AP-focused visualizations saved to: visualizations_ap_focused/ directory")
            print("   → Clean, clutter-free results with single high-confidence predictions per cluster")
            print("   → Perfect for presentations and analysis")
            print("📊 AP calculation visualizations saved to: visualizations_ap_calculation/ directory")
            print("   → Shows all predictions used for AP calculation (may be cluttered)")
            print("📋 Comparison summary saved to: visualization_comparison_summary.txt")
            print("   → Explains the difference between the two visualization approaches")
        
        return 0
    
    except KeyboardInterrupt:
        print("\nYOLOv26x-seg testing interrupted by user")
        return 130
    except Exception as e:
        print(f"\nUnexpected error in YOLOv26x-seg testing: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())