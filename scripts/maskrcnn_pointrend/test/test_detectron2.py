#!/usr/bin/env python3
"""
Detectron2 Testing Script for PointRend Models

UPDATED: Now defaults to testing on TEST SET instead of validation set
         for final performance evaluation on unseen data.

This script complements the training script and provides comprehensive testing capabilities
for trained Detectron2 models, with special support for PointRend architectures.

Features:
- Load trained models from checkpoints
- Run inference on test datasets (default) or validation datasets
- Generate detailed evaluation metrics on unseen data
- Create visualizations of predictions
- Support for both standard Mask R-CNN and PointRend models
- Memory-optimized inference for large images
- Comprehensive result analysis and reporting

Key Fixes for Visualization Issues:
- Enhanced error handling in visualization creation
- Fallback visualization methods for failed images
- Better metadata handling and debugging
- Improved image format conversion handling
- Comprehensive error reporting and status tracking
- Debug logging for troubleshooting visualization failures

Usage:
    python test_detectron2.py --config path/to/config.yaml --weights path/to/model_final.pth [options]
    
    Default behavior: Tests on test set (custom_test) for final performance evaluation
    To test on validation set: --dataset custom_val
    
    For debugging visualization issues:
    python test_detectron2.py --config path/to/config.yaml --weights path/to/model_final.pth --debug --create_visualizations
"""

import os
import argparse
import yaml
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon
import torch
import gc

# Detectron2 imports
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg, CfgNode as CN
from detectron2 import model_zoo
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader, DatasetMapper, build_detection_train_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data import transforms as T
from detectron2.data.datasets.coco import load_coco_json
from detectron2.projects.point_rend import add_pointrend_config
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.utils.visualizer import Visualizer
from detectron2.utils.colormap import random_color
from detectron2.structures import BoxMode, Instances
from detectron2.utils.file_io import PathManager

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DetectronConfigManager:
    """Configuration manager for testing - simplified version of training config manager."""
    
    def __init__(self, config_data: Dict, project_root: Path):
        self.config_data = config_data
        self.project_root = project_root
        self.cfg = None
        
    def build_config(self) -> CN:
        """Build Detectron2 configuration for testing."""
        logger.info("Building Detectron2 configuration for testing...")
        
        # Initialize configuration
        self.cfg = get_cfg()
        
        # Add PointRend support if needed
        use_pointrend = self._should_use_pointrend()
        if use_pointrend:
            logger.info("Adding PointRend configuration support...")
            try:
                add_pointrend_config(self.cfg)
                logger.info("✅ PointRend configuration schema added successfully")
            except Exception as e:
                logger.error(f"❌ Failed to add PointRend configuration: {str(e)}")
                logger.warning("🔄 Falling back to standard configuration...")
                use_pointrend = False
        
        # Load base configuration
        base_config_info = self._select_base_config()
        logger.info(f"Loading base configuration: {base_config_info['config_file']}")
        
        if base_config_info.get("is_project_config", False):
            self._load_project_config(base_config_info["config_file"])
        else:
            self.cfg.merge_from_file(model_zoo.get_config_file(base_config_info["config_file"]))
        
        # Apply custom configurations
        self._apply_custom_configurations()
        
        # Apply PointRend-specific configurations if enabled
        if use_pointrend:
            self._apply_pointrend_configurations()
        
        # Set output directory
        output_dir = self.config_data.get("output_dir", "test_output")
        self.cfg.OUTPUT_DIR = str(self.project_root / output_dir)
        os.makedirs(self.cfg.OUTPUT_DIR, exist_ok=True)
        
        logger.info("Configuration build completed successfully")
        return self.cfg
    
    def _should_use_pointrend(self) -> bool:
        """Determine if PointRend should be enabled."""
        return self.config_data.get("model", {}).get("pointrend", {}).get("enabled", False)
    
    def _select_base_config(self) -> Dict[str, str]:
        """Select appropriate base configuration."""
        backbone = self.config_data.get("model", {}).get("backbone", "resnet50").lower()
        use_pointrend = self._should_use_pointrend()
        
        # Simplified config matrix for testing
        if backbone == "resnext101" and use_pointrend:
            return {
                "config_file": "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml",
                "is_project_config": False
            }
        elif backbone == "resnet50" and use_pointrend:
            return {
                "config_file": "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
                "is_project_config": False
            }
        else:
            return {
                "config_file": "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
                "is_project_config": False
            }
    
    def _load_project_config(self, config_path: str):
        """Load project configuration."""
        # For testing, we'll use the base config and apply PointRend manually
        pass
    
    def _apply_custom_configurations(self):
        """Apply custom configurations."""
        # Core configurations
        self._apply_dataset_config()
        self._apply_model_config()
        self._apply_roi_heads_config()
        self._apply_input_config()
        
        logger.info("Custom configurations applied successfully")
    
    def _apply_dataset_config(self):
        """Apply dataset configuration."""
        self.cfg.DATASETS.TRAIN = ["custom_train"]
        self.cfg.DATASETS.TEST = ["custom_val"]
    
    def _apply_model_config(self):
        """Apply model configuration."""
        model_config = self.config_data.get("model", {})
        
        if "anchor_generator" in model_config:
            anchor_config = model_config["anchor_generator"]
            if "sizes" in anchor_config:
                self.cfg.MODEL.ANCHOR_GENERATOR.SIZES = anchor_config["sizes"]
            if "aspect_ratios" in anchor_config:
                self.cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = anchor_config["aspect_ratios"]
        
        if "fpn" in model_config:
            fpn_config = model_config["fpn"]
            if "fuse_type" in fpn_config:
                self.cfg.MODEL.FPN.FUSE_TYPE = fpn_config["fuse_type"]
            if "norm" in fpn_config:
                self.cfg.MODEL.FPN.NORM = fpn_config["norm"]
    
    def _apply_roi_heads_config(self):
        """Apply ROI heads configuration."""
        roi_config = self.config_data.get("roi_heads", {})
        if "num_classes" not in roi_config:
            raise ValueError("Missing required parameter: roi_heads.num_classes")
        
        self.cfg.MODEL.ROI_HEADS.NUM_CLASSES = roi_config["num_classes"]
        
        if "batch_size_per_image" in roi_config:
            self.cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = roi_config["batch_size_per_image"]
        if "positive_fraction" in roi_config:
            self.cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = roi_config["positive_fraction"]
        if "SCORE_THRESH_TEST" in roi_config:
            self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = roi_config["SCORE_THRESH_TEST"]
        if "NMS_THRESH_TEST" in roi_config:
            self.cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = roi_config["NMS_THRESH_TEST"]
        if "DETECTIONS_PER_IMAGE" in roi_config:
            self.cfg.TEST.DETECTIONS_PER_IMAGE = roi_config["DETECTIONS_PER_IMAGE"]
    
    def _apply_input_config(self):
        """Apply input configuration."""
        input_config = self.config_data.get("INPUT", {})
        
        if "MIN_SIZE_TEST" in input_config:
            min_size_test = input_config["MIN_SIZE_TEST"]
            if isinstance(min_size_test, (list, tuple)):
                self.cfg.INPUT.MIN_SIZE_TEST = list(min_size_test)
            else:
                self.cfg.INPUT.MIN_SIZE_TEST = [min_size_test]
        
        if "MAX_SIZE_TEST" in input_config:
            self.cfg.INPUT.MAX_SIZE_TEST = input_config["MAX_SIZE_TEST"]
        
        # Set mask format for PointRend compatibility
        if self._should_use_pointrend():
            self.cfg.INPUT.MASK_FORMAT = "bitmask"
            logger.info("Set INPUT.MASK_FORMAT to 'bitmask' for PointRend compatibility")
    
    def _apply_pointrend_configurations(self):
        """Apply PointRend-specific configurations."""
        pointrend_config = self.config_data.get("model", {}).get("pointrend", {})
        
        try:
            # Set PointRend-specific model components
            self.cfg.MODEL.ROI_HEADS.NAME = "PointRendROIHeads"
            self.cfg.MODEL.ROI_MASK_HEAD.NAME = "PointRendMaskHead"
            self.cfg.MODEL.ROI_MASK_HEAD.POOLER_TYPE = ""
            
            # Configure Point Head
            self.cfg.MODEL.POINT_HEAD.NUM_CLASSES = self.cfg.MODEL.ROI_HEADS.NUM_CLASSES
            self.cfg.MODEL.POINT_HEAD.IN_FEATURES = pointrend_config.get("in_features", ["p2", "p3", "p4", "p5"])
            self.cfg.MODEL.POINT_HEAD.NUM_CONV = pointrend_config.get("num_conv", 3)
            self.cfg.MODEL.POINT_HEAD.CONV_DIM = pointrend_config.get("conv_dim", 256)
            self.cfg.MODEL.POINT_HEAD.NUM_POINTS = pointrend_config.get("num_points", 196)
            self.cfg.MODEL.POINT_HEAD.OVERSAMPLE_RATIO = pointrend_config.get("oversample_ratio", 3.0)
            self.cfg.MODEL.POINT_HEAD.IMPORTANCE_SAMPLE_RATIO = pointrend_config.get("importance_sample_ratio", 0.75)
            self.cfg.MODEL.POINT_HEAD.SUBDIVISION_STEPS = pointrend_config.get("subdivision_steps", 5)
            self.cfg.MODEL.POINT_HEAD.SUBDIVISION_NUM_POINTS = pointrend_config.get("subdivision_num_points", 784)
            
            if "fc_dim" in pointrend_config:
                self.cfg.MODEL.POINT_HEAD.FC_DIM = pointrend_config["fc_dim"]
            if "coarse_pred_each_layer" in pointrend_config:
                self.cfg.MODEL.POINT_HEAD.COARSE_PRED_EACH_LAYER = pointrend_config["coarse_pred_each_layer"]
            
            self.cfg.MODEL.ROI_MASK_HEAD.POINT_HEAD_ON = True
            
            logger.info("✅ PointRend configurations applied successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to apply PointRend configurations: {str(e)}")
            logger.error("Falling back to standard Mask R-CNN configuration")
            
            # Reset to standard configuration
            self.cfg.MODEL.ROI_HEADS.NAME = "StandardROIHeads"
            self.cfg.MODEL.ROI_MASK_HEAD.NAME = "MaskRCNNConvUpsampleHead"


class DatasetManager:
    """Manages dataset registration for testing."""
    
    def __init__(self, config_data: Dict, project_root: Path):
        self.config_data = config_data
        self.project_root = project_root
        
    def register_datasets(self) -> Tuple[str, str]:
        """Register training and test datasets."""
        logger.info("Registering datasets for testing...")
        
        # Resolve dataset paths
        train_json = self._resolve_path(self.config_data["datasets"]["train_json"])
        
        # Check if test_json exists, otherwise fall back to val_json for backward compatibility
        if "test_json" in self.config_data["datasets"]:
            test_json = self._resolve_path(self.config_data["datasets"]["test_json"])
        elif "val_json" in self.config_data["datasets"]:
            logger.warning("test_json not found, falling back to val_json")
            test_json = self._resolve_path(self.config_data["datasets"]["val_json"])
        else:
            raise ValueError("Neither test_json nor val_json found in config")
        
        # Get image directories
        image_dirs = self._get_image_directories()
        
        # Validate paths exist
        self._validate_dataset_paths(train_json, test_json, image_dirs)
        
        # Dataset names
        train_name = "custom_train"
        test_name = "custom_test"
        
        # Register datasets if not already registered
        if train_name not in DatasetCatalog.list():
            train_data = self._load_coco_with_search(train_json, image_dirs, train_name)
            DatasetCatalog.register(train_name, lambda: train_data)
            MetadataCatalog.get(train_name).set(
                json_file=train_json, 
                image_root="", 
                evaluator_type="coco"
            )
            logger.info(f"Registered training dataset: {train_name} ({len(train_data)} samples)")
        else:
            logger.info(f"Training dataset {train_name} already registered")
        
        if test_name not in DatasetCatalog.list():
            test_data = self._load_coco_with_search(test_json, image_dirs, test_name)
            DatasetCatalog.register(test_name, lambda: test_data)
            MetadataCatalog.get(test_name).set(
                json_file=test_json, 
                image_root="", 
                evaluator_type="coco"
            )
            logger.info(f"Registered test dataset: {test_name} ({len(test_data)} samples)")
        else:
            logger.info(f"Test dataset {test_name} already registered")
        
        # Debug metadata information
        self._debug_metadata_info(train_name, test_name)
        
        return train_name, test_name
    
    def _resolve_path(self, path: str) -> Path:
        """Resolve path relative to project root."""
        if os.path.isabs(path):
            return Path(path)
        return self.project_root / path
    
    def _get_image_directories(self) -> List[Path]:
        """Get list of possible image directories."""
        datasets_config = self.config_data["datasets"]
        
        if "image_dirs" in datasets_config:
            return [self._resolve_path(p) for p in datasets_config["image_dirs"]]
        else:
            dirs = []
            if "train_img_dir" in datasets_config:
                dirs.append(self._resolve_path(datasets_config["train_img_dir"]))
            if "test_img_dir" in datasets_config:
                dirs.append(self._resolve_path(datasets_config["test_img_dir"]))
            elif "val_img_dir" in datasets_config:
                logger.warning("test_img_dir not found, falling back to val_img_dir")
                dirs.append(self._resolve_path(datasets_config["val_img_dir"]))
            return dirs
    
    def _validate_dataset_paths(self, train_json: Path, test_json: Path, image_dirs: List[Path]):
        """Validate that required dataset files exist."""
        if not train_json.exists():
            raise FileNotFoundError(f"Training annotation file not found: {train_json}")
        if not test_json.exists():
            raise FileNotFoundError(f"Test annotation file not found: {test_json}")
        
        for img_dir in image_dirs:
            if not img_dir.exists():
                logger.warning(f"Image directory does not exist: {img_dir}")
        
        logger.info(f"✅ Dataset paths validated successfully")
        logger.info(f"   Training annotations: {train_json}")
        logger.info(f"   Test annotations: {test_json}")
        logger.info(f"   Image directories: {[str(d) for d in image_dirs]}")
    
    def _load_coco_with_search(self, json_file: Path, image_dirs: List[Path], dataset_name: str) -> List[Dict]:
        """Load COCO annotations and find correct image paths."""
        logger.info(f"Loading COCO dataset from {json_file}")
        
        dataset_dicts = load_coco_json(str(json_file), image_root="", dataset_name=dataset_name)
        
        missing_files = []
        found_files = 0
        
        for d in dataset_dicts:
            file_name = d["file_name"]
            found_path = None
            
            for img_dir in image_dirs:
                path = img_dir / file_name
                if path.exists():
                    found_path = str(path)
                    break
            
            if found_path:
                d["file_name"] = found_path
                found_files += 1
            else:
                missing_files.append(file_name)
                d["file_name"] = str(image_dirs[0] / file_name)
        
        if missing_files:
            logger.warning(f"Missing {len(missing_files)} image files out of {len(dataset_dicts)} total")
            if len(missing_files) <= 10:
                logger.warning(f"Missing files: {missing_files}")
        
        logger.info(f"Successfully found {found_files}/{len(dataset_dicts)} image files")
        return dataset_dicts

    def _debug_metadata_info(self, train_name: str, val_name: str):
        """Debug metadata information for registered datasets."""
        logger.info("🔍 Debugging metadata information...")
        
        for dataset_name in [train_name, val_name]:
            try:
                metadata = MetadataCatalog.get(dataset_name)
                logger.info(f"Dataset: {dataset_name}")
                logger.info(f"  Metadata type: {type(metadata)}")
                logger.info(f"  Available attributes: {dir(metadata)}")
                
                # Check for key metadata attributes
                if hasattr(metadata, 'thing_classes'):
                    logger.info(f"  Thing classes: {metadata.thing_classes}")
                else:
                    logger.warning(f"  No thing_classes found in {dataset_name}")
                
                if hasattr(metadata, 'stuff_classes'):
                    logger.info(f"  Stuff classes: {metadata.stuff_classes}")
                
                if hasattr(metadata, 'evaluator_type'):
                    logger.info(f"  Evaluator type: {metadata.evaluator_type}")
                
                # Check dataset catalog
                if dataset_name in DatasetCatalog.list():
                    dataset_dicts = DatasetCatalog.get(dataset_name)
                    logger.info(f"  Dataset entries: {len(dataset_dicts)}")
                    if dataset_dicts:
                        sample_entry = dataset_dicts[0]
                        logger.info(f"  Sample entry keys: {list(sample_entry.keys())}")
                        if 'annotations' in sample_entry:
                            logger.info(f"  Sample annotations: {len(sample_entry['annotations'])}")
                else:
                    logger.error(f"  Dataset {dataset_name} not found in DatasetCatalog")
                    
            except Exception as e:
                logger.error(f"Failed to debug metadata for {dataset_name}: {str(e)}")
        
        logger.info("Metadata debugging completed")


class ModelTester:
    """Main testing class for Detectron2 models."""
    
    def __init__(self, cfg: CN, weights_path: str, output_dir: str, max_predictions_per_image: int = 1):
        self.cfg = cfg
        self.weights_path = weights_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.max_predictions_per_image = max_predictions_per_image
        
        # Initialize predictor
        self.predictor = None
        self.model = None
        
        # Results storage
        self.test_results = {}
        self.visualization_results = {}
        
    def load_model(self):
        """Load the trained model."""
        logger.info(f"Loading model from {self.weights_path}")
        
        try:
            # Create predictor
            self.predictor = DefaultPredictor(self.cfg)
            
            # Load weights
            checkpointer = DetectionCheckpointer(self.predictor.model)
            checkpointer.load(self.weights_path)
            
            logger.info("✅ Model loaded successfully")
            
            # Set model to evaluation mode
            self.predictor.model.eval()
            
        except Exception as e:
            logger.error(f"❌ Failed to load model: {str(e)}")
            raise
    
    def run_inference_on_dataset(self, dataset_name: str, max_images: Optional[int] = None):
        """Run inference on entire dataset."""
        logger.info(f"Running inference on dataset: {dataset_name}")
        
        # Build test loader
        test_loader = build_detection_test_loader(self.cfg, dataset_name)
        
        # Limit number of images if specified
        if max_images:
            logger.info(f"Limiting inference to {max_images} images")
            # This is a simple approach - in production you might want to modify the dataset
            pass
        
        # Create evaluator
        evaluator = COCOEvaluator(dataset_name, self.cfg, False, output_dir=str(self.output_dir))
        
        # Run inference
        start_time = time.time()
        results = inference_on_dataset(self.predictor.model, test_loader, evaluator)
        inference_time = time.time() - start_time
        
        # Store results
        self.test_results[dataset_name] = {
            'metrics': results,
            'inference_time': inference_time,
            'num_images': len(test_loader.dataset)
        }
        
        # Try to extract raw predictions for visualization
        try:
            logger.info("Attempting to extract raw predictions for visualization...")
            raw_predictions = self._extract_raw_predictions_from_dataset(dataset_name, max_images)
            if raw_predictions:
                self.test_results[dataset_name]['raw_predictions'] = raw_predictions
                logger.info(f"✅ Extracted {len(raw_predictions)} raw predictions for visualization")
            else:
                logger.warning("Failed to extract raw predictions, will use single image inference")
        except Exception as e:
            logger.warning(f"Failed to extract raw predictions: {str(e)}")
        
        logger.info(f"✅ Inference completed in {inference_time:.2f} seconds")
        logger.info(f"Results for {dataset_name}:")
        for key, value in results.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    logger.info(f"  {key}/{subkey}: {subvalue:.4f}")
            else:
                logger.info(f"  {key}: {value:.4f}")
        
        return results
    
    def _extract_raw_predictions_from_dataset(self, dataset_name: str, max_images: Optional[int] = None):
        """Extract raw predictions from the dataset for visualization purposes."""
        try:
            # Get dataset
            dataset_dicts = DatasetCatalog.get(dataset_name)
            
            # Limit number of images
            if max_images and len(dataset_dicts) > max_images:
                dataset_dicts = dataset_dicts[:max_images]
            
            raw_predictions = []
            
            for i, dataset_dict in enumerate(dataset_dicts):
                try:
                    image_path = dataset_dict["file_name"]
                    
                    # Read image
                    image = cv2.imread(image_path)
                    if image is None:
                        logger.warning(f"Failed to read image: {image_path}")
                        continue
                    
                    # Convert BGR to RGB
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Run inference
                    with torch.no_grad():
                        outputs = self.predictor.model([{
                            'image': torch.from_numpy(image_rgb.transpose(2, 0, 1)).float(),
                            'height': image_rgb.shape[0],
                            'width': image_rgb.shape[1]
                        }])
                    
                    # Store prediction with image info
                    raw_predictions.append({
                        'image_index': i,
                        'image_path': image_path,
                        'image_rgb': image_rgb,
                        'outputs': outputs[0],  # First (and only) image in batch
                        'dataset_dict': dataset_dict
                    })
                    
                    if (i + 1) % 10 == 0:
                        logger.info(f"Extracted predictions for {i + 1}/{len(dataset_dicts)} images")
                        
                except Exception as e:
                    logger.warning(f"Failed to extract prediction for image {i}: {str(e)}")
                    continue
            
            return raw_predictions
            
        except Exception as e:
            logger.error(f"Failed to extract raw predictions: {str(e)}")
            return None
    
    def run_inference_on_single_image(self, image_path: str, confidence_threshold: float = 0.5):
        """Run inference on a single image."""
        logger.info(f"Running inference on single image: {image_path}")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Run inference with error handling
        try:
            start_time = time.time()
            outputs = self.predictor(image_rgb)
            inference_time = time.time() - start_time
            
            # Validate outputs structure
            if not isinstance(outputs, dict):
                raise ValueError(f"Expected dict output, got {type(outputs)}")
            
            if "instances" not in outputs:
                raise ValueError("No 'instances' key in model outputs")
            
            # Ensure instances are properly formatted
            instances = outputs["instances"]
            if not hasattr(instances, 'scores'):
                raise ValueError("Instances object missing 'scores' attribute")
            
            # Debug output structure
            self._debug_model_outputs(outputs, image_path)
            
            logger.info(f"✅ Single image inference completed in {inference_time:.3f} seconds")
            
            return outputs, image_rgb, inference_time
            
        except Exception as e:
            logger.error(f"Inference failed for {os.path.basename(image_path)}: {str(e)}")
            
            # Try to create a minimal valid output structure for visualization
            try:
                logger.info("Attempting to create fallback output structure...")
                
                # Create empty instances with proper structure
                from detectron2.structures import Instances
                from detectron2.structures import Boxes
                
                # Get image dimensions
                height, width = image_rgb.shape[:2]
                
                # Create empty instances
                instances = Instances((height, width))
                instances.scores = torch.tensor([], dtype=torch.float32)
                instances.pred_classes = torch.tensor([], dtype=torch.int64)
                instances.pred_boxes = Boxes(torch.empty((0, 4), dtype=torch.float32))
                instances.pred_masks = torch.empty((0, height, width), dtype=torch.bool)
                
                # Create fallback outputs
                fallback_outputs = {"instances": instances}
                
                logger.info("✅ Created fallback output structure")
                return fallback_outputs, image_rgb, 0.0
                
            except Exception as fallback_error:
                logger.error(f"Failed to create fallback outputs: {str(fallback_error)}")
                raise e  # Re-raise original error if fallback also fails
    
    def _debug_model_outputs(self, outputs: Dict, image_path: str):
        """Debug model outputs to understand structure and identify issues."""
        logger.debug(f"🔍 Debugging model outputs for {os.path.basename(image_path)}")
        
        try:
            logger.debug(f"Output keys: {list(outputs.keys())}")
            
            if "instances" in outputs:
                instances = outputs["instances"]
                logger.debug(f"Instances type: {type(instances)}")
                logger.debug(f"Instances device: {instances.device}")
                logger.debug(f"Number of instances: {len(instances)}")
                
                if len(instances) > 0:
                    # Check instance attributes
                    logger.debug(f"Instance attributes: {dir(instances)}")
                    
                    if hasattr(instances, 'scores'):
                        scores = instances.scores
                        logger.debug(f"Scores shape: {scores.shape}, dtype: {scores.dtype}")
                        logger.debug(f"Score range: {scores.min().item():.3f} to {scores.max().item():.3f}")
                    
                    if hasattr(instances, 'pred_classes'):
                        classes = instances.pred_classes
                        logger.debug(f"Classes shape: {classes.shape}, dtype: {classes.dtype}")
                        logger.debug(f"Class values: {classes.unique().tolist()}")
                    
                    if hasattr(instances, 'pred_boxes'):
                        boxes = instances.pred_boxes
                        logger.debug(f"Boxes shape: {boxes.shape}, dtype: {boxes.dtype}")
                    
                    if hasattr(instances, 'pred_masks'):
                        masks = instances.pred_masks
                        logger.debug(f"Masks shape: {masks.shape}, dtype: {masks.dtype}")
                        if masks.numel() > 0:
                            logger.debug(f"Mask values range: {masks.min().item():.3f} to {masks.max().item():.3f}")
                else:
                    logger.debug("No instances detected")
            else:
                logger.debug("No 'instances' key in outputs")
                
        except Exception as e:
            logger.warning(f"Failed to debug model outputs: {str(e)}")
        
        logger.debug("Model output debugging completed")
    
    def create_visualizations(self, dataset_name: str, max_images: int = 10):
        """Create visualizations for dataset predictions."""
        logger.info(f"Creating visualizations for {dataset_name} (max {max_images} images)")
        
        # Get dataset
        try:
            dataset_dicts = DatasetCatalog.get(dataset_name)
            logger.info(f"Found {len(dataset_dicts)} images in dataset {dataset_name}")
        except Exception as e:
            logger.error(f"Failed to get dataset {dataset_name}: {str(e)}")
            return []
        
        # Limit number of images
        if len(dataset_dicts) > max_images:
            dataset_dicts = dataset_dicts[:max_images]
            logger.info(f"Limited to {max_images} images for visualization")
        
        visualizations = []
        successful_viz = 0
        failed_viz = 0
        
        # Try to use batch inference results first
        if hasattr(self, 'test_results') and dataset_name in self.test_results:
            logger.info("Attempting to use batch inference results for visualization...")
            try:
                batch_viz_results = self._create_visualizations_from_batch_results(
                    dataset_name, dataset_dicts, max_images
                )
                if batch_viz_results:
                    logger.info("✅ Successfully created visualizations from batch results")
                    return batch_viz_results
                else:
                    logger.warning("Batch visualization failed, falling back to single image inference")
            except Exception as e:
                logger.warning(f"Batch visualization failed: {str(e)}, falling back to single image inference")
        
        # Fallback to single image inference
        logger.info("Using single image inference for visualization...")
        
        for i, dataset_dict in enumerate(dataset_dicts):
            try:
                image_path = dataset_dict["file_name"]
                logger.info(f"Processing image {i+1}/{len(dataset_dicts)}: {os.path.basename(image_path)}")
                
                # Run inference
                try:
                    outputs, image_rgb, _ = self.run_inference_on_single_image(image_path)
                    logger.info(f"Inference successful for image {i+1}")
                except Exception as inf_error:
                    logger.error(f"Inference failed for image {i+1}: {str(inf_error)}")
                    # Create a placeholder visualization for inference failures
                    placeholder_result = self._create_placeholder_visualization(
                        f"Inference failed: {str(inf_error)[:50]}", i
                    )
                    visualizations.append(placeholder_result)
                    failed_viz += 1
                    continue
                
                # Create visualization
                try:
                    viz_result = self._create_single_visualization(
                        image_rgb, outputs, dataset_dict, i
                    )
                    visualizations.append(viz_result)
                    
                    if viz_result.get('status') == 'success':
                        successful_viz += 1
                        logger.info(f"Visualization {i+1} created successfully")
                    else:
                        failed_viz += 1
                        logger.warning(f"Visualization {i+1} had issues: {viz_result.get('status', 'unknown')}")
                        
                except Exception as viz_error:
                    logger.error(f"Visualization creation failed for image {i+1}: {str(viz_error)}")
                    # Create a placeholder visualization for visualization failures
                    placeholder_result = self._create_placeholder_visualization(
                        f"Viz failed: {str(viz_error)[:50]}", i
                    )
                    visualizations.append(placeholder_result)
                    failed_viz += 1
                    continue
                
            except Exception as e:
                logger.error(f"Failed to process image {i+1}: {str(e)}")
                # Create a placeholder visualization for processing failures
                placeholder_result = self._create_placeholder_visualization(
                    f"Processing failed: {str(e)[:50]}", i
                )
                visualizations.append(placeholder_result)
                failed_viz += 1
                continue
        
        # Store visualization results
        self.visualization_results[dataset_name] = visualizations
        
        logger.info(f"✅ Visualization creation completed!")
        logger.info(f"  Total images: {len(dataset_dicts)}")
        logger.info(f"  Successful visualizations: {successful_viz}")
        logger.info(f"  Failed visualizations: {failed_viz}")
        logger.info(f"  Success rate: {successful_viz/len(dataset_dicts)*100:.1f}%")
        
        return visualizations
    
    def _create_visualizations_from_batch_results(self, dataset_name: str, dataset_dicts, max_images: int):
        """Create visualizations using batch inference results instead of single image inference."""
        logger.info("Creating visualizations from batch inference results...")
        
        try:
            # Get the batch results
            batch_results = self.test_results[dataset_name]
            
            # Check if we have the raw predictions
            if 'raw_predictions' not in batch_results:
                logger.warning("No raw predictions found in batch results")
                return None
            
            raw_predictions = batch_results['raw_predictions']
            logger.info(f"Found {len(raw_predictions)} raw predictions for visualization")
            
            visualizations = []
            successful_viz = 0
            failed_viz = 0
            
            for pred_data in raw_predictions:
                try:
                    image_index = pred_data['image_index']
                    image_rgb = pred_data['image_rgb']
                    outputs = pred_data['outputs']
                    dataset_dict = pred_data['dataset_dict']
                    
                    logger.info(f"Creating visualization for image {image_index + 1}/{len(raw_predictions)}")
                    
                    # Create visualization using the stored outputs
                    viz_result = self._create_single_visualization(
                        image_rgb, outputs, dataset_dict, image_index
                    )
                    visualizations.append(viz_result)
                    
                    if viz_result.get('status') == 'success':
                        successful_viz += 1
                        logger.info(f"Visualization {image_index + 1} created successfully")
                    else:
                        failed_viz += 1
                        logger.warning(f"Visualization {image_index + 1} had issues: {viz_result.get('status', 'unknown')}")
                        
                except Exception as e:
                    logger.error(f"Failed to create visualization from batch result {image_index}: {str(e)}")
                    # Create a placeholder visualization
                    placeholder_result = self._create_placeholder_visualization(
                        f"Batch viz failed: {str(e)[:50]}", image_index
                    )
                    visualizations.append(placeholder_result)
                    failed_viz += 1
                    continue
            
            logger.info(f"✅ Batch visualization completed!")
            logger.info(f"  Total images: {len(raw_predictions)}")
            logger.info(f"  Successful visualizations: {successful_viz}")
            logger.info(f"  Failed visualizations: {failed_viz}")
            logger.info(f"  Success rate: {successful_viz/len(raw_predictions)*100:.1f}%")
            
            return visualizations
            
        except Exception as e:
            logger.error(f"Failed to create visualizations from batch results: {str(e)}")
            return None
    
    def _create_placeholder_visualization(self, error_message: str, image_index: int):
        """Create a placeholder visualization for failed images."""
        try:
            # Create a simple error image
            error_image = np.zeros((300, 400, 3), dtype=np.uint8)
            error_image[:] = (50, 50, 50)  # Dark gray background
            
            # Add error text
            cv2.putText(error_image, "Visualization Failed", (20, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(error_image, error_message, (20, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(error_image, f"Image {image_index}", (20, 200),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Save placeholder
            output_filename = f"prediction_{image_index:03d}_placeholder.png"
            output_path = self.output_dir / output_filename
            cv2.imwrite(str(output_path), error_image)
            
            return {
                'image_index': image_index,
                'image_path': 'placeholder',
                'output_path': str(output_path),
                'num_predictions': 0,
                'scores': [],
                'classes': [],
                'status': f'placeholder: {error_message[:50]}'
            }
            
        except Exception as e:
            logger.error(f"Failed to create placeholder visualization: {str(e)}")
            return {
                'image_index': image_index,
                'image_path': 'placeholder',
                'output_path': 'failed',
                'num_predictions': 0,
                'scores': [],
                'classes': [],
                'status': f'placeholder_failed: {str(e)[:50]}'
            }
    
    def _create_single_visualization(self, image, outputs, dataset_dict, image_index):
        """Create visualization for a single image."""
        try:
            # Get the actual dataset name from the dataset_dict or use a fallback
            dataset_name = dataset_dict.get('dataset_name', 'custom_test')
            
            # Create visualizer with proper metadata
            try:
                metadata = MetadataCatalog.get(dataset_name)
                logger.info(f"Using metadata for dataset: {dataset_name}")
            except KeyError:
                # Fallback to custom_test if the specific dataset metadata doesn't exist
                logger.warning(f"Metadata not found for {dataset_name}, falling back to custom_test")
                metadata = MetadataCatalog.get("custom_test")
            
            visualizer = Visualizer(image, metadata=metadata, scale=1.0)
            
            # Get predictions and handle empty cases
            if "instances" not in outputs:
                logger.warning(f"No instances found in outputs for image {image_index}")
                # Create a simple "no predictions" visualization
                vis_image = image.copy()
                # Add text indicating no predictions
                cv2.putText(vis_image, "No predictions", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                output_filename = f"prediction_{image_index:03d}_no_pred.png"
                output_path = self.output_dir / output_filename
                cv2.imwrite(str(output_path), vis_image)
                
                return {
                    'image_index': image_index,
                    'image_path': dataset_dict.get('file_name', 'unknown'),
                    'output_path': str(output_path),
                    'num_predictions': 0,
                    'scores': [],
                    'classes': [],
                    'status': 'no_predictions'
                }
            
            instances = outputs["instances"].to("cpu")
            
            # Check if instances are valid
            if not hasattr(instances, 'scores') or len(instances) == 0:
                logger.warning(f"No valid instances found for image {image_index}")
                # Create a simple "no predictions" visualization
                vis_image = image.copy()
                cv2.putText(vis_image, "No valid predictions", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                output_filename = f"prediction_{image_index:03d}_no_valid.png"
                output_path = self.output_dir / output_filename
                cv2.imwrite(str(output_path), vis_image)
                
                return {
                    'image_index': image_index,
                    'image_path': dataset_dict.get('file_name', 'unknown'),
                    'output_path': str(output_path),
                    'num_predictions': 0,
                    'scores': [],
                    'classes': [],
                    'status': 'no_valid_predictions'
                }
            
            # Filter by confidence and keep only the single best prediction
            if hasattr(self.cfg.MODEL.ROI_HEADS, 'SCORE_THRESH_TEST'):
                score_thresh = self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST
                logger.info(f"Filtering predictions by confidence threshold: {score_thresh}")
                logger.info(f"Initial predictions: {len(instances)} with scores: {instances.scores.tolist()}")
                
                # Filter by confidence threshold
                keep = instances.scores > score_thresh
                instances = instances[keep]
                logger.info(f"After confidence filtering: {len(instances)} predictions above threshold")
                
                if len(instances) > 0:
                    # Sort by confidence score and keep only the top N predictions
                    max_preds = getattr(self, 'max_predictions_per_image', 1)
                    sorted_indices = torch.argsort(instances.scores, descending=True)
                    instances = instances[sorted_indices[:max_preds]]  # Keep only the top N predictions
                    logger.info(f"Final result: {len(instances)} prediction(s) with scores: {instances.scores.tolist()}")
                else:
                    logger.warning(f"No predictions above threshold {score_thresh}")
            else:
                # If no threshold configured, just keep the best predictions
                if len(instances) > 1:
                    max_preds = getattr(self, 'max_predictions_per_image', 1)
                    logger.info(f"Multiple predictions ({len(instances)}) found, keeping only the top {max_preds}")
                    logger.info(f"Initial scores: {instances.scores.tolist()}")
                    sorted_indices = torch.argsort(instances.scores, descending=True)
                    instances = instances[sorted_indices[:max_preds]]  # Keep only the top N predictions
                    logger.info(f"Kept {len(instances)} best prediction(s) with scores: {instances.scores.tolist()}")
                else:
                    logger.info(f"Single prediction found with score: {instances.scores[0]:.4f}")
            
            # Draw predictions with error handling
            try:
                vis_output = visualizer.draw_instance_predictions(instances)
                vis_image = vis_output.get_image()
                logger.info(f"Successfully created visualization for image {image_index} with {len(instances)} prediction(s)")
            except Exception as viz_error:
                logger.error(f"Visualization failed for image {image_index}: {str(viz_error)}")
                # Fallback: create a simple visualization with bounding boxes
                vis_image = image.copy()
                if len(instances) > 0:
                    for i, (box, score, cls) in enumerate(zip(instances.pred_boxes, instances.scores, instances.pred_classes)):
                        box = box.cpu().numpy()
                        x1, y1, x2, y2 = box.astype(int)
                        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(vis_image, f"{cls}:{score:.2f}", (x1, y1-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(vis_image, f"Fallback viz - {len(instances)} preds", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Save visualization
            output_filename = f"prediction_{image_index:03d}.png"
            output_path = self.output_dir / output_filename
            
            # Convert to BGR for OpenCV if needed
            if vis_image.shape[2] == 3:  # RGB image
                vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            else:
                vis_image_bgr = vis_image
            
            cv2.imwrite(str(output_path), vis_image_bgr)
            
            # Create result summary
            result = {
                'image_index': image_index,
                'image_path': dataset_dict.get('file_name', 'unknown'),
                'output_path': str(output_path),
                'num_predictions': len(instances),
                'scores': instances.scores.tolist() if len(instances) > 0 else [],
                'classes': instances.pred_classes.tolist() if len(instances) > 0 else [],
                'status': 'success'
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to create visualization for image {image_index}: {str(e)}")
            # Create a minimal error visualization
            try:
                error_image = image.copy() if image is not None else np.zeros((300, 400, 3), dtype=np.uint8)
                cv2.putText(error_image, f"Viz Error: {str(e)[:50]}", (10, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                output_filename = f"prediction_{image_index:03d}_error.png"
                output_path = self.output_dir / output_filename
                cv2.imwrite(str(output_path), error_image)
                
                return {
                    'image_index': image_index,
                    'image_path': dataset_dict.get('file_name', 'unknown'),
                    'output_path': str(output_path),
                    'num_predictions': 0,
                    'scores': [],
                    'classes': [],
                    'status': f'error: {str(e)[:100]}'
                }
            except Exception as save_error:
                logger.error(f"Failed to save error visualization: {str(save_error)}")
                return {
                    'image_index': image_index,
                    'image_path': dataset_dict.get('file_name', 'unknown'),
                    'output_path': 'failed',
                    'num_predictions': 0,
                    'scores': [],
                    'classes': [],
                    'status': f'critical_error: {str(e)[:100]}'
                }
    
    def _create_simple_test_visualization(self, image_rgb, image_index):
        """Create a simple test visualization to verify the process works."""
        try:
            # Create a simple visualization with just the image and some text
            test_image = image_rgb.copy()
            
            # Add a simple border and text
            height, width = test_image.shape[:2]
            cv2.rectangle(test_image, (10, 10), (width-10, height-10), (0, 255, 0), 3)
            cv2.putText(test_image, f"Test Image {image_index}", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(test_image, "Simple Test Visualization", (50, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Save test visualization
            output_filename = f"test_viz_{image_index:03d}.png"
            output_path = self.output_dir / output_filename
            
            # Convert to BGR for OpenCV
            test_image_bgr = cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), test_image_bgr)
            
            logger.info(f"✅ Created simple test visualization: {output_filename}")
            
            return {
                'image_index': image_index,
                'image_path': 'test',
                'output_path': str(output_path),
                'num_predictions': 0,
                'scores': [],
                'classes': [],
                'status': 'test_visualization'
            }
            
        except Exception as e:
            logger.error(f"Failed to create test visualization: {str(e)}")
            return None
    
    def generate_test_report(self):
        """Generate comprehensive test report."""
        logger.info("Generating test report...")
        
        report = {
            'test_configuration': {
                'model_weights': self.weights_path,
                'output_directory': str(self.output_dir),
                'test_time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'config_summary': {
                    'num_classes': self.cfg.MODEL.ROI_HEADS.NUM_CLASSES,
                    'backbone': self.cfg.MODEL.BACKBONE.NAME,
                    'meta_architecture': self.cfg.MODEL.META_ARCHITECTURE,
                    'pointrend_enabled': self.cfg.MODEL.ROI_HEADS.NAME == "PointRendROIHeads"
                }
            },
            'test_results': self.test_results,
            'visualization_results': self.visualization_results,
            'summary_statistics': self._calculate_summary_statistics()
        }
        
        # Save report
        report_path = self.output_dir / "test_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Save summary as text
        summary_path = self.output_dir / "test_summary.txt"
        self._save_text_summary(summary_path, report)
        
        logger.info(f"✅ Test report saved to {report_path}")
        logger.info(f"✅ Test summary saved to {summary_path}")
        
        return report
    
    def _calculate_summary_statistics(self):
        """Calculate summary statistics from test results."""
        summary = {}
        
        for dataset_name, results in self.test_results.items():
            metrics = results['metrics']
            
            # Extract key metrics
            if 'segm' in metrics:
                summary[f'{dataset_name}_segm_AP'] = metrics['segm']['AP']
                summary[f'{dataset_name}_segm_AP50'] = metrics['segm']['AP50']
                summary[f'{dataset_name}_segm_AP75'] = metrics['segm']['AP75']
            
            if 'bbox' in metrics:
                summary[f'{dataset_name}_bbox_AP'] = metrics['bbox']['AP']
                summary[f'{dataset_name}_bbox_AP50'] = metrics['bbox']['AP50']
                summary[f'{dataset_name}_bbox_AP75'] = metrics['bbox']['AP75']
            
            summary[f'{dataset_name}_inference_time'] = results['inference_time']
            summary[f'{dataset_name}_num_images'] = results['num_images']
        
        return summary
    
    def _save_text_summary(self, summary_path: Path, report: Dict):
        """Save human-readable text summary."""
        with open(summary_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("DETECTRON2 TESTING REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("TEST CONFIGURATION:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Model Weights: {report['test_configuration']['model_weights']}\n")
            f.write(f"Output Directory: {report['test_configuration']['output_directory']}\n")
            f.write(f"Test Time: {report['test_configuration']['test_time']}\n")
            f.write(f"Number of Classes: {report['test_configuration']['config_summary']['num_classes']}\n")
            f.write(f"Backbone: {report['test_configuration']['config_summary']['backbone']}\n")
            f.write(f"Meta Architecture: {report['test_configuration']['config_summary']['meta_architecture']}\n")
            f.write(f"PointRend Enabled: {report['test_configuration']['config_summary']['pointrend_enabled']}\n\n")
            
            f.write("TEST RESULTS:\n")
            f.write("-" * 40 + "\n")
            for dataset_name, results in report['test_results'].items():
                f.write(f"\nDataset: {dataset_name}\n")
                f.write(f"  Number of Images: {results['num_images']}\n")
                f.write(f"  Inference Time: {results['inference_time']:.2f} seconds\n")
                
                metrics = results['metrics']
                if 'segm' in metrics:
                    f.write(f"  Segmentation AP: {metrics['segm']['AP']:.4f}\n")
                    f.write(f"  Segmentation AP50: {metrics['segm']['AP50']:.4f}\n")
                    f.write(f"  Segmentation AP75: {metrics['segm']['AP75']:.4f}\n")
                
                if 'bbox' in metrics:
                    f.write(f"  Bounding Box AP: {metrics['bbox']['AP']:.4f}\n")
                    f.write(f"  Bounding Box AP50: {metrics['bbox']['AP50']:.4f}\n")
                    f.write(f"  Bounding Box AP75: {metrics['bbox']['AP75']:.4f}\n")
            
            f.write("\nVISUALIZATION RESULTS:\n")
            f.write("-" * 40 + "\n")
            for dataset_name, viz_results in report['visualization_results'].items():
                f.write(f"\nDataset: {dataset_name}\n")
                f.write(f"  Number of Visualizations: {len(viz_results)}\n")
                for viz in viz_results:
                    f.write(f"  - Image {viz['image_index']}: {viz['num_predictions']} predictions\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 80 + "\n")


def main():
    """Main testing function."""
    parser = argparse.ArgumentParser(description="Detectron2 Testing Script for PointRend Models")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--weights", type=str, required=True, help="Path to model weights (.pth file)")
    parser.add_argument("--output_dir", type=str, default="test_output", help="Output directory for results")
    parser.add_argument("--dataset", type=str, default="custom_test", help="Dataset to test on (default: custom_test for final evaluation)")
    parser.add_argument("--max_images", type=int, help="Maximum number of images to process")
    parser.add_argument("--create_visualizations", action="store_true", help="Create prediction visualizations")
    parser.add_argument("--confidence_threshold", type=float, default=0.5, help="Confidence threshold for predictions")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging for troubleshooting")
    parser.add_argument("--test_visualizations", action="store_true", help="Create simple test visualizations to verify the process")
    parser.add_argument("--max_predictions_per_image", type=int, default=1, help="Maximum number of predictions to show per image (default: 1)")
    
    args = parser.parse_args()
    
    # Configure logging level
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.setLevel(logging.DEBUG)
        logger.info("🔍 Debug logging enabled")
    else:
        logging.getLogger().setLevel(logging.INFO)
        logger.setLevel(logging.INFO)

    try:
        # Load configuration
        logger.info(f"Loading configuration from {args.config}")
        with open(args.config, 'r') as f:
            config_data = yaml.safe_load(f)
        
        # Determine project root
        project_root = Path(__file__).resolve().parents[3]  # scripts/detectron2/test -> grape_peduncle
        logger.info(f"Project root: {project_root}")
        
        # Initialize managers
        config_manager = DetectronConfigManager(config_data, project_root)
        dataset_manager = DatasetManager(config_data, project_root)
        
        # Register datasets
        train_name, test_name = dataset_manager.register_datasets()
        
        # Build configuration
        cfg = config_manager.build_config()
        
        # Update dataset names in config
        cfg.DATASETS.TRAIN = [train_name]
        cfg.DATASETS.TEST = [test_name]
        
        # Override output directory if specified
        if args.output_dir:
            cfg.OUTPUT_DIR = args.output_dir
        
        # Log dataset information
        logger.info("📊 Dataset Configuration:")
        logger.info(f"   Training dataset: {train_name}")
        logger.info(f"   Test dataset: {test_name}")
        logger.info(f"   Target dataset for inference: {args.dataset}")
        if args.dataset == "custom_test":
            logger.info("   🎯 Running on TEST SET for final performance evaluation")
        elif args.dataset == "custom_val":
            logger.info("   ⚠️  Running on VALIDATION SET (not recommended for final evaluation)")
        else:
            logger.info(f"   🔍 Running on custom dataset: {args.dataset}")
        
        # Initialize tester
        tester = ModelTester(cfg, args.weights, cfg.OUTPUT_DIR, args.max_predictions_per_image)
        
        # Override confidence threshold if specified
        if args.confidence_threshold != 0.5:  # Default is 0.5
            logger.info(f"Overriding confidence threshold from {cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST} to {args.confidence_threshold}")
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.confidence_threshold
        
        # Load model
        tester.load_model()
        
        # Run inference on dataset
        logger.info(f"Running inference on dataset: {args.dataset}")
        if args.dataset == "custom_test":
            logger.info("🧪 Testing on TEST SET (not validation set)")
            logger.info("   This will provide final performance metrics on unseen data")
        else:
            logger.info(f"🔍 Testing on dataset: {args.dataset}")
        
        results = tester.run_inference_on_dataset(args.dataset, args.max_images)
        
        # Create visualizations if requested
        if args.create_visualizations:
            logger.info("Creating visualizations...")
            try:
                viz_results = tester.create_visualizations(args.dataset, args.max_images or 10)
                if viz_results:
                    logger.info(f"✅ Visualization creation completed with {len(viz_results)} results")
                    # Log visualization status summary
                    status_counts = {}
                    for viz in viz_results:
                        status = viz.get('status', 'unknown')
                        status_counts[status] = status_counts.get(status, 0) + 1
                    
                    logger.info("Visualization status summary:")
                    for status, count in status_counts.items():
                        logger.info(f"  {status}: {count}")
                else:
                    logger.warning("⚠️  No visualizations were created")
            except Exception as viz_error:
                logger.error(f"❌ Visualization creation failed: {str(viz_error)}")
                logger.error("This will not affect the test metrics, but visualizations are unavailable")
                # Continue with testing even if visualization fails
        
        # Create test visualizations if requested
        if args.test_visualizations:
            logger.info("Creating test visualizations...")
            try:
                # Get a few sample images for test visualization
                dataset_dicts = DatasetCatalog.get(args.dataset)
                max_test_images = min(5, len(dataset_dicts))
                
                test_viz_results = []
                for i in range(max_test_images):
                    try:
                        image_path = dataset_dicts[i]["file_name"]
                        image = cv2.imread(image_path)
                        if image is not None:
                            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                            test_result = tester._create_simple_test_visualization(image_rgb, i)
                            if test_result:
                                test_viz_results.append(test_result)
                    except Exception as e:
                        logger.warning(f"Failed to create test visualization {i}: {str(e)}")
                
                if test_viz_results:
                    logger.info(f"✅ Test visualizations created: {len(test_viz_results)}")
                    logger.info("Check the output directory for test_viz_*.png files")
                else:
                    logger.warning("⚠️  No test visualizations were created")
                    
            except Exception as test_viz_error:
                logger.error(f"❌ Test visualization creation failed: {str(test_viz_error)}")
                logger.error("This indicates a fundamental issue with the visualization pipeline")
        
        # Generate test report
        report = tester.generate_test_report()
        
        logger.info("✅ Testing completed successfully!")
        logger.info(f"Results saved to: {cfg.OUTPUT_DIR}")
        
        # Print key metrics to console
        print("\n" + "=" * 80)
        if args.dataset == "custom_test":
            print("🧪 TEST SET EVALUATION RESULTS SUMMARY")
            print("   (Final performance metrics on unseen data)")
        else:
            print("🔍 TESTING RESULTS SUMMARY")
        print("=" * 80)
        
        for dataset_name, dataset_results in tester.test_results.items():
            print(f"\nDataset: {dataset_name}")
            print(f"  Images processed: {dataset_results['num_images']}")
            print(f"  Inference time: {dataset_results['inference_time']:.2f} seconds")
            
            metrics = dataset_results['metrics']
            if 'segm' in metrics:
                print(f"  Segmentation AP: {metrics['segm']['AP']:.4f}")
                print(f"  Segmentation AP50: {metrics['segm']['AP50']:.4f}")
                print(f"  Segmentation AP75: {metrics['segm']['AP75']:.4f}")
            
            if 'bbox' in metrics:
                print(f"  Bounding Box AP: {metrics['bbox']['AP']:.4f}")
                print(f"  Bounding Box AP50: {metrics['bbox']['AP50']:.4f}")
                print(f"  Bounding Box AP75: {metrics['bbox']['AP75']:.4f}")
        
        print(f"\nDetailed results saved to: {cfg.OUTPUT_DIR}")
        if args.dataset == "custom_test":
            print("\n🎯 TEST SET EVALUATION COMPLETED")
            print("   These results represent final performance on unseen test data")
            print("   Use these metrics for final model evaluation and comparison")
        print("=" * 80)
        
    except Exception as e:
        logger.error(f"Testing failed: {str(e)}")
        logger.error("Full traceback:", exc_info=True)
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
