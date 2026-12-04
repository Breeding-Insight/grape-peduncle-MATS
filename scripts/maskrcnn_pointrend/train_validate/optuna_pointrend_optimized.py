import copy
import os
import json
import subprocess
import optuna
import logging
from datetime import datetime
from pathlib import Path
import yaml
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PeduncleOptimizer:
    """
    Bayesian optimization for peduncle detection with PointRend (B200, 192 GB HBM3e).

    Resolution fixed at T3 (full native) following smoke test confirming all tiers
    fit on B200 with no OOM.  Architecture choices fixed from RTX6000 prior run.

    Fixed:
        resolution            = T3 native  MIN=[2200,2480]  MAX=2823
        anchor_strategy       = peduncle_optimized (rescaled for MAX=2823)
                                anchors: [204, 341, 455, 626, 931]
        fpn_fuse_type         = avg
        fpn_norm              = GN
        resnet_deform         = original
        pointrend_coarse_pred = False
        rotation_enabled      = False
        optimizer             = AdamW
        lr_scheduler          = PolynomialLR

    Active search (11 parameters):
        base_lr, batch_size (2-8; tightened for full-native image size)
        roi_batch_size (re-centred for B200 scale)
        pointrend_subdivision_points, pointrend_importance_sample_ratio (narrowed)
        horizontal_flip_prob, vertical_flip_prob (narrowed)
        roi_positive_ratio, roi_negative_ratio (narrowed)
        rpn_positive_threshold, rpn_negative_threshold

    PREDICTION STRATEGY: DETECTIONS_PER_IMAGE=1 (best prediction per image).
    Very low confidence thresholds during training to maximise learning signal.
    """

    def __init__(self,
                 base_config_path="scripts/detectron2/train_validate/config_detectron2.yaml",
                 training_script="scripts/detectron2/train_validate/train_detectron2.py",
                 base_output_dir="optuna_pointrend_b200_t3",
                 study_name="pointrend_b200_t3",
                 n_trials=60):

        self.base_config_path = Path(base_config_path)
        self.training_script = Path(training_script)
        self.base_output_dir = Path(base_output_dir)
        self.study_name = study_name
        self.n_trials = n_trials

        # Native dataset characteristics (smoke test confirmed: avg 2480x2210)
        self.avg_image_size = (2480, 2210)  # Native resolution
        self.avg_peduncle_size = (294, 287)  # Width × Height from analysis
        self.peduncle_aspect_ratio = 1.57     # Average aspect ratio from analysis
        
        # Ensure output directory exists
        self.base_output_dir.mkdir(exist_ok=True)

        # Derive project root from this file's location so subprocess cwd is portable
        self.project_root = Path(__file__).resolve().parents[3]

        # Load base config
        with open(self.base_config_path, 'r') as f:
            self.base_config = yaml.safe_load(f)
    
    def suggest_hyperparameters(self, trial):
        """
        Active search over 11 parameters; resolution and architecture fixed at T3.

        LR scaling note: RTX6000 best was lr=2.98e-4 at batch=6.
        At T3 native resolution (2480x2210) images are ~3x larger than [1024,1800],
        so batch headroom shrinks. Warm-start at batch=4, lr=2.0e-4.
        Search window [5e-5, 1e-3] re-centred for smaller effective batch.
        """

        # --- Fixed (architecture + resolution locked at T3) ---
        resolution_strategy    = 'native_t3'
        anchor_strategy        = 'peduncle_optimized'
        fpn_fuse_type          = 'avg'
        fpn_norm               = 'GN'
        resnet_deform_strategy = 'original'
        pointrend_coarse_pred  = False
        rotation_enabled       = False
        optimizer              = 'AdamW'
        lr_scheduler           = 'PolynomialLR'

        # --- Active search ---
        # Batch: full-native images are ~3x larger than [1024,1800]; search 2-8
        batch_size = trial.suggest_int('batch_size', 2, 8)

        # LR: re-centred for smaller batch at T3 (warm-start 2.0e-4 at batch=4)
        base_lr = trial.suggest_float('base_lr', 5e-5, 1e-3, log=True)

        # PointRend: narrowed around RTX6000 best (349, 0.476)
        pointrend_subdivision_points       = trial.suggest_int('pointrend_subdivision_points', 250, 500)
        pointrend_importance_sample_ratio  = trial.suggest_float('pointrend_importance_sample_ratio', 0.3, 0.65)

        # ROI batch: RTX6000 was constrained at 39; B200 range starts higher
        roi_batch_size = trial.suggest_int('roi_batch_size', 64, 256)

        # Augmentation: narrowed around RTX6000 best (0.372, 0.092)
        horizontal_flip_prob = trial.suggest_float('horizontal_flip_prob', 0.2, 0.55)
        vertical_flip_prob   = trial.suggest_float('vertical_flip_prob',   0.0, 0.2)

        # ROI sampling: narrowed around RTX6000 best (0.465, 0.544)
        roi_positive_ratio = trial.suggest_float('roi_positive_ratio', 0.3, 0.6)
        roi_negative_ratio = trial.suggest_float('roi_negative_ratio', 0.4, 0.7)

        # RPN thresholds: narrowed around RTX6000 best (0.220, 0.192)
        rpn_positive_threshold = trial.suggest_float('rpn_positive_threshold', 0.1, 0.3)
        rpn_negative_threshold = trial.suggest_float('rpn_negative_threshold', 0.1, 0.3)

        return {
            'resolution_strategy':              resolution_strategy,
            'anchor_strategy':                  anchor_strategy,
            'optimizer':                        optimizer,
            'base_lr':                          base_lr,
            'lr_scheduler':                     lr_scheduler,
            'fpn_fuse_type':                    fpn_fuse_type,
            'fpn_norm':                         fpn_norm,
            'resnet_deform_strategy':           resnet_deform_strategy,
            'pointrend_coarse_pred':            pointrend_coarse_pred,
            'pointrend_subdivision_points':     pointrend_subdivision_points,
            'pointrend_importance_sample_ratio': pointrend_importance_sample_ratio,
            'batch_size':                       batch_size,
            'roi_batch_size':                   roi_batch_size,
            'horizontal_flip_prob':             horizontal_flip_prob,
            'vertical_flip_prob':               vertical_flip_prob,
            'rotation_enabled':                 rotation_enabled,
            'roi_positive_ratio':               roi_positive_ratio,
            'roi_negative_ratio':               roi_negative_ratio,
            'rpn_positive_threshold':           rpn_positive_threshold,
            'rpn_negative_threshold':           rpn_negative_threshold,
        }
    
    def create_anchor_config(self, trial_params):
        """
        Create anchor configuration based on the selected strategy.
        Fixed mapping: traditional_pointrend -> standard_coco, dataset_optimized -> peduncle_optimized
        
        IMPORTANT: Each FPN level must have exactly one anchor size to avoid FPN errors.
        Detectron2 expects anchor_sizes to be a list of lists, where each inner list contains
        the anchor sizes for that specific FPN level.
        """
        anchor_strategy = trial_params['anchor_strategy']
        
        if anchor_strategy == 'standard_coco':
            # Standard COCO anchors for traditional PointRend - 5 sizes for 5 FPN levels
            # Each FPN level gets exactly one anchor size
            anchor_sizes = [[32], [64], [128], [256], [512]]
            # Standard COCO aspect ratios - each FPN level gets the same ratios
            # Using 5 ratios to match the peduncle-optimized format: [0.5, 1.0, 2.0, 4.0, 8.0]
            anchor_ratios = [
                [0.5, 1.0, 2.0, 4.0, 8.0],  # FPN level 1
                [0.5, 1.0, 2.0, 4.0, 8.0],  # FPN level 2
                [0.5, 1.0, 2.0, 4.0, 8.0],  # FPN level 3
                [0.5, 1.0, 2.0, 4.0, 8.0],  # FPN level 4
                [0.5, 1.0, 2.0, 4.0, 8.0]   # FPN level 5
            ]
            
        elif anchor_strategy == 'peduncle_optimized':
            # Peduncle-optimized anchors SCALED for T3 native resolution (max 2823)
            # Original analysis at full resolution ~2200x2000
            # Scaling factor: 2823/2200 ≈ 1.283
            # Original anchors: [159, 266, 355, 488, 726]
            # SCALED anchors for max 2823: [204, 341, 455, 626, 931]
            anchor_sizes = [[204], [341], [455], [626], [931]]
            # Data-driven aspect ratios from analysis: [0.51, 1.65, 3.25, 5.38, 9.32]
            # Each FPN level gets the same set of aspect ratios
            anchor_ratios = [
                [0.51, 1.65, 3.25, 5.38, 9.32],  # FPN level 1
                [0.51, 1.65, 3.25, 5.38, 9.32],  # FPN level 2
                [0.51, 1.65, 3.25, 5.38, 9.32],  # FPN level 3
                [0.51, 1.65, 3.25, 5.38, 9.32],  # FPN level 4
                [0.51, 1.65, 3.25, 5.38, 9.32]   # FPN level 5
            ]
        
        # Validate anchor configuration - ensure exactly 5 sizes for 5 FPN levels
        if len(anchor_sizes) != 5:
            raise ValueError(f"Anchor configuration must have exactly 5 sizes for 5 FPN levels, got {len(anchor_sizes)}")
        
        # Validate aspect ratios - ensure exactly 5 ratios per FPN level
        for i, ratios in enumerate(anchor_ratios):
            if len(ratios) != 5:
                raise ValueError(f"FPN level {i+1} must have exactly 5 aspect ratios, got {len(ratios)}")
        
        return {
            'sizes': [list(size) for size in anchor_sizes],  # Explicitly ensure each inner list is a list
            'aspect_ratios': [list(ratios) for ratios in anchor_ratios]  # Explicitly ensure each inner list is a list
        }
    
    def create_resolution_config(self, trial_params):
        """
        Resolution fixed at T3 (full native) — smoke test confirmed no OOM on B200.
        """
        return {
            'min_size_train': [2200, 2480],
            'max_size_train': 2823,
        }
    
    def create_config_for_trial(self, trial_params, trial_number):
        """
        Create a complete configuration file for the trial.
        Implements both anchor strategies and full resolution handling.
        """
        
        # Create trial-specific output directory
        trial_dir = self.base_output_dir / f"trial_{trial_number:03d}"
        trial_dir.mkdir(exist_ok=True)
        
        # Get anchor and resolution configurations
        anchor_config = self.create_anchor_config(trial_params)
        resolution_config = self.create_resolution_config(trial_params)
        
        # Start with the base configuration (deepcopy to prevent cross-trial mutation)
        config = copy.deepcopy(self.base_config)
        
        # Ensure datasets section is preserved from base config
        if 'datasets' not in config:
            config['datasets'] = {}
        
        # Log the datasets section to verify it's preserved
        logger.info(f"Base config datasets: {self.base_config.get('datasets', 'NOT FOUND')}")
        logger.info(f"Trial config datasets before update: {config.get('datasets', 'NOT FOUND')}")
        
        # Keys must match what train_detectron2.py reads from config_data:
        #   INPUT        → config_data.get("INPUT", {})       — uppercase
        #   model        → config_data.get("model", {})       — lowercase
        #   solver       → config_data.get("solver", {})      — lowercase
        #   roi_heads    → config_data.get("roi_heads", {})   — lowercase
        #   output_dir   → config_data.get("output_dir", …)   — lowercase
        #   early_stopping → config_data.get("early_stopping", {}) — lowercase
        trial_config = {
            'INPUT': {
                'MIN_SIZE_TRAIN': list(resolution_config['min_size_train']),
                'MAX_SIZE_TRAIN': resolution_config['max_size_train'],
                'MIN_SIZE_TEST': list(resolution_config['min_size_train']),
                'MAX_SIZE_TEST': resolution_config['max_size_train'],
                'HORIZONTAL_FLIP_PROB': float(trial_params['horizontal_flip_prob']),
                'VERTICAL_FLIP_PROB': float(trial_params['vertical_flip_prob']),
                'ROTATION_ENABLED': bool(trial_params['rotation_enabled']),
                'MASK_FORMAT': 'bitmask',
            },

            'model': {
                'anchor_generator': {
                    'sizes': [list(size) for size in anchor_config['sizes']],
                    'aspect_ratios': [list(ratios) for ratios in anchor_config['aspect_ratios']],
                },
                'fpn': {
                    'fuse_type': str(trial_params['fpn_fuse_type']),
                    'norm': str(trial_params['fpn_norm']) if trial_params['fpn_norm'] else '',
                },
                'resnets': {
                    'deform_on_per_stage': [False, False, False, False],
                },
                'pointrend': {
                    'importance_sample_ratio': float(trial_params['pointrend_importance_sample_ratio']),
                    'subdivision_num_points': int(trial_params['pointrend_subdivision_points']),
                    'coarse_pred_each_layer': bool(trial_params['pointrend_coarse_pred']),
                },
            },

            'solver': {
                'optimizer': str(trial_params['optimizer']),
                'base_lr': float(trial_params['base_lr']),
                'max_iter': 12000,
                'checkpoint_period': 750,
                'ims_per_batch': int(trial_params['batch_size']),
                'warmup_iters': 1500,
                'warmup_factor': 0.001,
                'weight_decay': 0.0001,
                'momentum': 0.9,
                'lr_scheduler': str(trial_params['lr_scheduler']),
            },

            'roi_heads': {
                'num_classes': 1,
                'batch_size_per_image': int(trial_params['roi_batch_size']),
                'positive_fraction': float(trial_params['roi_positive_ratio']),
                'SCORE_THRESH_TEST': 0.001,
                'NMS_THRESH_TEST': 0.5,
                'FG_IOU_THRESHOLD': 0.5,
                'BG_IOU_THRESHOLD': 0.5,
                'DETECTIONS_PER_IMAGE': 1,
            },

            'output_dir': str(trial_dir),

            'early_stopping': {
                'enabled': True,
                'metric': 'segm/AP',
                'patience': 6,
                'min_delta': 0.001,
                'eval_period': 750,
                'mode': 'max',
            },
        }
        
        # Deep merge trial config with base config to preserve datasets section
        def deep_merge(base_dict, update_dict):
            """Deep merge update_dict into base_dict, preserving existing keys."""
            for key, value in update_dict.items():
                if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                    # Deep merge for nested dictionaries
                    deep_merge(base_dict[key], value)
                else:
                    # Direct assignment for non-dict values
                    base_dict[key] = value
        
        # Perform deep merge
        deep_merge(config, trial_config)
        
        # Log the datasets section after update to verify it's preserved
        logger.info(f"Trial config datasets after update: {config.get('datasets', 'NOT FOUND')}")
        
        # Final verification that datasets section is preserved
        if 'datasets' not in config or not config['datasets']:
            logger.error("❌ CRITICAL: datasets section is missing or empty after merge!")
            logger.error(f"Base config keys: {list(self.base_config.keys())}")
            logger.error(f"Trial config keys: {list(config.keys())}")
            raise ValueError("datasets section was lost during configuration merge")
        else:
            logger.info(f"✅ datasets section preserved: {list(config['datasets'].keys())}")
        
        # Add lr-scheduler extra params into the lowercase 'solver' section
        if trial_params['lr_scheduler'] == 'StepLR':
            config['solver']['steps'] = [6000, 9000]  # B200: scaled with MAX_ITER 12000
            config['solver']['lr_gamma'] = 0.1
        elif trial_params['lr_scheduler'] == 'CosineAnnealingLR':
            config['solver']['cosine_eta_min'] = 1e-7
        # PolynomialLR: train_detectron2.py maps it to WarmupCosineLR, no extra params needed

        # Final validation of anchor configuration before saving
        anchor_sizes = config['model']['anchor_generator']['sizes']
        anchor_ratios = config['model']['anchor_generator']['aspect_ratios']
        
        if len(anchor_sizes) != 5:
            raise ValueError(f"Final validation failed: Anchor sizes must have exactly 5 FPN levels, got {len(anchor_sizes)}")
        
        # Ensure all data structures are lists (not tuples) for YAML compatibility
        for i in range(len(anchor_sizes)):
            if len(anchor_sizes[i]) != 1:
                raise ValueError(f"FPN level {i+1} must have exactly 1 anchor size, got {len(anchor_sizes[i])}")
            if len(anchor_ratios[i]) != 5:
                raise ValueError(f"FPN level {i+1} must have exactly 5 aspect ratios, got {len(anchor_ratios[i])}")
        
        logger.info(f"✅ Anchor validation passed: {len(anchor_sizes)} FPN levels, each with 1 size and 5 ratios")
        
        # Ensure all data structures are YAML-compatible (convert any tuples to lists)
        def ensure_yaml_compatible(obj):
            if isinstance(obj, tuple):
                return list(obj)
            elif isinstance(obj, dict):
                return {k: ensure_yaml_compatible(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [ensure_yaml_compatible(item) for item in obj]
            else:
                return obj
        
        # Convert any tuples to lists for YAML compatibility
        config = ensure_yaml_compatible(config)
        
        # Debug: Check for any remaining tuples
        def check_for_tuples(obj, path=""):
            if isinstance(obj, tuple):
                logger.warning(f"Found tuple at {path}: {obj}")
                return True
            elif isinstance(obj, dict):
                return any(check_for_tuples(v, f"{path}.{k}") for k, v in obj.items())
            elif isinstance(obj, list):
                return any(check_for_tuples(item, f"{path}[{i}]") for i, item in enumerate(obj))
            return False
        
        if check_for_tuples(config):
            logger.warning("Tuples found in config before YAML dump!")
        
        # Save the configuration
        config_path = trial_dir / 'config.yaml'
        with open(config_path, 'w') as f:
            # Use safe_dump to avoid Python-specific tags
            yaml.safe_dump(config, f, default_flow_style=False, allow_unicode=True)
        
        return config_path, trial_dir
    
    def save_trial_metrics(self, trial_dir, metrics_dict):
        """
        Save comprehensive trial metrics for Optuna analysis.
        """
        metrics_file = trial_dir / "optuna_metrics.json"
        try:
            with open(metrics_file, 'w') as f:
                json.dump(metrics_dict, f, indent=2)
            logger.info(f"📊 Saved comprehensive metrics to {metrics_file}")
        except Exception as e:
            logger.warning(f"Could not save metrics: {e}")

    def objective_with_user_attributes(self, trial):
        """
        Single-objective optimization with additional metrics stored as user attributes.
        This allows Optuna to use all metrics in its analysis while still optimizing for AP.
        """
        # Get trial parameters
        trial_params = self.suggest_hyperparameters(trial)
        
        # Create trial directory with consistent naming
        trial_dir = self.base_output_dir / f"trial_{trial.number:03d}"
        trial_dir.mkdir(exist_ok=True)
        
        # Create trial configuration
        trial_config_path, _ = self.create_config_for_trial(trial_params, trial.number)
        
        # Log trial parameters
        logger.info(f"=== PointRend Trial with User Attributes {trial.number} ===")
        logger.info(f"🎯 STRATEGY: {trial_params['resolution_strategy']} + {trial_params['anchor_strategy']}")
        
        # Save trial parameters
        with open(trial_dir / "trial_params.json", 'w') as f:
            json.dump(trial_params, f, indent=2)
        
        # Build training command
        command = [
            "python", str(self.training_script),
            "--config", str(trial_config_path),
            "--output_dir", str(trial_dir),
        ]
        
        if (trial_dir / "last_checkpoint").exists():
            command.append("--resume")
        
        try:
            logger.info(f"Starting trial with user attributes {trial.number}...")
            
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=3600 * 5,  # 5 hour timeout (B200: higher res + more iters)
                cwd=str(self.project_root)
            )
            
            # Log training output
            with open(trial_dir / "training_log.txt", 'w') as f:
                f.write(f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}")
            
            logger.info(f"✅ Trial {trial.number} training completed successfully")
            
        except subprocess.TimeoutExpired:
            logger.warning(f"Trial {trial.number} timed out")
            import optuna
            raise optuna.TrialPruned("timeout")
        except subprocess.CalledProcessError as e:
            logger.error(f"Trial {trial.number} failed with return code {e.returncode}")

            # Enhanced error logging
            error_log_path = trial_dir / f"trial_{trial.number:03d}_error.log"
            with open(error_log_path, 'w') as f:
                f.write(f"=== TRIAL {trial.number} ERROR ===\n")
                f.write(f"Trial parameters:\n{json.dumps(trial_params, indent=2)}\n\n")
                f.write(f"--- STDOUT ---\n{e.stdout}\n")
                f.write(f"--- STDERR ---\n{e.stderr}\n")

            logger.error(f"Full error log saved to: {error_log_path}")
            import optuna
            # Linux OOM-killer / SIGKILL: process dies before stderr is flushed,
            # so the string-match below would miss it. Treat as TrialPruned so TPE
            # doesn't learn fitness=0 for a region that's a capacity issue.
            if e.returncode in (-9, 137):
                logger.warning(f"Trial {trial.number} OOM-killed (rc={e.returncode}) — pruning")
                raise optuna.TrialPruned(f"oom-killed (rc={e.returncode})")
            if e.stderr and ('out of memory' in e.stderr.lower() or 'cuda out of memory' in e.stderr.lower()):
                raise optuna.TrialPruned("oom")
            return 0.0
        except Exception as e:
            logger.error(f"Trial {trial.number} failed with exception: {e}")
            import optuna
            if 'out of memory' in str(e).lower():
                raise optuna.TrialPruned("oom")
            return 0.0

        # Extract comprehensive metrics
        logger.info(f"🔍 Extracting metrics with user attributes for trial {trial.number}")
        metrics_dict = self.extract_comprehensive_metrics(trial_dir)
        
        if metrics_dict and 'segm_AP' in metrics_dict:
            # Save comprehensive metrics
            self.save_trial_metrics(trial_dir, metrics_dict)
            
            # Store additional metrics as user attributes for Optuna analysis
            trial.set_user_attr("segm_AP50", metrics_dict.get('segm_AP50', 0.0))
            trial.set_user_attr("segm_AP75", metrics_dict.get('segm_AP75', 0.0))
            trial.set_user_attr("bbox_AP", metrics_dict.get('bbox_AP', 0.0))
            trial.set_user_attr("bbox_segm_gap", metrics_dict.get('bbox_AP', 0.0) - metrics_dict.get('segm_AP', 0.0))
            trial.set_user_attr("ap50_ap75_gap", metrics_dict.get('segm_AP50', 0.0) - metrics_dict.get('segm_AP75', 0.0))
            trial.set_user_attr("final_total_loss", metrics_dict.get('final_total_loss', 0.0))
            trial.set_user_attr("convergence_quality", metrics_dict.get('convergence_quality', 'unknown'))
            trial.set_user_attr("training_time_minutes", metrics_dict.get('training_time_minutes', 0.0))
            trial.set_user_attr("max_memory_mb", metrics_dict.get('max_memory_mb', 0))
            trial.set_user_attr("loss_reduction_rate", metrics_dict.get('loss_reduction_rate', 0.0))
            
            # Store individual loss components
            for loss_name in ['loss_cls', 'loss_box_reg', 'loss_mask', 'loss_mask_point', 'loss_rpn_cls', 'loss_rpn_loc']:
                attr_name = f"final_{loss_name}"
                trial.set_user_attr(attr_name, metrics_dict.get(attr_name, 0.0))
            
            primary_metric = metrics_dict['segm_AP']
            
            logger.info(f"✅ Trial {trial.number} completed: AP = {primary_metric:.4f}")
            logger.info(f"📊 User attributes stored for Optuna analysis")
            
            return primary_metric
        else:
            logger.warning(f"❌ Trial {trial.number}: Could not extract metrics")
            return 0.0

    def run_optimization_with_user_attributes(self):
        """
        Run single-objective optimization with additional metrics stored as user attributes.
        This allows Optuna to use all metrics in its analysis while optimizing for AP.
        """
        logger.info(f"=== POINTREND OPTIMIZATION WITH USER ATTRIBUTES ===")
        logger.info(f"Study: {self.study_name}_with_attributes")
        logger.info(f"Trials: {self.n_trials}")
        logger.info(f"Primary objective: segm_AP (maximize)")
        logger.info(f"Additional metrics: Stored as user attributes for analysis")
        
        # Create study with user attributes
        storage_url = f"sqlite:///{self.base_output_dir}/{self.study_name}_with_attributes.db"
        
        logger.info("Creating/resuming study with user attributes...")
        study = optuna.create_study(
            study_name=f"{self.study_name}_with_attributes",
            storage=storage_url,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=3,
                interval_steps=2
            )
        )

        # Warm-start: seed with RTX6000 best (trial 180, AP=55.6) scaled for B200.
        # Only enqueue if this is a fresh study (no trials yet) to avoid duplicates on resume.
        if len(study.trials) == 0:
            logger.info("Enqueueing T3-scaled warm-start trial...")
            study.enqueue_trial({
                # batch=4: conservative for full-native (2480x2210) images on B200
                # lr: RTX6000 best 2.98e-4 scaled by linear rule × (4/6) ≈ 2.0e-4
                'batch_size':                       4,
                'base_lr':                          2.0e-4,
                # roi_batch: same as B200 prior (was memory-limited at 39 on RTX6000)
                'roi_batch_size':                   128,
                # PointRend — unchanged from RTX6000 best
                'pointrend_subdivision_points':     349,
                'pointrend_importance_sample_ratio': 0.476,
                # Augmentation — unchanged from RTX6000 best
                'horizontal_flip_prob':             0.372,
                'vertical_flip_prob':               0.092,
                # ROI sampling — unchanged
                'roi_positive_ratio':               0.465,
                'roi_negative_ratio':               0.544,
                # RPN thresholds — unchanged
                'rpn_positive_threshold':           0.220,
                'rpn_negative_threshold':           0.192,
            })

        try:
            study.optimize(self.objective_with_user_attributes, n_trials=self.n_trials)
        except KeyboardInterrupt:
            logger.info("Optimization interrupted by user")
        
        # Save results with user attributes analysis
        self.save_results_with_user_attributes(study)
        return study

    def save_results_with_user_attributes(self, study):
        """Save optimization results with user attributes analysis."""
        results_dir = self.base_output_dir / "optimization_results_with_attributes"
        results_dir.mkdir(exist_ok=True)
        
        # Check if there are any completed trials
        completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        
        if completed_trials:
            # Analyze user attributes across all trials
            attribute_analysis = {}
            user_attributes = [
                "segm_AP50", "segm_AP75", "bbox_AP", "bbox_segm_gap", "ap50_ap75_gap",
                "final_total_loss", "convergence_quality", "training_time_minutes", 
                "max_memory_mb", "loss_reduction_rate"
            ]
            
            for attr in user_attributes:
                values = [t.user_attrs.get(attr, 0.0) for t in completed_trials if t.user_attrs.get(attr) is not None]
                if values:
                    attribute_analysis[attr] = {
                        "mean": sum(values) / len(values),
                        "min": min(values),
                        "max": max(values),
                        "std": (sum((x - sum(values)/len(values))**2 for x in values) / len(values))**0.5
                    }
            
            # Save comprehensive results
            results_file = results_dir / "optimization_with_attributes_results.json"
            with open(results_file, 'w') as f:
                json.dump({
                    "optimization_type": "pointrend_with_user_attributes",
                    "best_value": study.best_value,
                    "best_params": study.best_params,
                    "best_trial_number": study.best_trial.number,
                    "n_trials": len(study.trials),
                    "successful_trials": len(completed_trials),
                    "user_attributes_analysis": attribute_analysis,
                    "best_trial_attributes": study.best_trial.user_attrs
                }, f, indent=2)
            
            logger.info(f"=== OPTIMIZATION WITH USER ATTRIBUTES COMPLETED ===")
            logger.info(f"Best trial: {study.best_trial.number}")
            logger.info(f"Best AP: {study.best_value:.4f}")
            logger.info(f"User attributes analysis saved to: {results_file}")
            
            # Log attribute analysis
            logger.info(f"📊 User attributes analysis:")
            for attr, stats in attribute_analysis.items():
                logger.info(f"  {attr}: mean={stats['mean']:.4f}, std={stats['std']:.4f}, range=[{stats['min']:.4f}, {stats['max']:.4f}]")
        else:
            logger.info(f"=== OPTIMIZATION WITH USER ATTRIBUTES INCOMPLETE ===")
            logger.info(f"No trials completed successfully")

    def objective_multi_objective(self, trial):
        """
        Multi-objective optimization that considers multiple metrics.
        Returns a tuple of objectives for Optuna to optimize.
        """
        # Get trial parameters
        trial_params = self.suggest_hyperparameters(trial)
        
        # Create trial directory with consistent naming
        trial_dir = self.base_output_dir / f"trial_{trial.number:03d}"
        trial_dir.mkdir(exist_ok=True)
        
        # Create trial configuration
        trial_config_path, _ = self.create_config_for_trial(trial_params, trial.number)
        
        # Log trial parameters
        logger.info(f"=== Multi-Objective PointRend Trial {trial.number} ===")
        logger.info(f"🎯 STRATEGY: {trial_params['resolution_strategy']} + {trial_params['anchor_strategy']}")
        
        # Save trial parameters
        with open(trial_dir / "trial_params.json", 'w') as f:
            json.dump(trial_params, f, indent=2)
        
        # Build training command
        command = [
            "python", str(self.training_script),
            "--config", str(trial_config_path),
            "--output_dir", str(trial_dir),
        ]
        
        if (trial_dir / "last_checkpoint").exists():
            command.append("--resume")
        
        try:
            logger.info(f"Starting multi-objective trial {trial.number}...")
            
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=3600 * 5,  # 5 hour timeout (B200: higher res + more iters)
                cwd=str(self.project_root)
            )
            
            # Log training output
            with open(trial_dir / "training_log.txt", 'w') as f:
                f.write(f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}")
            
            logger.info(f"✅ Trial {trial.number} training completed successfully")
            
        except subprocess.TimeoutExpired:
            logger.warning(f"Trial {trial.number} timed out")
            import optuna
            raise optuna.TrialPruned("timeout")
        except subprocess.CalledProcessError as e:
            logger.error(f"Trial {trial.number} failed with return code {e.returncode}")

            # Enhanced error logging
            error_log_path = trial_dir / f"trial_{trial.number:03d}_error.log"
            with open(error_log_path, 'w') as f:
                f.write(f"=== MULTI-OBJECTIVE TRIAL {trial.number} ERROR ===\n")
                f.write(f"Trial parameters:\n{json.dumps(trial_params, indent=2)}\n\n")
                f.write(f"--- STDOUT ---\n{e.stdout}\n")
                f.write(f"--- STDERR ---\n{e.stderr}\n")

            logger.error(f"Full error log saved to: {error_log_path}")
            import optuna
            # Linux OOM-killer / SIGKILL: process dies before stderr is flushed,
            # so the string-match below would miss it. Treat as TrialPruned so the
            # multi-objective sampler doesn't learn (0,0,0,0) for a capacity issue.
            if e.returncode in (-9, 137):
                logger.warning(f"Trial {trial.number} OOM-killed (rc={e.returncode}) — pruning")
                raise optuna.TrialPruned(f"oom-killed (rc={e.returncode})")
            if e.stderr and ('out of memory' in e.stderr.lower() or 'cuda out of memory' in e.stderr.lower()):
                raise optuna.TrialPruned("oom")
            return (0.0, 0.0, 0.0, 0.0)  # Return zeros for all objectives
        except Exception as e:
            logger.error(f"Trial {trial.number} failed with exception: {e}")
            import optuna
            if 'out of memory' in str(e).lower():
                raise optuna.TrialPruned("oom")
            return (0.0, 0.0, 0.0, 0.0)  # Return zeros for all objectives
        
        # Extract comprehensive metrics
        logger.info(f"🔍 Extracting multi-objective metrics for trial {trial.number}")
        metrics_dict = self.extract_comprehensive_metrics(trial_dir)
        
        if metrics_dict and 'segm_AP' in metrics_dict:
            # Save comprehensive metrics
            self.save_trial_metrics(trial_dir, metrics_dict)
            
            # Define multiple objectives
            primary_ap = metrics_dict['segm_AP']
            
            # Secondary objectives (to be minimized or maximized)
            # 1. Bbox-Segm gap (minimize - lower is better)
            bbox_segm_gap = metrics_dict.get('bbox_AP', 0) - primary_ap
            
            # 2. AP50-AP75 gap (minimize - lower indicates better precision)
            ap50_ap75_gap = metrics_dict.get('segm_AP50', 0) - metrics_dict.get('segm_AP75', 0)
            
            # 3. Training efficiency (minimize training time)
            training_time = metrics_dict.get('training_time_minutes', 1000)
            
            # 4. Convergence quality (maximize - convert to numeric)
            convergence_score = 1.0 if metrics_dict.get('convergence_quality') == 'good' else \
                               0.5 if metrics_dict.get('convergence_quality') == 'moderate' else 0.0
            
            logger.info(f"🎯 Multi-objective results for trial {trial.number}:")
            logger.info(f"  Primary AP: {primary_ap:.4f} (maximize)")
            logger.info(f"  Bbox-Segm gap: {bbox_segm_gap:.2f} (minimize)")
            logger.info(f"  AP50-AP75 gap: {ap50_ap75_gap:.2f} (minimize)")
            logger.info(f"  Training time: {training_time:.1f} min (minimize)")
            logger.info(f"  Convergence score: {convergence_score:.1f} (maximize)")
            
            # Return tuple of objectives: (maximize, minimize, minimize, minimize, maximize)
            return (primary_ap, bbox_segm_gap, ap50_ap75_gap, training_time, convergence_score)
        else:
            logger.warning(f"❌ Trial {trial.number}: Could not extract metrics")
            return (0.0, 100.0, 100.0, 1000.0, 0.0)  # Worst possible values

    def run_multi_objective_optimization(self):
        """
        Run multi-objective Bayesian optimization using all available metrics.
        """
        logger.info(f"=== MULTI-OBJECTIVE POINTREND OPTIMIZATION ===")
        logger.info(f"Study: {self.study_name}_multi_objective")
        logger.info(f"Trials: {self.n_trials}")
        logger.info(f"Objectives: AP (max), Bbox-Segm gap (min), AP50-AP75 gap (min), Training time (min), Convergence (max)")
        
        # Create study with multi-objective optimization
        storage_url = f"sqlite:///{self.base_output_dir}/{self.study_name}_multi_objective.db"
        
        # Create new study for multi-objective optimization
        logger.info("Creating multi-objective study...")
        study = optuna.create_study(
            study_name=f"{self.study_name}_multi_objective",
            storage=storage_url,
            load_if_exists=False,
            directions=["maximize", "minimize", "minimize", "minimize", "maximize"],  # 5 objectives
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=3,
                interval_steps=2
            )
        )
        
        try:
            study.optimize(self.objective_multi_objective, n_trials=self.n_trials)
        except KeyboardInterrupt:
            logger.info("Multi-objective optimization interrupted by user")
        
        # Save multi-objective results
        self.save_multi_objective_results(study)
        return study

    def save_multi_objective_results(self, study):
        """Save multi-objective optimization results."""
        results_dir = self.base_output_dir / "multi_objective_results"
        results_dir.mkdir(exist_ok=True)
        
        # Check if there are any completed trials
        completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        
        if completed_trials:
            # Get Pareto front (non-dominated solutions)
            pareto_trials = study.best_trials
            
            # Save Pareto front results
            pareto_results = []
            for trial in pareto_trials:
                pareto_results.append({
                    "trial_number": trial.number,
                    "values": trial.values,  # [ap, bbox_segm_gap, ap50_ap75_gap, training_time, convergence]
                    "params": trial.params,
                    "objectives": {
                        "segm_AP": trial.values[0],
                        "bbox_segm_gap": trial.values[1],
                        "ap50_ap75_gap": trial.values[2],
                        "training_time_minutes": trial.values[3],
                        "convergence_score": trial.values[4]
                    }
                })
            
            # Save to file
            pareto_file = results_dir / "pareto_front.json"
            with open(pareto_file, 'w') as f:
                json.dump({
                    "optimization_type": "multi_objective_pointrend",
                    "n_pareto_solutions": len(pareto_trials),
                    "n_total_trials": len(study.trials),
                    "n_completed_trials": len(completed_trials),
                    "objectives": [
                        "segm_AP (maximize)",
                        "bbox_segm_gap (minimize)", 
                        "ap50_ap75_gap (minimize)",
                        "training_time_minutes (minimize)",
                        "convergence_score (maximize)"
                    ],
                    "pareto_front": pareto_results
                }, f, indent=2)
            
            logger.info(f"=== MULTI-OBJECTIVE OPTIMIZATION COMPLETED ===")
            logger.info(f"Pareto front solutions: {len(pareto_trials)}")
            logger.info(f"Total trials: {len(study.trials)}")
            logger.info(f"Pareto front saved to: {pareto_file}")
            
            # Log Pareto front solutions
            for i, trial in enumerate(pareto_trials):
                logger.info(f"Pareto solution {i+1}:")
                logger.info(f"  Trial: {trial.number}")
                logger.info(f"  AP: {trial.values[0]:.4f}")
                logger.info(f"  Bbox-Segm gap: {trial.values[1]:.2f}")
                logger.info(f"  AP50-AP75 gap: {trial.values[2]:.2f}")
                logger.info(f"  Training time: {trial.values[3]:.1f} min")
                logger.info(f"  Convergence: {trial.values[4]:.1f}")
        else:
            logger.info(f"=== MULTI-OBJECTIVE OPTIMIZATION INCOMPLETE ===")
            logger.info(f"No trials completed successfully")

    def objective(self, trial):
        """
        Objective function for PointRend configuration comparison.
        """
        # Get trial parameters
        trial_params = self.suggest_hyperparameters(trial)
        
        # Create trial directory with consistent naming
        trial_dir = self.base_output_dir / f"trial_{trial.number:03d}"
        trial_dir.mkdir(exist_ok=True)
        
        # Create trial configuration
        trial_config_path, _ = self.create_config_for_trial(trial_params, trial.number)
        
        # Log trial parameters
        logger.info(f"=== PointRend Configuration Comparison Trial {trial.number} ===")
        logger.info(f"🎯 STRATEGY: {trial_params['resolution_strategy']} + {trial_params['anchor_strategy']}")
        logger.info(f"🎯 ROI Peduncles: Batch={trial_params['roi_batch_size']}, PosFrac={trial_params['roi_positive_ratio']:.2f}")
        logger.info(f"📐 Resolution: {trial_params['resolution_strategy']}")
        logger.info(f"🎨 PointRend: {trial_params['pointrend_subdivision_points']} points")
        logger.info(f"🔧 FPN: fuse_type={trial_params['fpn_fuse_type']}, norm={trial_params['fpn_norm']}")
        logger.info(f"🔧 ResNet: deform_strategy={trial_params['resnet_deform_strategy']}")
        logger.info(f"🚀 Batch Size: {trial_params['batch_size']}")
        
        # Log anchor configuration
        anchor_config = self.create_anchor_config(trial_params)
        logger.info(f"🔗 ANCHORS: {len(anchor_config['sizes'])} FPN levels with sizes {anchor_config['sizes']}")
        logger.info(f"🔗 ASPECT RATIOS: {len(anchor_config['aspect_ratios'][0])} ratios per FPN level: {anchor_config['aspect_ratios'][0]}")
        
        # Save trial parameters
        with open(trial_dir / "trial_params.json", 'w') as f:
            json.dump(trial_params, f, indent=2)
        
        # Build training command
        command = [
            "python", str(self.training_script),
            "--config", str(trial_config_path),
            "--output_dir", str(trial_dir),
        ]
        
        if (trial_dir / "last_checkpoint").exists():
            command.append("--resume")
        
        try:
            logger.info(f"Starting PointRend configuration comparison trial {trial.number}...")
            
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=3600 * 5,  # 5 hour timeout (B200: higher res + more iters)
                cwd=str(self.project_root)
            )
            
            # Log training output
            with open(trial_dir / "training_log.txt", 'w') as f:
                f.write(f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}")
            
            logger.info(f"✅ Trial {trial.number} training completed successfully")
            
        except subprocess.TimeoutExpired:
            logger.warning(f"Trial {trial.number} timed out")
            import optuna
            raise optuna.TrialPruned("timeout")
        except subprocess.CalledProcessError as e:
            logger.error(f"Trial {trial.number} failed with return code {e.returncode}")
            
            # Enhanced error logging
            error_log_path = trial_dir / f"trial_{trial.number:03d}_error.log"
            with open(error_log_path, 'w') as f:
                f.write(f"=== POINTREND CONFIGURATION COMPARISON TRIAL {trial.number} ERROR ===\n")
                f.write(f"Trial parameters:\n{json.dumps(trial_params, indent=2)}\n\n")
                f.write(f"--- STDOUT ---\n{e.stdout}\n")
                f.write(f"--- STDERR ---\n{e.stderr}\n")
            
            logger.error(f"Full error log saved to: {error_log_path}")
            import optuna
            if e.stderr and ('out of memory' in e.stderr.lower() or 'cuda out of memory' in e.stderr.lower()):
                raise optuna.TrialPruned("oom")
            return 0.0
        except Exception as e:
            logger.error(f"Trial {trial.number} failed with exception: {e}")
            import optuna
            if 'out of memory' in str(e).lower():
                raise optuna.TrialPruned("oom")
            return 0.0
        
        # Extract metrics with comprehensive analysis
        logger.info(f"🔍 Extracting metrics for trial {trial.number} from {trial_dir}")
        
        # Get comprehensive metrics dictionary
        metrics_dict = self.extract_comprehensive_metrics(trial_dir)
        
        if metrics_dict and 'segm_AP' in metrics_dict:
            primary_metric = metrics_dict['segm_AP']
            
            # Save comprehensive metrics for Optuna analysis
            self.save_trial_metrics(trial_dir, metrics_dict)
            
            # Log key insights for Optuna optimization
            logger.info(f"✅ Trial {trial.number} completed: AP = {primary_metric:.4f}")
            
            # Additional insights that could help Optuna
            if 'convergence_quality' in metrics_dict:
                logger.info(f"📈 Convergence quality: {metrics_dict['convergence_quality']}")
            
            if 'bbox_AP' in metrics_dict:
                bbox_segm_gap = metrics_dict['bbox_AP'] - metrics_dict['segm_AP']
                logger.info(f"📊 Bbox-Segm gap: {bbox_segm_gap:.2f}")
            
            return primary_metric
        else:
            logger.warning(f"❌ Trial {trial.number}: Could not extract primary metric")
            logger.warning(f"❌ Trial directory contents: {[f.name for f in trial_dir.iterdir()]}")
            return 0.0
    
    def extract_comprehensive_metrics(self, trial_dir):
        """
        Extract comprehensive metrics for Optuna analysis.
        Returns a dictionary with all available metrics.
        """
        
        # Priority 1: Early stopping summary
        early_stopping_file = trial_dir / "early_stopping_summary.txt"
        if early_stopping_file.exists():
            try:
                with open(early_stopping_file, 'r') as f:
                    content = f.read()
                
                import re
                # Look for the actual format: "Best {metric_name}: {value}"
                ap_match = re.search(r'Best\s+([^:]+):\s*([\d.]+)', content)
                if ap_match:
                    metric_name = ap_match.group(1).strip()
                    metric_value = float(ap_match.group(2))
                    logger.info(f"✅ Extracted from early stopping: {metric_name} = {metric_value}")
                    return {'segm_AP': metric_value}
                    
            except Exception as e:
                logger.warning(f"Could not parse early_stopping_summary.txt: {e}")
        
        # Priority 2: Training logs - look for final evaluation results
        log_files = list(trial_dir.glob("training_log.txt"))
        if log_files:
            try:
                with open(log_files[0], 'r') as f:
                    content = f.read()
                
                import re
                
                # Extract multiple metrics for comprehensive analysis
                metrics = {}
                
                # 1. Primary AP metrics (segmentation)
                segm_patterns = [
                    r"segm:\s*\{'AP':\s*([\d.]+)",  # segm: {'AP': 50.79, ...}
                    r"Average Precision\s+\(AP\)\s+@\[ IoU=0\.50:0\.95 \| area=\s+all \| maxDets=100 \]\s*=\s*([\d.]+)",  # COCO format
                    r"segm/AP.*?:\s*([\d.]+)",  # segm/AP: value
                ]
                
                for pattern in segm_patterns:
                    matches = re.findall(pattern, content, re.IGNORECASE)
                    if matches:
                        metrics['segm_AP'] = float(matches[-1])
                        break
                
                # 2. Additional AP metrics for comprehensive analysis
                # AP50 (IoU=0.50)
                ap50_match = re.search(r"'AP50':\s*([\d.]+)", content)
                if ap50_match:
                    metrics['segm_AP50'] = float(ap50_match.group(1))
                
                # AP75 (IoU=0.75)
                ap75_match = re.search(r"'AP75':\s*([\d.]+)", content)
                if ap75_match:
                    metrics['segm_AP75'] = float(ap75_match.group(1))
                
                # 3. Bounding box metrics for comparison
                bbox_patterns = [
                    r"bbox:\s*\{'AP':\s*([\d.]+)",  # bbox: {'AP': 67.77, ...}
                    r"bbox/AP.*?:\s*([\d.]+)",  # bbox/AP: value
                ]
                
                for pattern in bbox_patterns:
                    matches = re.findall(pattern, content, re.IGNORECASE)
                    if matches:
                        metrics['bbox_AP'] = float(matches[-1])
                        break
                
                # 4. Training loss analysis for convergence quality
                # Extract final training loss values
                loss_patterns = [
                    r"total_loss:\s*([\d.]+)",
                    r"loss_cls:\s*([\d.]+)",
                    r"loss_box_reg:\s*([\d.]+)",
                    r"loss_mask:\s*([\d.]+)",
                    r"loss_mask_point:\s*([\d.]+)",
                    r"loss_rpn_cls:\s*([\d.]+)",
                    r"loss_rpn_loc:\s*([\d.]+)"
                ]
                
                loss_names = ['total_loss', 'loss_cls', 'loss_box_reg', 'loss_mask', 
                            'loss_mask_point', 'loss_rpn_cls', 'loss_rpn_loc']
                
                for i, pattern in enumerate(loss_patterns):
                    matches = re.findall(pattern, content)
                    if matches:
                        # Take the last 10 values and average them for stability
                        recent_losses = [float(x) for x in matches[-10:]]
                        metrics[f'final_{loss_names[i]}'] = sum(recent_losses) / len(recent_losses)
                
                # 5. Training convergence analysis
                # Check if loss is still decreasing (good) or plateaued (bad)
                total_loss_matches = re.findall(r"total_loss:\s*([\d.]+)", content)
                if len(total_loss_matches) >= 20:
                    recent_losses = [float(x) for x in total_loss_matches[-20:]]
                    early_losses = [float(x) for x in total_loss_matches[-40:-20]]
                    
                    if early_losses:
                        recent_avg = sum(recent_losses) / len(recent_losses)
                        early_avg = sum(early_losses) / len(early_losses)
                        loss_reduction = (early_avg - recent_avg) / early_avg if early_avg > 0 else 0
                        metrics['loss_reduction_rate'] = loss_reduction
                        
                        # Convergence quality indicator
                        if loss_reduction > 0.1:  # Still learning well
                            metrics['convergence_quality'] = 'good'
                        elif loss_reduction > 0.05:  # Moderate learning
                            metrics['convergence_quality'] = 'moderate'
                        else:  # Plateaued
                            metrics['convergence_quality'] = 'plateaued'
                
                # 6. Training time and efficiency metrics
                time_match = re.search(r"Total training time:\s*([\d:]+)", content)
                if time_match:
                    time_str = time_match.group(1)
                    # Convert HH:MM:SS to minutes
                    time_parts = time_str.split(':')
                    if len(time_parts) == 3:
                        hours, minutes, seconds = map(int, time_parts)
                        total_minutes = hours * 60 + minutes + seconds / 60
                        metrics['training_time_minutes'] = total_minutes
                
                # 7. Memory usage
                memory_match = re.search(r"max_mem:\s*(\d+)M", content)
                if memory_match:
                    metrics['max_memory_mb'] = int(memory_match.group(1))
                
                # Log all extracted metrics for Optuna analysis
                if metrics:
                    logger.info(f"📊 Multi-metric analysis for trial {trial_dir.name}:")
                    for metric_name, value in metrics.items():
                        if isinstance(value, float):
                            logger.info(f"  {metric_name}: {value:.4f}")
                        else:
                            logger.info(f"  {metric_name}: {value}")
                    
                    # Return metrics dictionary
                    if 'segm_AP' in metrics:
                        primary_metric = metrics['segm_AP']
                        
                        # Enhanced logging for Optuna optimization insights
                        logger.info(f"🎯 Primary metric (segm_AP): {primary_metric:.4f}")
                        
                        # Log insights that could help Optuna
                        if 'bbox_AP' in metrics:
                            bbox_segm_gap = metrics['bbox_AP'] - metrics['segm_AP']
                            logger.info(f"📊 Bbox-Segm gap: {bbox_segm_gap:.2f} (lower is better)")
                        
                        if 'segm_AP50' in metrics and 'segm_AP75' in metrics:
                            ap50_ap75_gap = metrics['segm_AP50'] - metrics['segm_AP75']
                            logger.info(f"📊 AP50-AP75 gap: {ap50_ap75_gap:.2f} (lower indicates better precision)")
                        
                        if 'convergence_quality' in metrics:
                            logger.info(f"📈 Convergence: {metrics['convergence_quality']}")
                        
                        if 'loss_reduction_rate' in metrics:
                            logger.info(f"📉 Loss reduction: {metrics['loss_reduction_rate']:.3f}")
                        
                        return metrics
                        
            except Exception as e:
                logger.warning(f"Could not parse training log: {e}")
        
        # Priority 3: Metrics JSON
        metrics_path = trial_dir / "metrics.json"
        if metrics_path.exists():
            try:
                with open(metrics_path, 'r') as f:
                    metrics = json.load(f)
                
                # Look for various AP metrics in order of preference
                for metric_name in ["segm/AP", "bbox/AP", "AP", "best_ap", "final_ap"]:
                    if metric_name in metrics:
                        metric_value = float(metrics[metric_name])
                        logger.info(f"✅ Extracted from metrics.json: {metric_name} = {metric_value}")
                        return {'segm_AP': metric_value}
                        
            except Exception as e:
                logger.warning(f"Could not parse metrics.json: {e}")
        
        # Priority 4: Look for any AP values in the trial directory
        logger.warning(f"❌ Could not extract metric from any source in {trial_dir}")
        logger.warning(f"Available files: {[f.name for f in trial_dir.iterdir()]}")
        
        return None

    def extract_peduncle_metric(self, trial_dir):
        """
        Extract primary metric for peduncle detection (legacy function).
        Now uses the comprehensive metrics extraction.
        """
        metrics_dict = self.extract_comprehensive_metrics(trial_dir)
        if metrics_dict and 'segm_AP' in metrics_dict:
            return metrics_dict['segm_AP']
        return None
    
    def run_optimization(self):
        """
        Run Bayesian optimization to compare two PointRend configurations.
        """
        logger.info(f"=== POINTREND CONFIGURATION COMPARISON OPTIMIZATION ===")
        logger.info(f"Study: {self.study_name}")
        logger.info(f"Trials: {self.n_trials}")
        logger.info(f"Target: Compare traditional PointRend vs dataset-optimized approach")
        logger.info(f"Strategy: Traditional (max 1333) + standard anchors vs Dataset-optimized (max 1333) + peduncle anchors")
        
        # Create study with persistence - RESUME from existing study
        storage_url = f"sqlite:///{self.base_output_dir}/{self.study_name}.db"
        db_path = Path(f"{self.base_output_dir}/{self.study_name}.db")
        
        # Create new study for configuration comparison
        logger.info("Creating new study for configuration comparison...")
        study = optuna.create_study(
            study_name=self.study_name,
            storage=storage_url,
            load_if_exists=True,  # Enable resumability from existing study
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=3,
                interval_steps=2
            )
        )
        
        try:
            study.optimize(self.objective, n_trials=self.n_trials)
        except KeyboardInterrupt:
            logger.info("Optimization interrupted by user")
        
        # Save results
        self.save_results(study)
        return study
    
    def save_results(self, study):
        """Save optimization results with configuration comparison analysis."""
        results_dir = self.base_output_dir / "optimization_results"
        results_dir.mkdir(exist_ok=True)
        
        # Check if there are any completed trials
        completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        
        # Save results
        best_trial_path = results_dir / "best_configuration_comparison_trial.json"
        
        if completed_trials:
            # There are completed trials - save best results
            with open(best_trial_path, 'w') as f:
                json.dump({
                    "optimization_type": "pointrend_configuration_comparison",
                    "target_object_size": f"{self.avg_peduncle_size[0]}×{self.avg_peduncle_size[1]}px",
                    "comparison_strategies": {
                        "traditional_pointrend": "Standard PointRend (max 1333) + COCO anchors",
                        "dataset_optimized": "Dataset-optimized (max 1333) + peduncle anchors"
                    },
                    "best_value": study.best_value,
                    "best_params": study.best_params,
                    "best_trial_number": study.best_trial.number,
                    "n_trials": len(study.trials),
                    "successful_trials": len(completed_trials)
                }, f, indent=2)
            
            logger.info(f"=== CONFIGURATION COMPARISON COMPLETED ===")
            logger.info(f"Best trial: {study.best_trial.number}")
            logger.info(f"Best AP: {study.best_value:.4f}")
            logger.info(f"Best configuration saved to: {best_trial_path}")
        else:
            # No completed trials - save summary without best results
            with open(best_trial_path, 'w') as f:
                json.dump({
                    "optimization_type": "pointrend_configuration_comparison",
                    "target_object_size": f"{self.avg_peduncle_size[0]}×{self.avg_peduncle_size[1]}px",
                    "comparison_strategies": {
                        "traditional_pointrend": "Standard PointRend (max 1333) + COCO anchors",
                        "dataset_optimized": "Dataset-optimized (max 1333) + peduncle anchors"
                    },
                    "best_value": None,
                    "best_params": None,
                    "best_trial_number": None,
                    "n_trials": len(study.trials),
                    "successful_trials": 0,
                    "status": "No trials completed successfully"
                }, f, indent=2)
            
            logger.info(f"=== CONFIGURATION COMPARISON INCOMPLETE ===")
            logger.info(f"Total trials attempted: {len(study.trials)}")
            logger.info(f"Successful trials: 0")
            logger.info(f"Results summary saved to: {best_trial_path}")


def main():
    """
    Main execution for PointRend configuration comparison optimization.
    """
    
    # Get trial count from environment variable or use default
    import os
    n_trials = int(os.environ.get('OPTUNA_N_TRIALS', 200))

    # Initialize optimizer — resolution fixed at T3 native (2480x2210)
    optimizer = PeduncleOptimizer(
        base_config_path="scripts/detectron2/train_validate/config_detectron2.yaml",
        training_script="scripts/detectron2/train_validate/train_detectron2.py",
        base_output_dir="optuna_pointrend_b200_t3",
        study_name="pointrend_b200_t3",
        n_trials=n_trials,
    )

    # Run optimization with full metric logging
    study = optimizer.run_optimization_with_user_attributes()
    
    print(f"\n{'='*70}")
    print("POINTREND CONFIGURATION COMPARISON OPTIMIZATION COMPLETE")
    print(f"{'='*70}")
    print(f"🎯 Target: Compare traditional PointRend vs dataset-optimized approach")
    print(f"📊 Best trial: {study.best_trial.number}")
    print(f"🏆 Best AP: {study.best_value:.6f}")
    print(f"\n🔧 OPTIMAL CONFIGURATION:")
    
    # Display results grouped by optimization category
    best_params = study.best_params
    
    # Strategy configuration
    strategy_params = {k: v for k, v in best_params.items() if k in ['resolution_strategy', 'anchor_strategy']}
    if strategy_params:
        print(f"\n🎯 Strategy Configuration:")
        for param, value in strategy_params.items():
            print(f"  {param}: {value}")
    
    # PointRend configuration
    pointrend_params = {k: v for k, v in best_params.items() if 'pointrend' in k}
    if pointrend_params:
        print(f"\n✨ PointRend Configuration:")
        for param, value in pointrend_params.items():
            print(f"  {param}: {value}")
    
    # Training parameters
    training_params = {k: v for k, v in best_params.items() 
                      if k not in strategy_params and k not in pointrend_params}
    if training_params:
        print(f"\n⚙️ Training Configuration:")
        for param, value in training_params.items():
            print(f"  {param}: {value}")
    
    print(f"\n📁 Results saved to: {optimizer.base_output_dir}/optimization_results/")
    print(f"🔧 Use best configuration for optimal peduncle detection!")


if __name__ == "__main__":
    main()