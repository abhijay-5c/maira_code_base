#!/usr/bin/env python3
"""
Chest X-ray Classification with RAD-DINO-MAIRA-2 Encoder
Main training script with phased training approach.
"""

import os
import sys
import argparse
import time
import logging
from typing import Dict, Any

import torch
import torch.nn as nn
import wandb

from config import Config
from data_loader import (
    create_data_loaders,
    get_class_weights,
    get_class_weights_from_dataset,
    get_bce_pos_weight_from_dataset,
)
from model import create_model
from trainer import ChestClassifierTrainer
from evaluator import Evaluator
from utils import (
    set_seed, setup_logging, get_device, print_model_summary,
    create_directory_structure, save_config, format_time
)
from slack_alerts import notify as slack_notify, notify_metrics as slack_notify_metrics, is_enabled as slack_enabled

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Chest X-ray Classification Training')
    
    # Task / anatomy arguments
    parser.add_argument(
        '--anatomy',
        type=str,
        default='chest',
        choices=['chest', 'knee', 'other'],
        help='Controls defaults like num_classes (chest=2, others=1) without changing code.'
    )
    parser.add_argument(
        '--num_classes',
        type=int,
        default=None,
        choices=[1, 2],
        help='Override classifier outputs. If not set: chest=2, other/knee=1.'
    )

    # Data arguments
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Base dir for images when not using --data_csv (e.g. with separate train/val/test CSVs or directory layout). Unused when --data_csv is set and paths in CSV are absolute.')
    parser.add_argument('--data_csv', type=str,
                       default='/root/kia/knee/data-prep/filepath_labels_onehot.csv',
                       help='Single CSV with file_path, split, label (train/val/test)')
    parser.add_argument('--train_csv', type=str, default=None,
                       help='CSV file with training data paths and labels (ignored if data_csv set)')
    parser.add_argument('--val_csv', type=str, default=None,
                       help='CSV file with validation data paths and labels')
    parser.add_argument('--test_csv', type=str, default=None,
                       help='CSV file with test data paths and labels')
    
    # Model arguments
    parser.add_argument('--model_name', type=str, default='microsoft/rad-dino-maira-2',
                       help='HuggingFace model name')
    parser.add_argument('--hidden_dim', type=int, default=512,
                       help='Hidden dimension for classifier')
    parser.add_argument('--dropout_rate', type=float, default=0.1,
                       help='Dropout rate')
    
    # Training arguments
    # Fine-tuning default: do phase1 only (frozen encoder) unless user enables phase2.
    parser.add_argument('--phase1_epochs', type=int, default=5,
                       help='Number of epochs for phase 1 (frozen encoder)')
    parser.add_argument('--phase2_epochs', type=int, default=40,
                       help='Number of epochs for phase 2 (unfrozen encoder). Must be >0 when --start_phase 2.')
    parser.add_argument('--phase1_lr', type=float, default=1e-5,
                       help='Learning rate for phase 1')
    parser.add_argument('--phase2_lr', type=float, default=1e-5,
                       help='Learning rate for phase 2')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (fallback if phase batch sizes not set)')
    parser.add_argument('--phase1_batch_size', type=int, default=64,
                       help='Batch size for phase 1 (frozen encoder; can be larger)')
    parser.add_argument('--phase2_batch_size', type=int, default=48,
                       help='Batch size for phase 2 (unfrozen encoder)')
    parser.add_argument(
        '--val_batch_size_phase1',
        type=int,
        default=None,
        help='Validation + test batch size while training phase 1 (default: same as --phase1_batch_size). '
             'Use a smaller value than train batch to reduce memory spikes during Validation.',
    )
    parser.add_argument(
        '--val_batch_size_phase2',
        type=int,
        default=None,
        help='Validation + test batch size while training phase 2 (default: same as --phase2_batch_size).',
    )
    parser.add_argument('--eval_batch_size', type=int, default=64,
                       help='Batch size for evaluation (--test_only / --eval_only); use smaller to avoid OOM')
    parser.add_argument('--image_size', type=int, default=518,
                       help='Target square side after Albumentations (align with MAIRA-2 ~518px backbone input)')
    parser.add_argument(
        '--resize_mode',
        type=str,
        default='letterbox',
        choices=['letterbox', 'squash'],
        help='letterbox: uniform scale to fit inside image_size×image_size, pad to square; '
             'squash: resize each axis independently (legacy, distorts aspect ratio)',
    )

    # Loss arguments
    parser.add_argument('--use_focal_loss', action='store_true',
                        help='Use focal loss (recommended for extreme imbalance / hard examples).')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma (higher focuses more on hard examples).')
    parser.add_argument('--focal_alpha', type=float, default=1.0,
                        help='Focal loss alpha multiplier.')
    
    # System arguments
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device to use (e.g. cuda:0, cuda:1, cpu)')
    parser.add_argument('--num_workers', type=int, default=os.cpu_count(),
                       help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    # Logging arguments
    parser.add_argument('--use_wandb', action='store_true',
                       help='Use Weights & Biases logging')
    parser.add_argument('--project_name', type=str, default='chest-classifier',
                       help='Wandb project name')
    parser.add_argument('--log_level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    # Checkpoint arguments
    parser.add_argument('--output_parent_dir', type=str,
                       default='/root/kia/disk/kxr-normal-abnormal/knee-maira-binary',
                       help='Parent directory for checkpoints, logs, results')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                       help='Directory to save checkpoints (default: output_parent_dir/checkpoints)')
    parser.add_argument('--resume_from', type=str,
                       default='/root/kia/disk/kxr-normal-abnormal/knee-maira-binary/checkpoints/checkpoint_phase2_epoch_034.pth',
                       help='Path to checkpoint to resume from')
    parser.add_argument('--allow_train_from_scratch', action='store_true',
                        help='Bypass require_pretrained_checkpoint (allow training without --resume_from). '
                             'Useful for first-time runs and smoke tests.')
    parser.add_argument('--start_phase', type=int, default=1, choices=[1, 2],
                       help='Start training from phase 1 (frozen) or phase 2 (unfrozen). Default 1 runs Phase 1. '
                            'Use --start_phase 2 with --resume_from and --phase2_epochs > 0 to continue unfrozen fine-tuning.')
    
    # Sampling / weighting arguments
    parser.add_argument('--use_weighted_sampler', action='store_true',
                        help='Use WeightedRandomSampler for the training loader (oversample rare abnormal/pathology cases).')
    parser.add_argument('--use_pathology_sample_weights', action='store_true',
                        help='Compute per-sample weights from pathology columns and use them for sampler and per-sample loss weighting (abnormal-only).')
    parser.add_argument('--pathology_weight_config_module', type=str, default='knee_pathology_weights',
                        help='Python module that provides pathology weighting config (default: chest_pathology_weights).')

    # Evaluation arguments
    parser.add_argument('--eval_only', action='store_true',
                       help='Evaluate checkpoint on validation set and test set (no training)')
    parser.add_argument('--test_only', action='store_true',
                       help='Validate checkpoint on test set only; writes report to results/test (no training)')
    parser.add_argument('--test_report_dir', type=str, default=None,
                       help='Directory to write test report (only for --test_only/--eval_only). If set, overrides default results/test.')
    
    return parser.parse_args()

def update_config_from_args(config: Config, args: argparse.Namespace) -> Config:
    """Update configuration with command line arguments."""
    # Task / anatomy
    config.anatomy = getattr(args, 'anatomy', 'other')
    if getattr(args, 'num_classes', None) is not None:
        config.num_classes = int(args.num_classes)
    else:
        config.num_classes = 2 if config.anatomy == 'chest' else 1

    # Data configuration
    config.data_dir = args.data_dir
    config.data_csv = args.data_csv
    config.train_csv = args.train_csv
    config.val_csv = args.val_csv
    config.test_csv = args.test_csv
    # Output parent path
    config.output_parent_dir = getattr(args, 'output_parent_dir', None)
    if config.output_parent_dir:
        config.checkpoint_dir = os.path.join(config.output_parent_dir, 'checkpoints')
        config.log_dir = os.path.join(config.output_parent_dir, 'logs')
    
    # Model configuration
    config.model_name = args.model_name
    config.classifier_hidden_dim = args.hidden_dim
    config.dropout_rate = args.dropout_rate
    
    # Training configuration
    config.phase1_epochs = args.phase1_epochs
    config.phase2_epochs = args.phase2_epochs
    config.phase1_learning_rate = args.phase1_lr
    config.phase2_learning_rate = args.phase2_lr
    config.batch_size = args.batch_size
    config.phase1_batch_size = getattr(args, 'phase1_batch_size', args.batch_size)
    config.phase2_batch_size = getattr(args, 'phase2_batch_size', args.batch_size)
    config.val_batch_size_phase1 = getattr(args, 'val_batch_size_phase1', None)
    config.val_batch_size_phase2 = getattr(args, 'val_batch_size_phase2', None)
    config.image_size = args.image_size
    config.resize_mode = getattr(args, 'resize_mode', 'letterbox')

    # Loss configuration
    config.use_focal_loss = getattr(args, 'use_focal_loss', False)
    config.focal_gamma = getattr(args, 'focal_gamma', config.focal_gamma)
    config.focal_alpha = getattr(args, 'focal_alpha', config.focal_alpha)
    
    # System configuration
    config.device = args.device
    config.num_workers = args.num_workers
    
    # Logging configuration
    config.use_wandb = args.use_wandb
    config.project_name = args.project_name
    if args.checkpoint_dir is not None:
        config.checkpoint_dir = args.checkpoint_dir

    # Sampling / weighting
    config.use_weighted_sampler = getattr(args, 'use_weighted_sampler', False)
    config.use_pathology_sample_weights = getattr(args, 'use_pathology_sample_weights', False)
    config.pathology_weight_config_module = getattr(args, 'pathology_weight_config_module', 'chest_pathology_weights')
    
    return config

def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Load and update configuration (early so we have output paths)
    config = Config()
    config = update_config_from_args(config, args)
    
    # Create directory structure (no data subdirs when using data_csv with full paths)
    base_dir = config.output_parent_dir or '.'
    create_directory_structure(base_dir, data_dirs=not (getattr(config, 'data_csv', None) and os.path.exists(config.data_csv)))
    
    # Setup logging
    log_dir = config.log_dir if config.output_parent_dir else 'logs'
    log_file = setup_logging(log_dir, args.log_level)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting Chest X-ray Classification Training")
    logger.info(f"Arguments: {args}")
    if slack_enabled():
        slack_notify(
            f":rocket: Chest classifier training started\n"
            f"  - data_csv: `{getattr(config, 'data_csv', None)}`\n"
            f"  - device: {config.device}\n"
            f"  - phase1: {config.phase1_epochs} epochs (batch {config.phase1_batch_size})\n"
            f"  - phase2: {config.phase2_epochs} epochs (batch {config.phase2_batch_size})\n"
            f"  - output: `{config.output_parent_dir}`",
            mention=False,
        )
    
    # Save configuration
    save_config(config, os.path.join(config.log_dir, 'config.json'))
    
    # Use device from config (e.g. cuda:1); fallback to get_device() if not set
    if getattr(config, 'device', None) and config.device:
        device = torch.device(config.device)
    else:
        device = get_device()
        config.device = str(device)
    
    logger.info(f"Using device: {device}")

    # Fine-tuning safety: require a pretrained checkpoint unless explicitly running eval-only.
    # (Encoder is always HF-pretrained; this enforces starting from a prior binary head checkpoint too.)
    if not (args.eval_only or args.test_only):
        if getattr(config, 'require_pretrained_checkpoint', False) and not getattr(args, 'allow_train_from_scratch', False):
            if not args.resume_from or not os.path.exists(args.resume_from):
                logger.error(
                    "Fine-tuning requires an existing --resume_from checkpoint "
                    "(config.require_pretrained_checkpoint=True). "
                    "Pass --allow_train_from_scratch to override."
                )
                sys.exit(1)
        if getattr(args, 'allow_train_from_scratch', False) and (not args.resume_from or not os.path.exists(args.resume_from)):
            logger.warning("--allow_train_from_scratch: training from scratch (no checkpoint loaded)")
            args.resume_from = None
    
    # Clear GPU cache if using CUDA
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info(f"GPU memory allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
        logger.info(f"GPU memory cached: {torch.cuda.memory_reserved()/1024**2:.2f} MB")
    
    # Create data loaders (phase 1: larger batch; phase 2: smaller batch; eval: use eval_batch_size)
    logger.info("Creating data loaders...")
    eval_mode = args.eval_only or args.test_only
    eval_batch_size = getattr(args, 'eval_batch_size', 16)
    try:
        if eval_mode:
            train_loader, val_loader, test_loader = create_data_loaders(config, batch_size=eval_batch_size)
            train_loader_p2 = val_loader_p2 = None
            logger.info(f"Data loaders created for evaluation (batch_size={eval_batch_size})")
        else:
            train_loader, val_loader, test_loader = create_data_loaders(
                config,
                batch_size=config.phase1_batch_size,
                val_batch_size=config.val_batch_size_phase1,
            )
            train_loader_p2, val_loader_p2, _ = create_data_loaders(
                config,
                batch_size=config.phase2_batch_size,
                val_batch_size=config.val_batch_size_phase2,
            )
            vb1 = config.val_batch_size_phase1 if config.val_batch_size_phase1 is not None else config.phase1_batch_size
            vb2 = config.val_batch_size_phase2 if config.val_batch_size_phase2 is not None else config.phase2_batch_size
            logger.info(
                f"Data loaders created (phase1 train batch={config.phase1_batch_size}, val/test batch={vb1}; "
                f"phase2 train batch={config.phase2_batch_size}, val/test batch={vb2})"
            )
        logger.info(f"Training samples: {len(train_loader.dataset)}")
        logger.info(f"Validation samples: {len(val_loader.dataset)}")
        logger.info(f"Test samples: {len(test_loader.dataset)}")
    except Exception as e:
        logger.error(f"Error creating data loaders: {e}")
        sys.exit(1)
    
    # Loss weights: BCE pos_weight for binary (num_classes=1), or class_weights for CE
    class_weights = None
    pos_weight = None
    try:
        if getattr(config, 'num_classes', 2) == 1:
            pos_weight = get_bce_pos_weight_from_dataset(train_loader.dataset).to(device)
            logger.info(f"BCE pos_weight (n_normal/n_abnormal): {pos_weight.item():.4f}")
        elif getattr(config, 'data_csv', None) and os.path.exists(config.data_csv):
            class_weights = get_class_weights_from_dataset(train_loader.dataset).to(device)
            logger.info(f"Class weights: {class_weights}")
        else:
            class_weights = get_class_weights(os.path.join(config.data_dir, 'train')).to(device)
            logger.info(f"Class weights: {class_weights}")
    except Exception as e:
        logger.warning(f"Could not compute loss weights: {e}")
    
    # Create model
    logger.info("Creating model...")
    try:
        model = create_model(config)
        logger.info("Model created successfully")
        
        # Print model summary
        print_model_summary(model)
        
    except Exception as e:
        logger.error(f"Error creating model: {e}")
        sys.exit(1)
    
    # Handle evaluation-only mode (validate checkpoint on val/test set, no training)
    if args.eval_only or args.test_only:
        if not args.resume_from or not os.path.exists(args.resume_from):
            logger.error("Must specify an existing --resume_from path for evaluation")
            sys.exit(1)
        
        results_base = os.path.join(config.output_parent_dir, 'results') if config.output_parent_dir else 'results'
        
        # Load checkpoint
        from utils import load_checkpoint
        checkpoint = load_checkpoint(args.resume_from, model, device=str(device))
        logger.info(f"Loaded checkpoint (epoch: {checkpoint.get('epoch', 'N/A')})")
        
        # Move model to device
        model = model.to(device)
        
        # Create evaluator
        evaluator = Evaluator(config)
        
        if args.eval_only:
            # Evaluate on validation set
            logger.info("Evaluating on validation set...")
            val_metrics = evaluator.evaluate_model(model, val_loader, device)
            evaluator.generate_evaluation_report(val_metrics, os.path.join(results_base, 'validation'))
        
        if args.test_only or args.eval_only:
            # Validate on test set
            logger.info("Evaluating on test set...")
            logger.info(f"Test dataset size: {len(test_loader.dataset)}")
            logger.info(f"Number of test batches: {len(test_loader)}")
            test_report_dir = getattr(args, 'test_report_dir', None) or os.path.join(results_base, 'test')
            try:
                test_metrics = evaluator.evaluate_model(model, test_loader, device)
                logger.info("Test evaluation completed successfully!")
                evaluator.generate_evaluation_report(test_metrics, test_report_dir)
                logger.info(f"Evaluation report saved to {test_report_dir}/")
            except RuntimeError as e:
                if "CUDA" in str(e):
                    logger.error(f"CUDA error during evaluation: {e}")
                    logger.info("Trying to clear GPU cache and retry...")
                    torch.cuda.empty_cache()
                    try:
                        test_metrics = evaluator.evaluate_model(model, test_loader, device)
                        evaluator.generate_evaluation_report(test_metrics, test_report_dir)
                    except Exception as e2:
                        logger.error(f"Evaluation failed even after retry: {e2}")
                        raise
                else:
                    raise
        
        logger.info("Evaluation completed!")
        return
    
    # Create trainer
    logger.info("Creating trainer...")
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        trainer = ChestClassifierTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            class_weights=class_weights,
            pos_weight=pos_weight,
            train_loader_phase2=train_loader_p2,
            val_loader_phase2=val_loader_p2,
        )
        logger.info("Trainer created successfully")
    except Exception as e:
        logger.error(f"Error creating trainer: {e}")
        sys.exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    
    # Start from phase 2 only, or optional resume
    start_phase = getattr(args, 'start_phase', 1)
    if start_phase == 2 and getattr(args, 'phase2_epochs', 0) <= 0:
        logger.warning(
            "--start_phase 2 with --phase2_epochs 0: Phase 2 will run zero epochs (no train/val in trainer). "
            "Set --phase2_epochs N (e.g. 30) to actually train, or use --start_phase 1 for frozen-encoder Phase 1."
        )
    if start_phase == 2:
        if not args.resume_from or not os.path.exists(args.resume_from):
            logger.error("--start_phase 2 requires an existing --resume_from checkpoint to load model weights")
            sys.exit(1)
        try:
            trainer.start_phase2_from_checkpoint(args.resume_from)
            logger.info("Starting Phase 2 directly (Phase 1 skipped)")
        except Exception as e:
            logger.error(f"Error loading checkpoint for Phase 2: {e}")
            sys.exit(1)
    else:
        if args.resume_from and not os.path.exists(args.resume_from):
            logger.warning(f"Resume path does not exist: {args.resume_from}, starting from scratch")
            args.resume_from = None
        if args.resume_from:
            logger.info(f"Resuming training from {args.resume_from}")
            try:
                resume_phase = trainer.resume_from_checkpoint(args.resume_from)
                trainer.resume_phase = resume_phase
                logger.info(f"Successfully resumed from checkpoint at phase {resume_phase}")
            except Exception as e:
                logger.error(f"Error resuming from checkpoint: {e}")
                logger.info("Starting training from scratch instead")
                if hasattr(trainer, 'resume_phase'):
                    delattr(trainer, 'resume_phase')
    
    # Start training
    logger.info("Starting training...")
    start_time = time.time()
    
    try:
        # Run complete training pipeline
        training_metrics = trainer.train()
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {format_time(training_time)}")
        logger.info(f"Training metrics: {training_metrics}")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        slack_notify(f":rotating_light: Training FAILED: `{e}`", mention=True)
        if config.use_wandb:
            wandb.finish()
        sys.exit(1)
    
    # Final evaluation on test set
    logger.info("Evaluating on test set...")
    try:
        evaluator = Evaluator(config)
        test_metrics = evaluator.evaluate_model(model, test_loader, device)
        
        # Generate comprehensive evaluation report
        evaluator.generate_evaluation_report(test_metrics, 'results/final_test')
        
        # Log final metrics
        basic_metrics = test_metrics['basic_metrics']
        logger.info("Final Test Results:")
        logger.info(f"Accuracy: {basic_metrics['accuracy']:.4f}")
        logger.info(f"Precision: {basic_metrics['precision']:.4f}")
        logger.info(f"Recall: {basic_metrics['recall']:.4f}")
        logger.info(f"F1 Score: {basic_metrics['f1']:.4f}")
        
        if 'auc' in test_metrics:
            logger.info(f"AUC: {test_metrics['auc']:.4f}")
        
        # Log to wandb if enabled
        if config.use_wandb:
            wandb.log({
                'final_test/accuracy': basic_metrics['accuracy'],
                'final_test/precision': basic_metrics['precision'],
                'final_test/recall': basic_metrics['recall'],
                'final_test/f1': basic_metrics['f1'],
                'final_test/auc': test_metrics.get('auc', 0.0)
            })
        
    except Exception as e:
        logger.error(f"Error during final evaluation: {e}")
    
    # Cleanup
    if config.use_wandb:
        wandb.finish()
    
    total_time = time.time() - start_time
    logger.info(f"Total execution time: {format_time(total_time)}")
    logger.info("Training pipeline completed successfully!")
    try:
        bm = test_metrics.get('basic_metrics', {})
        slack_notify(
            f":white_check_mark: Training complete in {format_time(total_time)}\n"
            f"  - Test Accuracy: {bm.get('accuracy', 0):.4f}\n"
            f"  - Test Precision: {bm.get('precision', 0):.4f}\n"
            f"  - Test Recall: {bm.get('recall', 0):.4f}\n"
            f"  - Test F1: {bm.get('f1', 0):.4f}\n"
            f"  - Test AUC: {test_metrics.get('auc', 0):.4f}",
            mention=True,
        )
    except Exception:
        slack_notify(f":white_check_mark: Training complete in {format_time(total_time)}", mention=True)

def _notify_sig_and_exit(signum: int, frame) -> None:
    """Best-effort Slack when SIGTERM arrives (SIGKILL cannot be caught)."""
    try:
        from slack_alerts import notify

        name = "SIGTERM"
        try:
            import signal as _sig

            name = _sig.Signals(signum).name
        except Exception:
            pass
        notify(
            f":octagonal_sign: Training received *{name}* — process will exit "
            f"(use shell wrapper to confirm exit code in Slack if killed without SIGTERM).",
            mention=True,
        )
    except Exception:
        pass
    import sys

    sys.exit(128 + signum)


if __name__ == '__main__':
    import signal

    # SIGKILL cannot be intercepted; train via train_chest_extended.sh for OOM/signal Slack.
    try:
        signal.signal(signal.SIGTERM, _notify_sig_and_exit)
    except (ValueError, OSError):
        pass

    try:
        main()
    except KeyboardInterrupt:
        try:
            from slack_alerts import notify as slack_notify_interrupt

            slack_notify_interrupt(
                ":warning: Training interrupted (`KeyboardInterrupt`).",
                mention=True,
            )
        except Exception:
            pass
        raise SystemExit(130)
