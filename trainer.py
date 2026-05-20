import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from transformers import get_cosine_schedule_with_warmup
import numpy as np
from typing import Dict, Optional, Tuple
import logging
from tqdm import tqdm
import wandb

from model import ChestClassifier, get_loss_function
from evaluator import Evaluator
from utils import AverageMeter, save_checkpoint, load_checkpoint
from slack_alerts import notify as slack_notify, notify_metrics as slack_notify_metrics

logger = logging.getLogger(__name__)

class ChestClassifierTrainer:
    """Trainer for chest X-ray classification with phased training approach."""
    
    def __init__(self, 
                 model: ChestClassifier,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 config,
                 class_weights: Optional[torch.Tensor] = None,
                 pos_weight: Optional[torch.Tensor] = None,
                 train_loader_phase2: Optional[DataLoader] = None,
                 val_loader_phase2: Optional[DataLoader] = None):
        """
        Args:
            model: The chest classifier model
            train_loader: Training data loader (phase 1, larger batch)
            val_loader: Validation data loader (phase 1)
            config: Training configuration
            class_weights: Class weights for CrossEntropy (imbalanced)
            pos_weight: For binary single-output BCE: weight for positive (abnormal) class
            train_loader_phase2: Optional loader for phase 2 (smaller batch)
            val_loader_phase2: Optional validation loader for phase 2
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.train_loader_phase2 = train_loader_phase2
        self.val_loader_phase2 = val_loader_phase2
        self.config = config
        self.device = torch.device(config.device)
        self.binary_bce = getattr(config, 'num_classes', 2) == 1
        
        # Move model to device
        self.model.to(self.device)
        
        # Loss function (BCE with pos_weight when num_classes=1)
        self.criterion = get_loss_function(config, class_weights, pos_weight=pos_weight)
        self.criterion = self.criterion.to(self.device)
        
        # Mixed precision training
        self.scaler = GradScaler('cuda') if config.mixed_precision else None
        
        # Evaluator
        self.evaluator = Evaluator(config)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0  # Track global training steps
        self.best_val_f1 = 0.0
        self.phase = 1  # Start with phase 1 (frozen encoder)
        self.use_sample_weighted_loss = bool(getattr(config, 'use_pathology_sample_weights', False))
        
        # Initialize optimizers and schedulers for both phases
        self._setup_phase1_optimizer()
        
        # Initialize wandb if enabled
        if config.use_wandb:
            self._init_wandb()
    
    def _init_wandb(self):
        """Initialize Weights & Biases logging."""
        wandb.init(
            project=self.config.project_name,
            config=self.config.__dict__,
            name=f"chest-classifier-{self.config.model_name.split('/')[-1]}"
        )
        # Only log gradients, not weights/parameters to save space and upload time
        wandb.watch(self.model, log="gradients")
    
    def _setup_phase1_optimizer(self):
        """Setup optimizer and scheduler for Phase 1 (frozen encoder)."""
        # Only optimize classifier parameters
        self.optimizer = optim.AdamW(
            self.model.get_classifier_parameters(),
            lr=self.config.phase1_learning_rate,
            weight_decay=self.config.phase1_weight_decay
        )
        
        # Calculate total steps for scheduler
        total_steps = len(self.train_loader) * self.config.phase1_epochs
        
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=total_steps
        )
    
    def _setup_phase2_optimizer(self):
        """Setup optimizer and scheduler for Phase 2 (unfrozen encoder)."""
        # Optimize all parameters with different learning rates
        param_groups = [
            {
                'params': self.model.get_encoder_parameters(),
                'lr': self.config.phase2_learning_rate * 0.1,  # Lower LR for encoder
                'weight_decay': self.config.phase2_weight_decay
            },
            {
                'params': self.model.get_classifier_parameters(),
                'lr': self.config.phase2_learning_rate,
                'weight_decay': self.config.phase2_weight_decay
            }
        ]
        
        self.optimizer = optim.AdamW(param_groups)
        
        # Calculate total steps for scheduler
        total_steps = len(self.train_loader) * self.config.phase2_epochs
        
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps // 2,  # Fewer warmup steps
            num_training_steps=total_steps
        )
    
    def _save_epoch_checkpoint(self, epoch: int, val_metrics: Dict[str, float], phase: int):
        """Save checkpoint for a specific epoch."""
        checkpoint_name = f'checkpoint_phase{phase}_epoch_{epoch:03d}.pth'
        checkpoint_path = os.path.join(self.config.checkpoint_dir, checkpoint_name)
        
        # Add phase information to metrics for checkpoint metadata
        checkpoint_metrics = val_metrics.copy()
        checkpoint_metrics['phase'] = phase
        
        save_checkpoint(
            self.model,
            self.optimizer,
            self.scheduler,
            epoch,
            checkpoint_metrics,
            checkpoint_path
        )
        logger.info(f"Saved epoch checkpoint: {checkpoint_name}")
    
    def train_phase1(self) -> Dict[str, float]:
        """Train Phase 1: Frozen encoder, train classifier only."""
        logger.info("Starting Phase 1: Training with frozen encoder")
        self.phase = 1
        slack_notify(f":snowflake: Phase 1 starting (frozen encoder, {self.config.phase1_epochs} epochs)", mention=False)
        
        # Ensure encoder is frozen
        self.model.freeze_encoder_weights()
        
        best_metrics = {}
        patience_counter = 0
        
        # Determine starting epoch (for resuming)
        start_epoch = self.current_epoch if hasattr(self, 'resume_phase') and self.resume_phase == 1 else 0
        
        for epoch in range(start_epoch, self.config.phase1_epochs):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self._train_epoch()
            
            # Validation
            val_metrics = self._validate_epoch()
            
            # Log metrics
            self._log_metrics(train_metrics, val_metrics, phase=1)
            
            # Save checkpoint for every epoch
            self._save_epoch_checkpoint(epoch, val_metrics, phase=1)
            
            # Save best model checkpoint
            current_f1 = val_metrics['f1']
            if current_f1 > self.best_val_f1:
                self.best_val_f1 = current_f1
                best_metrics = val_metrics.copy()
                patience_counter = 0
                
                if self.config.save_best_model:
                    # Add phase information to best model checkpoint
                    best_checkpoint_metrics = val_metrics.copy()
                    best_checkpoint_metrics['phase'] = 1
                    
                    save_checkpoint(
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        epoch,
                        best_checkpoint_metrics,
                        os.path.join(self.config.checkpoint_dir, 'best_phase1.pth')
                    )
                    logger.info(f"Saved best Phase 1 model at epoch {epoch} with F1: {current_f1:.4f}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        logger.info(f"Phase 1 completed. Best validation F1: {self.best_val_f1:.4f}")
        slack_notify(f":checkered_flag: Phase 1 completed. Best val F1: {self.best_val_f1:.4f}", mention=False)
        return best_metrics
    
    def train_phase2(self) -> Dict[str, float]:
        """Train Phase 2: Unfreeze encoder, fine-tune all parameters."""
        logger.info("Starting Phase 2: Fine-tuning with unfrozen encoder")
        self.phase = 2
        slack_notify(f":fire: Phase 2 starting (full fine-tune, {self.config.phase2_epochs} epochs)", mention=False)
        
        # Switch to phase 2 loaders (smaller batch size) if provided
        if self.train_loader_phase2 is not None and self.val_loader_phase2 is not None:
            self.train_loader = self.train_loader_phase2
            self.val_loader = self.val_loader_phase2
            logger.info(f"Using phase 2 batch size: {self.train_loader.batch_size}")
        
        # Unfreeze encoder
        self.model.unfreeze_encoder_weights()

        # Avoid wiping optimizer/scheduler if Phase 2 setup already ran (e.g. start_phase2_from_checkpoint
        # or resume_from_checkpoint with phase 2), which may have loaded optimizer_state_dict.
        if not getattr(self, "_phase2_optimizer_already_configured", False):
            self._setup_phase2_optimizer()
        else:
            logger.info(
                "Skipping Phase 2 optimizer re-init (already configured for resume / direct Phase 2 start)"
            )
            self._phase2_optimizer_already_configured = False
        
        # Load best checkpoint from phase 1 (unless resuming from phase 2)
        if not (hasattr(self, 'resume_phase') and self.resume_phase == 2):
            if os.path.exists(os.path.join(self.config.checkpoint_dir, 'best_phase1.pth')):
                checkpoint = load_checkpoint(
                    os.path.join(self.config.checkpoint_dir, 'best_phase1.pth'),
                    self.model,
                    self.optimizer,
                    self.scheduler
                )
                logger.info("Loaded best Phase 1 checkpoint")
        
        best_metrics = {}
        patience_counter = 0
        
        # Determine starting epoch (for resuming)
        start_epoch = self.current_epoch if hasattr(self, 'resume_phase') and self.resume_phase == 2 else 0
        
        for epoch in range(start_epoch, self.config.phase2_epochs):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self._train_epoch()
            
            # Validation
            val_metrics = self._validate_epoch()
            
            # Log metrics
            self._log_metrics(train_metrics, val_metrics, phase=2)
            
            # Save checkpoint for every epoch
            self._save_epoch_checkpoint(epoch, val_metrics, phase=2)
            
            # Save best model checkpoint
            current_f1 = val_metrics['f1']
            if current_f1 > self.best_val_f1:
                self.best_val_f1 = current_f1
                best_metrics = val_metrics.copy()
                patience_counter = 0
                
                if self.config.save_best_model:
                    # Add phase information to best model checkpoint
                    best_checkpoint_metrics = val_metrics.copy()
                    best_checkpoint_metrics['phase'] = 2
                    
                    save_checkpoint(
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        epoch,
                        best_checkpoint_metrics,
                        os.path.join(self.config.checkpoint_dir, 'best_model.pth')
                    )
                    logger.info(f"Saved best model at epoch {epoch} with F1: {current_f1:.4f}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        logger.info(f"Phase 2 completed. Best validation F1: {self.best_val_f1:.4f}")
        slack_notify(f":checkered_flag: Phase 2 completed. Best val F1: {self.best_val_f1:.4f}", mention=False)
        return best_metrics
    
    def _train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        loss_meter = AverageMeter()
        accuracy_meter = AverageMeter()
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Phase {self.phase} Epoch {self.current_epoch}"
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            pixel_values = batch['pixel_values'].to(self.device)
            labels = batch['labels'].to(self.device)
            sample_weight = batch.get('sample_weight', None)
            if sample_weight is not None:
                sample_weight = sample_weight.to(self.device).float().view(-1)
            if self.binary_bce:
                labels = labels.float().unsqueeze(1)  # [B, 1] for BCE
            
            # Forward pass
            if self.scaler:
                with autocast('cuda'):
                    outputs = self.model(pixel_values)
                    loss = self.criterion(outputs['logits'], labels)
            else:
                outputs = self.model(pixel_values)
                loss = self.criterion(outputs['logits'], labels)

            # Optional per-sample loss weighting (expects criterion reduction='none')
            if self.use_sample_weighted_loss and sample_weight is not None:
                # loss can be [B] (CE/Focal) or [B,1] (BCE); reduce to [B]
                if loss.dim() > 1:
                    loss_vec = loss.view(loss.size(0), -1).mean(dim=1)
                else:
                    loss_vec = loss.view(-1)
                loss = (loss_vec * sample_weight).mean()
            elif loss.numel() > 1:
                # If criterion returned per-sample losses but no weights were provided,
                # fall back to a simple mean so backward()/logging work.
                loss = loss.mean()
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip_max_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip_max_norm
                )
                self.optimizer.step()
            
            self.scheduler.step()
            
            # Update metrics
            batch_size = pixel_values.size(0)
            loss_meter.update(loss.item(), batch_size)
            
            # Predictions: sigmoid > 0.5 = abnormal (1) for binary BCE; else argmax
            if self.binary_bce:
                predicted = (torch.sigmoid(outputs['logits'].squeeze(-1)) > 0.5).long()
                labels_flat = labels.squeeze(1).long()
            else:
                _, predicted = torch.max(outputs['logits'], 1)
                labels_flat = labels
            accuracy = (predicted == labels_flat).float().mean()
            accuracy_meter.update(accuracy.item(), batch_size)
            
            # Log to wandb every log_interval steps
            if self.config.use_wandb and self.global_step % self.config.log_interval == 0:
                wandb.log({
                    f'phase_{self.phase}/train_loss_step': loss.item(),
                    f'phase_{self.phase}/train_accuracy_step': accuracy.item(),
                    f'phase_{self.phase}/learning_rate_step': self.optimizer.param_groups[0]['lr'],
                    f'phase_{self.phase}/train_loss_avg': loss_meter.avg,
                    f'phase_{self.phase}/train_accuracy_avg': accuracy_meter.avg,
                    'global_step': self.global_step,
                    'epoch': self.current_epoch,
                    'phase': self.phase
                })
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'acc': f'{accuracy_meter.avg:.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}',
                'step': self.global_step
            })
            
            self.global_step += 1
        
        return {
            'loss': loss_meter.avg,
            'accuracy': accuracy_meter.avg,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
    
    def _validate_epoch(self) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        loss_meter = AverageMeter()
        accuracy_meter = AverageMeter()
        precision_meter = AverageMeter()
        recall_meter = AverageMeter()
        f1_meter = AverageMeter()
        
        val_step = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                pixel_values = batch['pixel_values'].to(self.device)
                labels = batch['labels'].to(self.device)
                sample_weight = batch.get('sample_weight', None)
                if sample_weight is not None:
                    sample_weight = sample_weight.to(self.device).float().view(-1)
                if self.binary_bce:
                    labels_bce = labels.float().unsqueeze(1)
                else:
                    labels_bce = labels
                
                outputs = self.model(pixel_values)
                loss = self.criterion(outputs['logits'], labels_bce)

                if self.use_sample_weighted_loss and sample_weight is not None:
                    if loss.dim() > 1:
                        loss_vec = loss.view(loss.size(0), -1).mean(dim=1)
                    else:
                        loss_vec = loss.view(-1)
                    loss = (loss_vec * sample_weight).mean()
                elif loss.numel() > 1:
                    loss = loss.mean()
                
                # Update loss
                batch_size = pixel_values.size(0)
                loss_meter.update(loss.item(), batch_size)
                
                # Predictions: sigmoid > 0.5 = abnormal for binary BCE
                if self.binary_bce:
                    predicted = (torch.sigmoid(outputs['logits'].squeeze(-1)) > 0.5).long()
                else:
                    _, predicted = torch.max(outputs['logits'], 1)
                
                # Calculate batch-level metrics
                batch_accuracy = (predicted == labels).float().mean().item()
                accuracy_meter.update(batch_accuracy, batch_size)
                
                # Calculate precision, recall, F1 for this batch
                batch_labels = labels.cpu().numpy()
                batch_predictions = predicted.cpu().numpy()
                
                # Calculate metrics (handle edge cases where a class might not be present)
                try:
                    from sklearn.metrics import precision_score, recall_score, f1_score
                    
                    batch_precision = precision_score(batch_labels, batch_predictions, average='weighted', zero_division=0)
                    batch_recall = recall_score(batch_labels, batch_predictions, average='weighted', zero_division=0)
                    batch_f1 = f1_score(batch_labels, batch_predictions, average='weighted', zero_division=0)
                    
                    precision_meter.update(batch_precision, batch_size)
                    recall_meter.update(batch_recall, batch_size)
                    f1_meter.update(batch_f1, batch_size)
                    
                except:
                    # Fallback if sklearn metrics fail for this batch
                    batch_precision = batch_accuracy  # Use accuracy as fallback
                    batch_recall = batch_accuracy
                    batch_f1 = batch_accuracy
                    
                    precision_meter.update(batch_precision, batch_size)
                    recall_meter.update(batch_recall, batch_size)
                    f1_meter.update(batch_f1, batch_size)
                
                # Collect predictions and labels for final metrics
                all_predictions.extend(batch_predictions)
                all_labels.extend(batch_labels)
                
                # Log validation metrics every few steps
                if self.config.use_wandb and val_step % (self.config.log_interval // 4) == 0:
                    wandb.log({
                        f'phase_{self.phase}/val_loss_step': loss.item(),
                        f'phase_{self.phase}/val_accuracy_step': batch_accuracy,
                        f'phase_{self.phase}/val_precision_step': batch_precision,
                        f'phase_{self.phase}/val_recall_step': batch_recall,
                        f'phase_{self.phase}/val_f1_step': batch_f1,
                        f'phase_{self.phase}/val_loss_avg': loss_meter.avg,
                        f'phase_{self.phase}/val_accuracy_avg': accuracy_meter.avg,
                        f'phase_{self.phase}/val_precision_avg': precision_meter.avg,
                        f'phase_{self.phase}/val_recall_avg': recall_meter.avg,
                        f'phase_{self.phase}/val_f1_avg': f1_meter.avg,
                        'global_step': self.global_step,
                        'validation_step': val_step,
                        'epoch': self.current_epoch,
                        'phase': self.phase
                    })
                
                val_step += 1
        
        # Calculate final metrics using evaluator
        metrics = self.evaluator.compute_metrics(
            np.array(all_predictions),
            np.array(all_labels)
        )
        metrics['loss'] = loss_meter.avg
        metrics['accuracy'] = accuracy_meter.avg
        
        # Also add the running average metrics for consistency
        metrics['precision_avg'] = precision_meter.avg
        metrics['recall_avg'] = recall_meter.avg
        metrics['f1_avg'] = f1_meter.avg
        
        return metrics
    
    def _log_metrics(self, train_metrics: Dict[str, float], 
                    val_metrics: Dict[str, float], phase: int):
        """Log metrics to console and wandb."""
        logger.info(
            f"Phase {phase} Epoch {self.current_epoch}: "
            f"Train Loss: {train_metrics['loss']:.4f}, "
            f"Train Acc: {train_metrics['accuracy']:.4f}, "
            f"Val Loss: {val_metrics['loss']:.4f}, "
            f"Val Acc: {val_metrics['accuracy']:.4f}, "
            f"Val Precision: {val_metrics['precision']:.4f}, "
            f"Val Recall: {val_metrics['recall']:.4f}, "
            f"Val F1: {val_metrics['f1']:.4f} "
            f"(Avg P: {val_metrics.get('precision_avg', 0):.4f}, "
            f"Avg R: {val_metrics.get('recall_avg', 0):.4f}, "
            f"Avg F1: {val_metrics.get('f1_avg', 0):.4f})"
        )
        
        if self.config.use_wandb:
            # Log epoch-level metrics
            epoch_metrics = {
                f'phase_{phase}/epoch_train_loss': train_metrics['loss'],
                f'phase_{phase}/epoch_train_accuracy': train_metrics['accuracy'],
                f'phase_{phase}/epoch_val_loss': val_metrics['loss'],
                f'phase_{phase}/epoch_val_accuracy': val_metrics['accuracy'],
                f'phase_{phase}/epoch_val_precision': val_metrics['precision'],
                f'phase_{phase}/epoch_val_recall': val_metrics['recall'],
                f'phase_{phase}/epoch_val_f1': val_metrics['f1'],
                f'phase_{phase}/epoch_learning_rate': train_metrics['learning_rate'],
                'epoch': self.current_epoch,
                'phase': phase,
                'global_step': self.global_step
            }
            
            # Add running average validation metrics
            if 'precision_avg' in val_metrics:
                epoch_metrics.update({
                    f'phase_{phase}/epoch_val_precision_avg': val_metrics['precision_avg'],
                    f'phase_{phase}/epoch_val_recall_avg': val_metrics['recall_avg'],
                    f'phase_{phase}/epoch_val_f1_avg': val_metrics['f1_avg']
                })
            
            # Add per-class metrics if available
            if 'precision_normal' in val_metrics:
                epoch_metrics.update({
                    f'phase_{phase}/epoch_precision_normal': val_metrics['precision_normal'],
                    f'phase_{phase}/epoch_precision_abnormal': val_metrics['precision_abnormal'],
                    f'phase_{phase}/epoch_recall_normal': val_metrics['recall_normal'],
                    f'phase_{phase}/epoch_recall_abnormal': val_metrics['recall_abnormal'],
                    f'phase_{phase}/epoch_f1_normal': val_metrics['f1_normal'],
                    f'phase_{phase}/epoch_f1_abnormal': val_metrics['f1_abnormal']
                })
            
            wandb.log(epoch_metrics)

        # Per-epoch Slack alert (compact summary)
        slack_notify(
            f":bar_chart: Phase {phase} epoch {self.current_epoch} done\n"
            f"  - train_loss: {train_metrics['loss']:.4f} | train_acc: {train_metrics['accuracy']:.4f}\n"
            f"  - val_loss: {val_metrics['loss']:.4f} | val_acc: {val_metrics['accuracy']:.4f} | val_f1: {val_metrics['f1']:.4f}\n"
            f"  - val_precision: {val_metrics['precision']:.4f} | val_recall: {val_metrics['recall']:.4f}",
            mention=False,
        )
    
    def train(self) -> Dict[str, float]:
        """Run complete training pipeline with both phases."""
        logger.info("Starting complete training pipeline")
        
        # Check if we should resume from a specific phase
        if hasattr(self, 'resume_phase'):
            if self.resume_phase == 2:
                logger.info("Skipping Phase 1 - resuming from Phase 2")
                # Skip phase 1 and go directly to phase 2
                phase2_metrics = self.train_phase2()
                return {
                    'phase1_best_f1': 0.0,
                    'phase2_best_f1': phase2_metrics.get('f1', 0.0),
                    'final_best_f1': self.best_val_f1
                }
            else:
                # Resume from phase 1
                phase1_metrics = self.train_phase1()
                phase2_metrics = self.train_phase2()
        else:
            # Normal training
            # Phase 1: Frozen encoder
            phase1_metrics = self.train_phase1()

            # Phase 2 is optional (set phase2_epochs=0 to skip for "phase1-only" fine-tuning)
            if getattr(self.config, 'phase2_epochs', 0) and self.config.phase2_epochs > 0:
                phase2_metrics = self.train_phase2()
            else:
                logger.info("Skipping Phase 2 (config.phase2_epochs <= 0)")
                phase2_metrics = {}
        
        # Final evaluation
        final_metrics = {
            'phase1_best_f1': phase1_metrics.get('f1', 0.0),
            'phase2_best_f1': phase2_metrics.get('f1', 0.0),
            'final_best_f1': self.best_val_f1
        }
        
        logger.info("Training completed successfully!")
        return final_metrics 

    def start_phase2_from_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint and start directly in Phase 2 (skip Phase 1).

        If the checkpoint records an ``epoch`` (e.g. ``checkpoint_phase2_epoch_034.pth``),
        training resumes at the *next* epoch, matching ``resume_from_checkpoint``.
        Checkpoints without ``epoch`` (e.g. bare ``best_model.pth``) start at Phase 2 epoch 0.
        ``best_phase1`` in the path always starts Phase 2 at epoch 0 (same as resume helper).
        """
        logger.info(f"Starting Phase 2 directly from checkpoint: {checkpoint_path}")
        checkpoint = load_checkpoint(checkpoint_path, self.model, device=str(self.device))
        self.phase = 2
        if self.train_loader_phase2 is not None and self.val_loader_phase2 is not None:
            self.train_loader = self.train_loader_phase2
            self.val_loader = self.val_loader_phase2
            logger.info(f"Using phase 2 batch size: {self.train_loader.batch_size}")
        self.model.unfreeze_encoder_weights()
        self._setup_phase2_optimizer()

        ntrain = len(self.train_loader)
        phase1_steps = self.config.phase1_epochs * ntrain

        if 'best_phase1' in checkpoint_path.lower():
            self.current_epoch = 0
            self.global_step = phase1_steps
            logger.info("best_phase1 checkpoint: starting Phase 2 from epoch 0")
        elif 'epoch' in checkpoint:
            ckpt_epoch = int(checkpoint['epoch'])
            self.current_epoch = ckpt_epoch + 1
            completed_phase2_epochs = ckpt_epoch + 1
            self.global_step = phase1_steps + completed_phase2_epochs * ntrain
            logger.info(
                f"Resuming Phase 2 at epoch {self.current_epoch} "
                f"(checkpoint was saved at end of epoch {ckpt_epoch})"
            )
            if 'optimizer_state_dict' in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    logger.info("Loaded optimizer state from Phase 2 checkpoint")
                except Exception as e:
                    logger.warning(f"Could not load optimizer state: {e}")
        else:
            self.current_epoch = 0
            self.global_step = phase1_steps
            logger.info("Checkpoint has no 'epoch' key; starting Phase 2 from epoch 0")

        self.resume_phase = 2
        if isinstance(checkpoint.get('metrics'), dict) and 'f1' in checkpoint['metrics']:
            self.best_val_f1 = checkpoint['metrics']['f1']
            logger.info(f"Restored best F1 from checkpoint: {self.best_val_f1:.4f}")

        logger.info(
            "Phase 2 ready (scheduler not restored; matches resume_from_checkpoint phase-2 behavior)"
        )
        # train_phase2() must not call _setup_phase2_optimizer() again or it drops loaded optimizer state.
        self._phase2_optimizer_already_configured = True

    def resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from a checkpoint."""
        logger.info(f"Resuming training from checkpoint: {checkpoint_path}")
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        # Load checkpoint (can be slow for large files)
        logger.info("Loading checkpoint file...")
        checkpoint = load_checkpoint(checkpoint_path, self.model, device=str(self.device))
        logger.info("Checkpoint loaded, setting up phase and optimizer...")
        
        # Detect phase: filename wins for "best_phase1" (user wants to start Phase 2)
        phase_to_resume = 1  # Default to phase 1
        
        if 'best_phase1' in checkpoint_path.lower():
            # Filename best_phase1 = "Phase 1 done, start Phase 2" (overrides metadata)
            phase_to_resume = 2
            logger.info(f"Detected best_phase1 in path - starting Phase 2 (Phase 1 complete)")
        elif 'best_model' in checkpoint_path.lower():
            phase_to_resume = 2
            logger.info(f"Detected best model (phase 2) from checkpoint filename")
        elif 'phase2' in checkpoint_path.lower():
            phase_to_resume = 2
            logger.info(f"Detected phase 2 from checkpoint filename")
        elif 'phase1' in checkpoint_path.lower():
            phase_to_resume = 1
            logger.info(f"Detected phase 1 from checkpoint filename")
        else:
            # Fallback: phase in checkpoint metadata (top-level or inside metrics)
            phase_to_resume = checkpoint.get('phase')
            if phase_to_resume is None and isinstance(checkpoint.get('metrics'), dict):
                phase_to_resume = checkpoint['metrics'].get('phase')
            if phase_to_resume is not None:
                logger.info(f"Found phase {phase_to_resume} in checkpoint metadata")
            else:
                phase_to_resume = 1
        
        # Resume from detected phase
        if phase_to_resume == 1:
            logger.info("Resuming from Phase 1 (frozen encoder)")
            self.phase = 1
            self.model.freeze_encoder_weights()
            self._setup_phase1_optimizer()
        else:
            logger.info("Resuming from Phase 2 (unfrozen encoder)")
            self.phase = 2
            self.model.unfreeze_encoder_weights()
            self._setup_phase2_optimizer()
            # train_phase2() must not re-run _setup_phase2_optimizer() or optimizer state load is lost.
            self._phase2_optimizer_already_configured = True
        
        # Load optimizer and scheduler states if available
        if 'optimizer_state_dict' in checkpoint:
            try:
                # Don't try to load optimizer state when transitioning from Phase 1 to Phase 2
                # since they have different parameter group structures
                if 'best_phase1' in checkpoint_path.lower() and phase_to_resume == 2:
                    logger.info("Skipping optimizer state loading - transitioning from Phase 1 to Phase 2")
                else:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    logger.info("Loaded optimizer state")
            except Exception as e:
                logger.warning(f"Could not load optimizer state: {e}")
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            try:
                # Phase 2 scheduler has 2 param groups; phase 1 checkpoint has 1. Loading causes zip() mismatch.
                # Skip scheduler load whenever resuming into phase 2.
                if phase_to_resume == 2:
                    logger.info("Skipping scheduler state loading - phase 2 uses fresh scheduler (different structure)")
                else:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    logger.info("Loaded scheduler state")
            except Exception as e:
                logger.warning(f"Could not load scheduler state: {e}")
        
        # Restore training state (resume from *next* epoch so we don't re-run and overwrite)
        if 'epoch' in checkpoint:
            # For best_phase1, we start from epoch 0 of phase 2
            if 'best_phase1' in checkpoint_path.lower():
                self.current_epoch = 0
                logger.info(f"Starting Phase 2 from epoch 0 (Phase 1 complete)")
            else:
                # Start from next epoch so we don't overwrite the checkpoint we just loaded
                self.current_epoch = checkpoint['epoch'] + 1
                logger.info(f"Resuming from epoch {self.current_epoch} (checkpoint was epoch {checkpoint['epoch']})")
        
        if 'metrics' in checkpoint and 'f1' in checkpoint['metrics']:
            self.best_val_f1 = checkpoint['metrics']['f1']
            logger.info(f"Resuming with best F1: {self.best_val_f1:.4f}")
        
        # Calculate global step based on epoch and phase (current_epoch is already next epoch to run)
        if phase_to_resume == 1:
            self.global_step = self.current_epoch * len(self.train_loader)
        else:
            # If resuming from phase 2, add phase 1 steps
            if 'best_phase1' in checkpoint_path.lower():
                # Phase 1 is complete, starting Phase 2 from epoch 0
                self.global_step = self.config.phase1_epochs * len(self.train_loader)
            else:
                # Continuing Phase 2: steps = phase1_steps + (epochs completed in phase2) * steps_per_epoch
                completed_phase2_epochs = checkpoint.get('epoch', 0) + 1  # checkpoint was end of this epoch
                self.global_step = (self.config.phase1_epochs * len(self.train_loader) +
                                   completed_phase2_epochs * len(self.train_loader))
        
        logger.info(f"Resuming training: Phase {phase_to_resume}, Epoch {self.current_epoch}, Global Step {self.global_step}")
        
        return phase_to_resume 