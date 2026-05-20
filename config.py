import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class Config:
    # Model Configuration
    model_name: str = "microsoft/rad-dino-maira-2"
    # Classification head outputs:
    # - 1: single logit (BCEWithLogitsLoss; sigmoid > 0.5 = abnormal)
    # - 2: two logits (CrossEntropyLoss; argmax)
    num_classes: int = 1
    classifier_hidden_dim: int = 512
    dropout_rate: float = 0.1

    # Task / anatomy configuration
    anatomy: str = "other"  # "chest" => default num_classes=2; others => default num_classes=1
    
    # Data Configuration
    data_dir: str = "data"
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    image_size: int = 518  # Match MAIRA-2 processor output side; square after letterbox (before HF normalize/resize)
    # "letterbox": scale uniformly so image fits in image_size×image_size, pad (aspect preserved).
    # "squash": independent H/W resize to image_size×image_size (legacy; distorts aspect ratio).
    resize_mode: str = "letterbox"
    batch_size: int = 32  # fallback when phase batch sizes not set
    phase1_batch_size: int = 64  # phase 1 (frozen encoder) can use larger batches
    phase2_batch_size: int = 64  # phase 2 (unfrozen); increase if GPU memory allows
    # If set, val/test loaders use this batch size (train keeps phase*_batch_size). Helps avoid OOM during validation.
    val_batch_size_phase1: Optional[int] = None
    val_batch_size_phase2: Optional[int] = None
    num_workers: int = 4
    
    # Training Configuration - Phase 1 (Frozen encoder)
    phase1_epochs: int = 5
    phase1_learning_rate: float = 1e-3
    phase1_weight_decay: float = 1e-4
    
    # Training Configuration - Phase 2 (Unfrozen encoder) 
    phase2_epochs: int = 40
    phase2_learning_rate: float = 1e-5  # Lower LR for fine-tuning
    phase2_weight_decay: float = 1e-5
    
    # Optimization
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    warmup_steps: int = 500
    gradient_clip_max_norm: float = 1.0
    
    # Regularization
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0

    # Loss options
    use_focal_loss: bool = False
    focal_alpha: float = 1.0
    focal_gamma: float = 2.0
    
    # Logging and Checkpointing
    log_interval: int = 100
    save_interval: int = 1000
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    use_wandb: bool = True
    project_name: str = "chest-classifier"
    
    # Hardware
    device: str = "cuda:1"
    mixed_precision: bool = True
    
    # Evaluation
    save_best_model: bool = True
    early_stopping_patience: int = 5
    
    # Paths
    train_csv: Optional[str] = None
    val_csv: Optional[str] = None
    test_csv: Optional[str] = None
    # Single CSV with file_path, split, label (train/val/test); overrides train/val/test_csv when set
    data_csv: Optional[str] = None
    # Parent output path (checkpoints, logs, results under this directory)
    output_parent_dir: Optional[str] = None

    # Sampling / weighting (optional)
    use_weighted_sampler: bool = False
    weighted_sampler_replacement: bool = True
    # If None, defaults to len(train_dataset) when sampler is enabled.
    weighted_sampler_num_samples: Optional[int] = None
    # When True and pathology columns exist, compute per-sample weights and also
    # expose them to the trainer for per-sample loss weighting.
    use_pathology_sample_weights: bool = False
    # Module path to import weight config from (e.g. "chest_pathology_weights").
    pathology_weight_config_module: str = "chest_pathology_weights"
    # Whether to take max pathology multiplier (True) vs product (False).
    pathology_weight_max_pool: bool = True
    # If True, require --resume_from checkpoint for training (fine-tuning always from checkpoint).
    require_pretrained_checkpoint: bool = True

    def __post_init__(self):
        # When output_parent_dir is set, checkpoint_dir and log_dir are under it
        if self.output_parent_dir:
            self.checkpoint_dir = os.path.join(self.output_parent_dir, 'checkpoints')
            self.log_dir = os.path.join(self.output_parent_dir, 'logs')
        # Create directories if they don't exist
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True) 