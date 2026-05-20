import os
import torch
import numpy as np
import random
import logging
from typing import Dict, Any, Optional
import json
from datetime import datetime

class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all statistics."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        """Update the meter with a new value."""
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_checkpoint(model: torch.nn.Module, 
                   optimizer: torch.optim.Optimizer,
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
                   epoch: int,
                   metrics: Dict[str, float],
                   filepath: str):
    """
    Save model checkpoint with full training state.
    
    Args:
        model: The model to save
        optimizer: The optimizer state
        scheduler: The learning rate scheduler
        epoch: Current epoch
        metrics: Dictionary of metrics
        filepath: Path to save the checkpoint
    
    Note:
        This saves more than just model weights - it includes optimizer state,
        scheduler state, and metrics. When loading, use weights_only=False.
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'timestamp': datetime.now().isoformat()
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    torch.save(checkpoint, filepath)
    logging.info(f"Checkpoint saved to {filepath}")

def load_checkpoint(filepath: str,
                   model: torch.nn.Module,
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                   device: str = 'cuda') -> Dict[str, Any]:
    """
    Load model checkpoint. Supports full checkpoints (model + optimizer + scheduler)
    or model-only checkpoints (e.g. state_dict only). If optimizer/scheduler state
    is present in the checkpoint and passed in, they are loaded; otherwise only
    model weights are loaded and training continues with fresh optimizer/scheduler.
    
    Args:
        filepath: Path to the checkpoint file
        model: The model to load weights into
        optimizer: The optimizer to load state into (optional)
        scheduler: The scheduler to load state into (optional)
        device: Device to load the model on
        
    Returns:
        Dictionary containing checkpoint information
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found at {filepath}")
    
    # Load checkpoint with weights_only=False to allow loading optimizer/scheduler states
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)

    # Determine model state_dict format.
    # Supported checkpoint formats:
    # - Full training checkpoint dict: {'model_state_dict': ..., 'optimizer_state_dict': ...}
    # - Wrapped model-only checkpoint dict: {'state_dict': ...} or {'model': ...} etc.
    # - Raw state_dict (OrderedDict[str, Tensor]) saved directly via torch.save(model.state_dict()).
    state_dict = None

    if isinstance(checkpoint, dict):
        # Standard keys first
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        # Common alternate keys
        elif 'model' in checkpoint and isinstance(checkpoint['model'], dict):
            state_dict = checkpoint['model']
        elif 'model_state' in checkpoint and isinstance(checkpoint['model_state'], dict):
            state_dict = checkpoint['model_state']
        elif 'net' in checkpoint and isinstance(checkpoint['net'], dict):
            state_dict = checkpoint['net']
        else:
            # Heuristic: if it "looks like" a state_dict (param_name -> Tensor), accept it.
            # We can't rely on exact tensor types across torch versions, so we check by key shape.
            # Typical state_dict keys contain '.' and match model.named_parameters()/buffers().
            keys = list(checkpoint.keys())
            if keys and any('.' in str(k) for k in keys):
                state_dict = checkpoint

    if state_dict is None:
        raise KeyError(
            "Unrecognized checkpoint format. Expected a dict with one of keys "
            "['model_state_dict', 'state_dict', 'model', 'model_state', 'net'] "
            "or a raw state_dict mapping parameter names to tensors."
        )
    
    model.load_state_dict(state_dict, strict=True)
    logging.info(f"Loaded model weights from {filepath}")
    
    # Load optimizer state only if present in checkpoint and optimizer was passed
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logging.info("Loaded optimizer state from checkpoint")
        except Exception as e:
            logging.warning(f"Could not load optimizer state: {e}")
    elif optimizer is not None and 'optimizer_state_dict' not in checkpoint:
        logging.info("No optimizer state in checkpoint; continuing with fresh optimizer")
    
    # Load scheduler state only if present in checkpoint and scheduler was passed
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            logging.info("Loaded scheduler state from checkpoint")
        except Exception as e:
            logging.warning(f"Could not load scheduler state: {e}")
    elif scheduler is not None and 'scheduler_state_dict' not in checkpoint:
        logging.info("No scheduler state in checkpoint; continuing with fresh scheduler")
    
    return checkpoint

def setup_logging(log_dir: str, log_level: str = 'INFO'):
    """
    Setup logging configuration.
    
    Args:
        log_dir: Directory to save log files
        log_level: Logging level
    """
    # Create log directory
    os.makedirs(log_dir, exist_ok=True)
    
    # Create log filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'training_{timestamp}.log')
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return log_file

def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count the number of parameters in the model.
    
    Args:
        model: The model to count parameters for
        
    Returns:
        Dictionary containing parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'frozen_parameters': frozen_params
    }

def save_config(config, filepath: str):
    """
    Save configuration to JSON file.
    
    Args:
        config: Configuration object
        filepath: Path to save the configuration
    """
    # Convert config to dictionary
    if hasattr(config, '__dict__'):
        config_dict = config.__dict__
    else:
        config_dict = config
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Save to JSON
    with open(filepath, 'w') as f:
        json.dump(config_dict, f, indent=2, default=str)
    
    logging.info(f"Configuration saved to {filepath}")

def load_config(filepath: str) -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        filepath: Path to the configuration file
        
    Returns:
        Configuration dictionary
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Configuration file not found at {filepath}")
    
    with open(filepath, 'r') as f:
        config_dict = json.load(f)
    
    logging.info(f"Configuration loaded from {filepath}")
    return config_dict

def get_device() -> torch.device:
    """
    Get the best available device.
    
    Returns:
        torch.device: The best available device
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        logging.info(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        logging.info("Using CPU")
    
    return device

def format_time(seconds: float) -> str:
    """
    Format time in seconds to human readable format.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"

def create_directory_structure(base_dir: str, data_dirs: bool = True):
    """
    Create directory structure for the project.
    
    Args:
        base_dir: Base directory path
        data_dirs: If False, only create checkpoints, logs, results, plots (e.g. when using CSV with full paths).
    """
    if data_dirs:
        directories = [
            'data/train/normal',
            'data/train/abnormal',
            'data/val/normal',
            'data/val/abnormal',
            'data/test/normal',
            'data/test/abnormal',
            'checkpoints',
            'logs',
            'results',
            'plots'
        ]
    else:
        directories = ['checkpoints', 'logs', 'results', 'plots']
    
    for directory in directories:
        dir_path = os.path.join(base_dir, directory)
        os.makedirs(dir_path, exist_ok=True)
        logging.info(f"Created directory: {dir_path}")

def print_model_summary(model: torch.nn.Module, input_size: tuple = (1, 3, 224, 224)):
    """
    Print a summary of the model architecture.
    
    Args:
        model: The model to summarize
        input_size: Input tensor size
    """
    param_counts = count_parameters(model)
    
    print("=" * 70)
    print("MODEL SUMMARY")
    print("=" * 70)
    print(f"Total Parameters: {param_counts['total_parameters']:,}")
    print(f"Trainable Parameters: {param_counts['trainable_parameters']:,}")
    print(f"Frozen Parameters: {param_counts['frozen_parameters']:,}")
    print("=" * 70)
    
    # Print model architecture
    print("\nModel Architecture:")
    print(model)
    
    # Calculate model size
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    print(f"\nModel Size: {size_all_mb:.2f} MB")
    print("=" * 70)

class EarlyStopping:
    """Early stopping utility class."""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = 'min'):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
            mode: 'min' for metrics that should decrease, 'max' for metrics that should increase
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'min':
            self.monitor_op = lambda current, best: current < best - min_delta
        else:
            self.monitor_op = lambda current, best: current > best + min_delta
    
    def __call__(self, score: float) -> bool:
        """
        Check if training should be stopped.
        
        Args:
            score: Current metric score
            
        Returns:
            True if training should be stopped
        """
        if self.best_score is None:
            self.best_score = score
        elif self.monitor_op(score, self.best_score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            self.early_stop = True
            
        return self.early_stop 