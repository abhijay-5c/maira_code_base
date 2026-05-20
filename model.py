import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

class ChestClassifier(nn.Module):
    """Binary chest X-ray classifier using RAD-DINO-MAIRA-2 encoder."""
    
    def __init__(self, 
                 model_name: str = "microsoft/rad-dino-maira-2",
                 num_classes: int = 2,
                 hidden_dim: int = 512,
                 dropout_rate: float = 0.1,
                 freeze_encoder: bool = False):
        """
        Args:
            model_name: HuggingFace model name for the encoder
            num_classes: Number of output classes
            hidden_dim: Hidden dimension for classifier head
            dropout_rate: Dropout rate
            freeze_encoder: Whether to freeze the encoder weights
        """
        super().__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        self.freeze_encoder = freeze_encoder
        
        # Load the RAD-DINO-MAIRA-2 model
        try:
            self.encoder = AutoModel.from_pretrained(model_name)
            logger.info(f"Successfully loaded {model_name}")
        except Exception as e:
            logger.error(f"Failed to load {model_name}: {e}")
            raise
        
        # Get encoder output dimension
        config = AutoConfig.from_pretrained(model_name)
        self.encoder_dim = config.hidden_size
        
        # Freeze encoder if specified
        if freeze_encoder:
            self.freeze_encoder_weights()
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # Initialize classifier weights
        self._init_classifier_weights()
    
    def _init_classifier_weights(self):
        """Initialize classifier weights using Xavier initialization."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def freeze_encoder_weights(self):
        """Freeze encoder weights for transfer learning."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.freeze_encoder = True
        logger.info("Encoder weights frozen")
    
    def unfreeze_encoder_weights(self):
        """Unfreeze encoder weights for fine-tuning."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        self.freeze_encoder = False
        logger.info("Encoder weights unfrozen")
    
    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            pixel_values: Input images [batch_size, channels, height, width]
            
        Returns:
            Dict containing logits and features
        """
        # Get encoder outputs
        encoder_outputs = self.encoder(pixel_values)
        
        # Use CLS token (first token) as feature representation
        # For DINO models, we typically use the pooled output
        if hasattr(encoder_outputs, 'pooler_output') and encoder_outputs.pooler_output is not None:
            features = encoder_outputs.pooler_output
        else:
            # Fallback to mean pooling of last hidden state
            features = encoder_outputs.last_hidden_state.mean(dim=1)
        
        # Classification
        logits = self.classifier(features)
        
        return {
            'logits': logits,
            'features': features
        }
    
    def get_encoder_parameters(self):
        """Get encoder parameters for separate optimization."""
        return self.encoder.parameters()
    
    def get_classifier_parameters(self):
        """Get classifier parameters for separate optimization."""
        return self.classifier.parameters()
    
    def get_trainable_parameters(self):
        """Get all trainable parameters."""
        return filter(lambda p: p.requires_grad, self.parameters())

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance."""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class BinaryFocalLossWithLogits(nn.Module):
    """
    Binary focal loss operating on logits.
    Returns per-sample loss when reduction='none' (shape [B]).
    """

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = "mean",
                 pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # inputs: [B, 1] logits (or [B])
        # targets: [B, 1] float in {0,1} (or [B])
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        bce = F.binary_cross_entropy_with_logits(
            inputs,
            targets,
            reduction="none",
            pos_weight=self.pos_weight,
        )
        p = torch.sigmoid(inputs)
        p_t = p * targets + (1.0 - p) * (1.0 - targets)
        loss = self.alpha * (1.0 - p_t) ** self.gamma * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

class LabelSmoothingCrossEntropy(nn.Module):
    """Label smoothing cross entropy loss."""
    
    def __init__(self, smoothing: float = 0.1, reduction: str = 'mean'):
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(inputs, dim=-1)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.size(-1)).float()
        
        # Apply label smoothing
        targets_smooth = targets_one_hot * (1 - self.smoothing) + self.smoothing / inputs.size(-1)
        
        loss = -torch.sum(targets_smooth * log_probs, dim=-1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

def create_model(config) -> ChestClassifier:
    """Create and return the chest classifier model."""
    model = ChestClassifier(
        model_name=config.model_name,
        num_classes=config.num_classes,
        hidden_dim=config.classifier_hidden_dim,
        dropout_rate=config.dropout_rate,
        freeze_encoder=True  # Start with frozen encoder
    )
    
    return model

def get_loss_function(config, class_weights: Optional[torch.Tensor] = None,
                      pos_weight: Optional[torch.Tensor] = None) -> nn.Module:
    """Get the appropriate loss function. For binary single-output (num_classes=1) uses weighted BCE."""
    per_sample = bool(getattr(config, 'use_pathology_sample_weights', False))
    reduction = "none" if per_sample else "mean"

    if getattr(config, 'num_classes', 2) == 1:
        # Binary: single logit, sigmoid > 0.5 = abnormal.
        if getattr(config, 'use_focal_loss', False):
            return BinaryFocalLossWithLogits(
                alpha=float(getattr(config, 'focal_alpha', 1.0)),
                gamma=float(getattr(config, 'focal_gamma', 2.0)),
                reduction=reduction,
                pos_weight=pos_weight,
            )
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction=reduction)

    # 2-class (or multi-class)
    if getattr(config, 'use_focal_loss', False):
        return FocalLoss(
            alpha=float(getattr(config, 'focal_alpha', 1.0)),
            gamma=float(getattr(config, 'focal_gamma', 2.0)),
            reduction=reduction,
        )

    if config.label_smoothing > 0:
        return LabelSmoothingCrossEntropy(smoothing=config.label_smoothing, reduction=reduction)

    return nn.CrossEntropyLoss(weight=class_weights, reduction=reduction)