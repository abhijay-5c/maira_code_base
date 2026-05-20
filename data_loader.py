import os
import random
import logging
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data import WeightedRandomSampler

logger = logging.getLogger(__name__)
from torchvision import transforms
import albumentations as A
from transformers import AutoImageProcessor
from typing import Tuple, Optional, Dict
import cv2
import importlib


def _safe_float(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _string_token_multiplier(series: pd.Series, token_weight: Dict[str, float]) -> np.ndarray:
    """
    Per-row multipliers from pipe-delimited tags (e.g. 'Grade 1|Mild').
    Keys in token_weight are matched case-insensitively; also tries substring
    match when no exact token hit (handles minor spacing variants).
    """
    tw = {str(k).lower().strip(): float(v) for k, v in token_weight.items()}
    out = np.ones(len(series), dtype=np.float32)
    for i in range(len(series)):
        raw = series.iloc[i]
        if pd.isna(raw):
            continue
        s = str(raw).strip()
        if not s or s.lower() == "nan":
            continue
        parts = [p.strip().lower() for p in s.split("|") if p.strip()]
        best = 1.0
        for part in parts:
            if part in tw:
                best = max(best, tw[part])
                continue
            for k, w in tw.items():
                if k in part or part in k:
                    best = max(best, w)
        out[i] = best
    return out


def load_pathology_weight_config(module_name: str):
    """
    Import pathology weights config module. Expected to provide one of:
      - default_pathology_weight_config()
      - default_knee_pathology_weight_config()
      - default_chest_pathology_weight_config()

    Return value must have:
      - abnormal_base_weight: float
      - pathology_weights: Dict[str, float]
      - pathology_columns: optional Iterable[str]
    """
    mod = importlib.import_module(module_name)
    for fn_name in (
        "default_pathology_weight_config",
        "default_knee_pathology_weight_config",
        "default_chest_pathology_weight_config",
    ):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            return fn()
    raise ImportError(
        f"Module '{module_name}' must expose default_pathology_weight_config(), "
        "default_knee_pathology_weight_config(), or default_chest_pathology_weight_config()."
    )


def compute_sample_weights_from_pathologies(
    df: pd.DataFrame,
    label_col: str,
    cfg,
    max_pool: bool = True,
) -> np.ndarray:
    """
    Compute per-row sample weights.
    - Normal (label==0): weight=1.0
    - Abnormal (label==1): weight=abnormal_base_weight * pathology_multiplier

    pathology_multiplier is either:
    - max() of matched pathology weights (default; stable)
    - product() of matched pathology weights (can explode; use carefully)
    """
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in DataFrame.")

    abnormal_base = _safe_float(getattr(cfg, "abnormal_base_weight", 1.0), 1.0)
    pathology_weights: Dict[str, float] = getattr(cfg, "pathology_weights", {}) or {}
    token_map: Dict[str, Dict[str, float]] = getattr(cfg, "pathology_string_token_weights", None) or {}
    pathology_cols = getattr(cfg, "pathology_columns", None)
    if pathology_cols:
        pathology_cols = [c for c in pathology_cols if c in df.columns]
    else:
        pathology_cols = sorted(
            {
                *[c for c in pathology_weights.keys() if c in df.columns],
                *[c for c in token_map.keys() if c in df.columns],
            }
        )

    labels = df[label_col].astype(int).values
    weights = np.ones(len(df), dtype=np.float32)

    if len(pathology_cols) == 0 or (len(pathology_weights) == 0 and len(token_map) == 0):
        # No usable pathology columns; only abnormal_base applies
        weights[labels == 1] = abnormal_base
        return weights

    # Fast path: only consider abnormal rows
    abnormal_idx = np.where(labels == 1)[0]
    if len(abnormal_idx) == 0:
        return weights

    sub = df.iloc[abnormal_idx]

    if max_pool:
        mult = np.ones(len(sub), dtype=np.float32)
        for col in pathology_cols:
            if col in token_map:
                wvec = _string_token_multiplier(sub[col], token_map[col])
                mult = np.maximum(mult, wvec)
                continue
            w = _safe_float(pathology_weights.get(col, 1.0), 1.0)
            if w <= 1.0:
                continue
            col_series = sub[col].fillna(0)
            try:
                present = col_series.astype(int).values > 0
            except (ValueError, TypeError):
                present = (
                    col_series.astype(str).str.strip().ne("") & col_series.notna()
                ).values
            mult[present] = np.maximum(mult[present], w)
        weights[abnormal_idx] = abnormal_base * mult
    else:
        mult = np.ones(len(sub), dtype=np.float32)
        for col in pathology_cols:
            if col in token_map:
                wvec = _string_token_multiplier(sub[col], token_map[col])
                mult *= wvec
                continue
            w = _safe_float(pathology_weights.get(col, 1.0), 1.0)
            if w == 1.0:
                continue
            col_series = sub[col].fillna(0)
            try:
                present = col_series.astype(int).values > 0
            except (ValueError, TypeError):
                present = col_series.astype(str).str.strip().ne("") & col_series.notna()
                present = present.values
            mult[present] *= w
        weights[abnormal_idx] = abnormal_base * mult

    return weights

class ChestXrayDataset(Dataset):
    """Dataset class for chest X-ray images. Supports CSV with file_path/split/label or directory layout."""
    
    def __init__(self, 
                 data_dir: str,
                 csv_file: Optional[str] = None,
                 transform: Optional[A.Compose] = None,
                 image_processor: Optional[AutoImageProcessor] = None,
                 data: Optional[pd.DataFrame] = None,
                 split_filter: Optional[str] = None,
                 sample_weights: Optional[np.ndarray] = None):
        """
        Args:
            data_dir: Base directory for images (can be '' when using absolute file_path in CSV)
            csv_file: CSV file with image paths and labels (columns: file_path or image_path, label; optional split)
            transform: Albumentations transform pipeline
            image_processor: HuggingFace image processor
            data: Optional DataFrame to use directly (overrides csv_file when provided)
            split_filter: When using csv_file with a 'split' column, keep only rows where split == split_filter
        """
        self.data_dir = data_dir
        self.transform = transform
        self.image_processor = image_processor
        
        if data is not None:
            self.data = data.copy()
        elif csv_file and os.path.exists(csv_file):
            self.data = pd.read_csv(csv_file)
            if split_filter is not None and 'split' in self.data.columns:
                self.data = self.data[self.data['split'] == split_filter].reset_index(drop=True)
        else:
            self.data = self._load_from_directory()
        
        # Path column: file_path (e.g. filepath_labels_onehot.csv) or image_path
        self.path_column = 'file_path' if 'file_path' in self.data.columns else 'image_path'
        # Labels: numeric 0/1 or string normal/abnormal
        self.label_map = {'normal': 0, 'abnormal': 1}
        try:
            self.data['label'] = self.data['label'].astype(int)
            self._label_is_numeric = True
        except (ValueError, TypeError):
            self._label_is_numeric = False

        # Optional per-sample weights (for sampler and/or loss)
        if sample_weights is not None:
            if len(sample_weights) != len(self.data):
                raise ValueError("sample_weights length must match dataset length.")
            self.sample_weights = sample_weights.astype(np.float32)
        else:
            self.sample_weights = None
        
    def _load_from_directory(self) -> pd.DataFrame:
        """Load data from directory structure (normal/abnormal folders)."""
        data = []
        
        for label in ['normal', 'abnormal']:
            label_dir = os.path.join(self.data_dir, label)
            if os.path.exists(label_dir):
                for img_file in os.listdir(label_dir):
                    if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.dcm')):
                        data.append({
                            'image_path': os.path.join(label_dir, img_file),
                            'label': label
                        })
        
        return pd.DataFrame(data)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        last_error = None
        for _ in range(10):  # skip corrupt/missing images by retrying with another index
            try:
                row = self.data.iloc[idx]
                # Load image (file_path or image_path)
                image_path = row[self.path_column]
                if not os.path.isabs(image_path) and self.data_dir:
                    image_path = os.path.join(self.data_dir, image_path)
                image = self._load_image(image_path)
                break
            except (ValueError, OSError) as e:
                last_error = e
                logger.debug("Skipping corrupt/missing image: %s", getattr(e, "message", str(e)))
                idx = random.randint(0, len(self.data) - 1) if len(self.data) > 1 else 0
        else:
            raise last_error
        
        # Apply transformations
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        # Process with HuggingFace processor
        if self.image_processor:
            # Convert numpy array to PIL Image for consistent processing
            if isinstance(image, np.ndarray):
                # Ensure image is in the right format for PIL
                if image.dtype == np.float32:
                    image = (image * 255.0).astype(np.uint8)
                elif image.dtype != np.uint8:
                    image = image.astype(np.uint8)
                
                # Convert to PIL Image
                image = Image.fromarray(image)
            
            # Process with HuggingFace processor
            processed = self.image_processor(image, return_tensors="pt")
            pixel_values = processed['pixel_values'].squeeze(0)
        else:
            # Fallback: convert to tensor manually
            if isinstance(image, np.ndarray):
                if image.dtype == np.uint8:
                    image = image.astype(np.float32) / 255.0
                pixel_values = torch.tensor(image).permute(2, 0, 1)
            else:
                pixel_values = image
        
        # Get label (numeric or mapped)
        if self._label_is_numeric:
            label = int(row['label'])
        else:
            label = self.label_map.get(row['label'], self.label_map.get(str(row['label']).lower(), 0))
        
        return {
            'pixel_values': pixel_values,
            'labels': torch.tensor(label, dtype=torch.long),
            'file_path': image_path,
            **({'sample_weight': torch.tensor(float(self.sample_weights[idx]), dtype=torch.float32)}
               if self.sample_weights is not None else {}),
        }
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """Load and preprocess image."""
        if image_path.lower().endswith('.dcm'):
            # Handle DICOM files
            import pydicom
            ds = pydicom.dcmread(image_path)
            image = ds.pixel_array
            # Normalize DICOM image
            image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
        else:
            # Handle regular image files
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            raise ValueError(
                f"Failed to load image (missing or corrupt): {image_path}"
            )
        
        # Convert to 3-channel if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        return image

def collate_fn_with_paths(batch):
    """Collate that stacks tensors and keeps file_path as a list (default_collate would zip strings)."""
    pixel_values = torch.stack([b['pixel_values'] for b in batch])
    labels = torch.stack([b['labels'] for b in batch])
    out = {'pixel_values': pixel_values, 'labels': labels}
    if 'file_path' in batch[0]:
        out['file_path'] = [b['file_path'] for b in batch]
    if 'sample_weight' in batch[0]:
        out['sample_weight'] = torch.stack([b['sample_weight'] for b in batch])
    return out


def _square_preprocess_transforms(image_size: int, resize_mode: str = "letterbox"):
    """
    Build transforms that yield a square image of side image_size.

    letterbox (aspect-ratio preserving):
      Equivalent to scale s = min(T/h, T/w), resize to (round(h*s), round(w*s)),
      then pad with zeros to T×T (padding split evenly top/bottom and left/right).

    squash (legacy):
      A.Resize(T, T) — independent scaling per axis; distorts aspect ratio.
    """
    mode = (resize_mode or "letterbox").strip().lower()
    if mode == "letterbox":
        return [
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,  # Albumentations 2.x uses `fill`, not OpenCV-style `value`
            ),
        ]
    if mode == "squash":
        return [A.Resize(image_size, image_size)]
    raise ValueError(f"resize_mode must be 'letterbox' or 'squash', got {resize_mode!r}")


def get_transforms(
    image_size: int = 518,
    is_training: bool = True,
    resize_mode: str = "letterbox",
) -> A.Compose:
    """Get augmentation pipeline. First stages match resize_mode (letterbox or squash)."""
    pre = _square_preprocess_transforms(image_size, resize_mode)

    if is_training:
        return A.Compose(
            [
                *pre,
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, p=0.5),
                A.RandomBrightnessContrast(p=0.2),
                A.Affine(
                    translate_percent=(-0.05, 0.05),
                    scale=(0.9, 1.1),
                    rotate=(-15, 15),
                    p=0.5,
                ),
                # Disabled for subtle fracture sensitivity:
                # A.OneOf([
                #     A.GaussNoise(noise_scale_factor=0.1, p=0.5),
                #     A.GaussianBlur(blur_limit=3, p=0.5),
                # ], p=0.3),
                # Normalization / tensor conversion: HuggingFace image_processor in dataset
            ]
        )
    return A.Compose(pre)


def _resize_mode_from_config(config) -> str:
    return getattr(config, "resize_mode", "letterbox")

def create_data_loaders(
    config,
    batch_size: Optional[int] = None,
    val_batch_size: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test data loaders. When config.data_csv is set,
    uses that single CSV and filters by the 'split' column (train/val/test). Otherwise
    uses config.train_csv, config.val_csv, config.test_csv with config.data_dir.
    batch_size: if None, uses config.phase1_batch_size or config.batch_size (training loader).
    val_batch_size: if set, used for val and test loaders only; defaults to batch_size."""
    
    image_processor = AutoImageProcessor.from_pretrained(
        config.model_name, 
        use_fast=True
    )
    
    data_dir_base = config.data_dir or ''
    bs = batch_size if batch_size is not None else getattr(config, 'phase1_batch_size', config.batch_size)
    val_bs = val_batch_size if val_batch_size is not None else bs
    
    if getattr(config, 'data_csv', None) and os.path.exists(config.data_csv):
        # Single CSV with file_path, split, label: filter by split for train/val/test
        full_df = pd.read_csv(config.data_csv)
        if 'split' not in full_df.columns:
            raise ValueError(f"data_csv must have a 'split' column when using data_csv. Columns: {list(full_df.columns)}")
        train_df = full_df[full_df['split'] == 'train'].reset_index(drop=True)
        val_df = full_df[full_df['split'] == 'val'].reset_index(drop=True)
        test_df = full_df[full_df['split'] == 'test'].reset_index(drop=True)
        # Avoid empty train/val when CSV has only e.g. test split (e.g. validation-only CSV)
        if len(train_df) == 0 and len(test_df) > 0:
            train_df = test_df.head(1)
            logger.debug("data_csv had no train split; using 1 test row for train loader")
        if len(val_df) == 0 and len(test_df) > 0:
            val_df = test_df.head(1)
            logger.debug("data_csv had no val split; using 1 test row for val loader")
        # Use empty data_dir when paths in CSV are absolute
        # Optional per-sample weights (train only by default)
        train_sample_weights = None
        if getattr(config, 'use_pathology_sample_weights', False):
            cfg_obj = load_pathology_weight_config(getattr(config, 'pathology_weight_config_module', 'chest_pathology_weights'))
            train_sample_weights = compute_sample_weights_from_pathologies(
                train_df,
                label_col='label',
                cfg=cfg_obj,
                max_pool=getattr(config, 'pathology_weight_max_pool', True),
            )

        rm = _resize_mode_from_config(config)
        train_dataset = ChestXrayDataset(
            data_dir=data_dir_base,
            transform=get_transforms(config.image_size, is_training=True, resize_mode=rm),
            image_processor=image_processor,
            data=train_df,
            sample_weights=train_sample_weights,
        )
        val_dataset = ChestXrayDataset(
            data_dir=data_dir_base,
            transform=get_transforms(config.image_size, is_training=False, resize_mode=rm),
            image_processor=image_processor,
            data=val_df,
        )
        test_dataset = ChestXrayDataset(
            data_dir=data_dir_base,
            transform=get_transforms(config.image_size, is_training=False, resize_mode=rm),
            image_processor=image_processor,
            data=test_df,
        )
    else:
        # Separate train/val/test CSVs or directory layout
        rm = _resize_mode_from_config(config)
        train_dataset = ChestXrayDataset(
            data_dir=os.path.join(config.data_dir, 'train'),
            csv_file=config.train_csv,
            transform=get_transforms(config.image_size, is_training=True, resize_mode=rm),
            image_processor=image_processor,
        )
        val_dataset = ChestXrayDataset(
            data_dir=os.path.join(config.data_dir, 'val'),
            csv_file=config.val_csv,
            transform=get_transforms(config.image_size, is_training=False, resize_mode=rm),
            image_processor=image_processor,
        )
        test_dataset = ChestXrayDataset(
            data_dir=os.path.join(config.data_dir, 'test'),
            csv_file=config.test_csv,
            transform=get_transforms(config.image_size, is_training=False, resize_mode=rm),
            image_processor=image_processor,
        )
    
    # Create data loaders
    # Disable pin_memory to avoid CUDA memory issues and reduce num_workers for stability
    sampler = None
    shuffle = True
    if getattr(config, 'use_weighted_sampler', False):
        if getattr(train_dataset, 'sample_weights', None) is None:
            logger.warning("use_weighted_sampler=True but train_dataset has no sample_weights; falling back to shuffle=True")
        else:
            weights = torch.as_tensor(train_dataset.sample_weights, dtype=torch.double)
            num_samples = getattr(config, 'weighted_sampler_num_samples', None) or len(weights)
            sampler = WeightedRandomSampler(
                weights=weights,
                num_samples=int(num_samples),
                replacement=bool(getattr(config, 'weighted_sampler_replacement', True)),
            )
            shuffle = False

    nw = max(0, int(config.num_workers))
    persistent = nw > 0
    pf = getattr(config, "prefetch_factor", 4) if nw > 0 else None

    common_kwargs = dict(
        num_workers=nw,
        pin_memory=True,  # OK now that workers don't spawn CUDA contexts
        collate_fn=collate_fn_with_paths,
        persistent_workers=persistent,
    )
    if pf is not None:
        common_kwargs["prefetch_factor"] = pf

    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=shuffle,
        sampler=sampler,
        drop_last=True,
        **common_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=val_bs,
        shuffle=False,
        **common_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=val_bs,
        shuffle=False,
        **common_kwargs,
    )
    
    return train_loader, val_loader, test_loader

def get_class_weights(data_dir: str) -> torch.Tensor:
    """Calculate class weights for imbalanced dataset from directory (normal/abnormal folders)."""
    normal_dir = os.path.join(data_dir, 'normal')
    abnormal_dir = os.path.join(data_dir, 'abnormal')
    normal_count = len(os.listdir(normal_dir)) if os.path.isdir(normal_dir) else 0
    abnormal_count = len(os.listdir(abnormal_dir)) if os.path.isdir(abnormal_dir) else 0
    if normal_count == 0 or abnormal_count == 0:
        return torch.tensor([1.0, 1.0])
    total = normal_count + abnormal_count
    weights = torch.tensor([total / (2 * normal_count), total / (2 * abnormal_count)], dtype=torch.float32)
    return weights


def get_class_weights_from_dataset(dataset: Dataset) -> torch.Tensor:
    """Calculate class weights from a ChestXrayDataset (binary labels 0/1) for CrossEntropy."""
    labels = dataset.data['label'].astype(int).values
    n0 = max(1, (labels == 0).sum())
    n1 = max(1, (labels == 1).sum())
    total = n0 + n1
    return torch.tensor([total / (2 * n0), total / (2 * n1)], dtype=torch.float32)


def get_bce_pos_weight_from_dataset(dataset: Dataset) -> torch.Tensor:
    """BCE pos_weight for imbalanced binary: pos_weight = n_normal/n_abnormal so the minority (normal) is balanced."""
    # Use DataFrame directly (fast); dataset.data has 'label' column
    labels = dataset.data['label'].astype(int).values
    n0 = max(1, (labels == 0).sum())
    n1 = max(1, (labels == 1).sum())
    return torch.tensor([n0 / n1], dtype=torch.float32) 