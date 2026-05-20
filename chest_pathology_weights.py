"""
Chest-only pathology weighting configuration.

This module is intentionally chest-specific so other anatomies (e.g., knee)
can fine-tune without inheriting chest pathology heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Set


@dataclass(frozen=True)
class ChestPathologyWeightConfig:
    """
    Defines how to upweight chest samples when specific pathologies are present.

    Weighting is applied ONLY to abnormal samples (label==1). Normal samples keep
    weight 1.0.
    """

    # Base multiplier for any abnormal sample (before pathology-specific boosts).
    abnormal_base_weight: float = 1.0

    # Per-pathology multipliers (applied multiplicatively via max-match in code).
    pathology_weights: Dict[str, float] = None  # type: ignore[assignment]

    # Pathology columns to consider. If empty, code may infer from pathology_weights keys.
    pathology_columns: Set[str] = None  # type: ignore[assignment]


def default_chest_pathology_weight_config() -> ChestPathologyWeightConfig:
    """
    Normal/abnormal classifier weighting.

    - Normals (label==0) keep weight 1.0.
    - Abnormals (label==1) start at abnormal_base_weight=1.0 and are multiplied by
      the per-pathology weight (max-pool when multiple pathologies are present).
    - Mild / commonly-co-incidental findings: down-weighted (<1.0) so they don't
      dominate the abnormal class.
    - High-stakes "must-catch" findings: up-weighted (2.0–4.0) to focus learning.
    - Anything not listed defaults to 1.0 (i.e. abnormal_base_weight).
    """

    mild_weights: Dict[str, float] = {
        "Bronchovascular Markings": 0.6,
        "Aortic knuckle calcification": 0.6,
        "Old Rib Fracture": 0.7,
        "Old Healed Clavicle Fractue": 0.7,
        "Old Healed Clavicle Fracture": 0.7,
        "Haziness": 0.7,
        "Fissural Thickening": 0.8,
        "Hilar Prominence": 0.8,
        "Unfolding of aorta": 0.8,
        "Lung Calcification": 0.8,
        "Pleural Calcification": 0.8,
        "Lymph Node Calcification": 0.8,
        "Calcified lymph nodes": 0.8,
        "Old TB": 0.8,
        "Cervical Rib": 0.8,
        "Bifid Rib": 0.8,
        "Hypoplastic Rib": 0.8,
        "Azygous Lobe": 0.8,
        "Surgical Staples": 0.8,
        "Suboptimal image": 0.8,
        "Rotation": 0.9,
        "Flipped image": 0.9,
    }

    strong_weights: Dict[str, float] = {
        "Consolidation": 3.0,
        "Consolidation (with air bronchograms)": 3.5,
        "Pleural Effusion": 3.0,
        "Hydro Pneumothorax": 3.5,
        "Pneumothorax": 4.0,
        "Pneumomediastinum": 4.0,
        "Pneumoperitoneum": 4.0,
        "Cavity": 3.5,
        "Lung Mass": 4.0,
        "Mediastinal Mass": 4.0,
        "Cardiomegaly": 2.5,
        "CTR": 2.0,
        "Lobe Collapse": 3.5,
        "Lung Collapse": 3.5,
        "Tuberculosis": 3.5,
        "Milliary Tuberculosis": 4.0,
        "Lung Abscess": 3.5,
        "Cannonball Metastases": 4.0,
        "Edema": 3.0,
        "Mediastinal Shift": 3.0,
        "Tracheal Shift": 2.5,
        "Tracheal and Mediastinal Shift": 3.0,
        "Mediastinal Widening": 3.0,
        "Atelectasis": 2.5,
        "Linear Atelectasis": 2.0,
        "Bronchiectasis": 2.5,
        "ILD": 3.0,
        "Fibrosis": 2.5,
        "Bullous Emphysema": 2.5,
        "COPD": 2.0,
        "Subcutaneous Emphysema": 2.5,
        "Nodule": 2.5,
        "Multiple Nodules": 3.0,
        "Reticular Nodule": 2.5,
        "Pleural Plaque": 2.0,
        "Pleural Thickening": 1.5,
        "Alveolar Lung Opacity": 2.0,
        "Interstitial Lung Opacity": 2.0,
        "Hilar Lymphadenopathy": 2.5,
        "Hilar Lympadenopathy": 2.5,

        # Umbrella calcification flag (extended one-hot column; generic calc + rolled-up calc signals)
        "Calcification": 2.0,

        # Acute fractures (high priority)
        "Rib Fracture": 3.0,
        "Clavicle Fracture": 3.0,
        "Clavicle Fracture with PO": 3.0,
        "Humerus Fracture": 3.0,
        "Scapula Fracture": 3.0,
        "Fracture": 3.0,

        # Position / device malposition (clinically important)
        "Malposition": 2.5,
        "Dextrocardia": 2.0,
        "Dextrocardia with situs inversus": 2.0,
    }

    weights: Dict[str, float] = {**mild_weights, **strong_weights}

    return ChestPathologyWeightConfig(
        abnormal_base_weight=1.0,
        pathology_weights=weights,
        pathology_columns=set(weights.keys()),
    )


def is_chest_pathology_config(obj: object) -> bool:
    return isinstance(obj, ChestPathologyWeightConfig)


def iter_pathology_columns(cfg: ChestPathologyWeightConfig) -> Iterable[str]:
    if cfg.pathology_columns:
        return cfg.pathology_columns
    if cfg.pathology_weights:
        return cfg.pathology_weights.keys()
    return []

