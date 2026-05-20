"""
Knee-only pathology weighting configuration.

Column names match `filepath_labels_onehot.csv`: legacy one-hot pathologies plus
grade / pattern / fracture-subtlety fields.

- **pathology_weights**: binary or numeric 0/1 columns (max-pooled with string tags).
- **pathology_string_token_weights**: pipe-delimited tag columns (`Grade 1|Mild`);
  per-row multiplier is the max weight among matched tokens (see data_loader).

Projection / quality notes:
- Lateral / oblique → **Single view** in this export.
- Severe orientation / artifact proxies → **Suboptimal image**, **Non Reportable**.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Set


@dataclass(frozen=True)
class KneePathologyWeightConfig:
    """
    Defines how to upweight knee samples when specific pathologies are present.

    Weighting applies ONLY to abnormal samples (label==1). Normal samples keep weight 1.0.
    """

    abnormal_base_weight: float = 1.0
    pathology_weights: Dict[str, float] = None  # type: ignore[assignment]
    pathology_columns: Set[str] = None  # type: ignore[assignment]
    # column -> {token_lower: multiplier}; tokens split on '|' in CSV cell
    pathology_string_token_weights: Dict[str, Dict[str, float]] = None  # type: ignore[assignment]


def default_knee_pathology_weight_config() -> KneePathologyWeightConfig:
    """
    Emphasizes known false negatives: subtle fractures, grade 1 / mild degenerative
    patterns, enostosis, tibial spiking, and progressive OA combinations (weighted by
    subtlety / stage in string tags where available).
    """

    string_token_weights: Dict[str, Dict[str, float]] = {
        # Kellgren-style text on degenerative rows (pipe-delimited)
        "degenerative_grades": {
            "grade 1": 5.5,
            "mild": 5.25,
            "grade 2": 4.5,
            "grade 3": 3.75,
            "grade 4": 3.25,
        },
        "rjs_grades": {
            "grade 1": 5.5,
            "mild": 5.25,
            "grade 2": 4.5,
            "grade 3": 3.75,
            "grade 4": 3.25,
        },
        # Progression buckets (isolated osteophytes / RJS often hardest)
        "degenerative_pattern": {
            "osteophytes": 5.0,
            "rjs_osteophytes": 5.0,
            "other_degenerative": 4.75,
            "rjs_osteophytes_sclerosis": 4.35,
            "rjs_osteophytes_sclerosis_cyst": 4.0,
        },
        "fracture_subtlety_tags": {
            "mild": 6.0,
            "undisplaced": 5.75,
        },
    }

    weights: Dict[str, float] = {
        # --- Explicit subtlety flags (binary) ---
        "has_degen_grade1": 5.5,
        "has_degen_mild": 5.25,
        "has_rjs_grade1": 5.5,
        "has_rjs_grade2": 4.5,
        "has_frac_subtle_mild": 6.0,
        "has_frac_subtle_grade1": 5.75,
        "has_frac_subtle_undisplaced": 5.75,
        # --- Fractures ---
        "Fracture": 5.0,
        "Fracture With IM Nail Fixation": 5.0,
        "Fracture with Post-OP": 5.0,
        "Old fracture": 5.0,
        "Patella Fracture with K-wire": 5.0,
        # --- Projection / quality ---
        "Single view": 4.5,
        "Suboptimal image": 4.5,
        "Non Reportable": 3.5,
        # --- One-hot degenerative (complements grade/pattern strings) ---
        "Degenerative changes": 4.75,
        "Reducing Joint Space": 4.75,
        "Osteophytes": 4.75,
        "Reducing Joint Space with Osteophytes": 4.35,
        "Reducing Joint Space with Osteophytes and Sclerosis": 4.1,
        "Reducing Joint Space with Osteophytes, Sclerosis and Cyst": 3.85,
        # --- Other high-stakes ---
        "Dislocation": 4.5,
        "Lytic lesion": 4.5,
        "Pellegrini–Stieda lesion": 4.0,
        "Knee Joint Effusion": 3.5,
        "Loose Bodies": 3.5,
        "Chondrocalcinosis": 3.5,
        "Synovial chondromatosis": 3.5,
        "Soft tissue swelling": 3.25,
        "Soft tissue calcification": 3.25,
        "Sclerotic Change": 3.25,
        "Undefined patholgy": 3.25,
        # --- Post-operative / hardware ---
        "Post-OP": 3.5,
        "POP cast": 3.5,
        "Patellectomy": 3.5,
        "Total knee joint spacer": 3.5,
        "Amputation": 3.5,
        "Total Knee Replacement": 3.25,
        "Partial Knee Replacement": 3.25,
        "Bone cement": 3.0,
        "Bone grafting": 3.0,
        "Surgical staples": 3.0,
        "Implant removal traces": 3.0,
        "ACL Reconstruction": 3.0,
        "PCL Reconstruction": 3.0,
        # --- Subtle bone / mimic (FN-prone) ---
        "Osteochondroma": 3.0,
        "Enostosis": 4.25,
        "Fabella": 2.75,
        "Bipartite patella": 2.75,
        "Patella spur": 3.0,
        "Tibial tuberosity spur": 3.0,
        "Prominent Tibial Spike": 4.75,
        "Osgood schlatter disease": 3.0,
        "Vascular Calcification": 2.5,
    }

    all_cols: Set[str] = set(weights.keys()) | set(string_token_weights.keys())

    return KneePathologyWeightConfig(
        abnormal_base_weight=1.0,
        pathology_weights=weights,
        pathology_columns=all_cols,
        pathology_string_token_weights=string_token_weights,
    )


def is_knee_pathology_config(obj: object) -> bool:
    return isinstance(obj, KneePathologyWeightConfig)


def iter_pathology_columns(cfg: KneePathologyWeightConfig) -> Iterable[str]:
    if cfg.pathology_columns:
        return cfg.pathology_columns
    merged = set(cfg.pathology_weights or []) | set(cfg.pathology_string_token_weights or [])
    return merged
