"""Data loading, masking, and encoding modules for Tashkeela benchmark."""

from src.data.dataset import (
    ArabicCollator,
    ArabicWordDataset,
    apply_masking,
    compute_accuracy_metrics,
    get_curriculum_stage,
    get_phase,
    get_word_groups,
)

__all__ = [
    "ArabicWordDataset",
    "ArabicCollator",
    "apply_masking",
    "compute_accuracy_metrics",
    "get_curriculum_stage",
    "get_phase",
    "get_word_groups",
]
