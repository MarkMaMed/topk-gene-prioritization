"""Model-agnostic budget-aware evaluation and Brier-vs-ranking decomposition toolkit."""

from .core import (
    RowRankProfile,
    BrierPairDecomposition,
    row_rank_profile,
    decompose_brier_pair,
    construct_reversal_spacings,
    tie_safe_ece_bins,
    evaluate_panel,
)
from .selection import (
    IsolatedSelectionResult,
    GroupedCVSelectionResult,
    isolated_selection_audit,
    grouped_cv_selection_audit,
)

__all__ = [
    "RowRankProfile",
    "BrierPairDecomposition",
    "row_rank_profile",
    "decompose_brier_pair",
    "construct_reversal_spacings",
    "tie_safe_ece_bins",
    "evaluate_panel",
    "IsolatedSelectionResult",
    "GroupedCVSelectionResult",
    "isolated_selection_audit",
    "grouped_cv_selection_audit",
]
