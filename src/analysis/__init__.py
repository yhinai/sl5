"""Statistical analysis, evaluation metrics, and failure taxonomy suite for SL5-Verify."""

from src.analysis.metrics import (
    PRE_REGISTERED_GAP_RUBRIC,
    bootstrap_ci,
    compute_pareto_frontier,
    compute_prf1,
    krippendorff_alpha_nominal,
    match_gaps_to_preregistered,
    mcnemar_exact_test,
    paired_bootstrap_diff,
    paired_wilcoxon_test,
    pairwise_jaccard,
    score_exp1_proposal,
    score_exp2_predictions,
    stratified_bootstrap_ci,
)

__all__ = [
    "PRE_REGISTERED_GAP_RUBRIC",
    "bootstrap_ci",
    "compute_pareto_frontier",
    "compute_prf1",
    "krippendorff_alpha_nominal",
    "match_gaps_to_preregistered",
    "mcnemar_exact_test",
    "paired_bootstrap_diff",
    "paired_wilcoxon_test",
    "pairwise_jaccard",
    "score_exp1_proposal",
    "score_exp2_predictions",
    "stratified_bootstrap_ci",
]
