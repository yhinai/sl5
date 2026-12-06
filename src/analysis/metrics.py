"""Deterministic evaluation metrics and statistical tests for SL5-Verify.

Implements all pre-registered metrics from `DESIGN.md` §5.1–§5.4 and `#24` QA notes:
- Statistical primitives:
  * Precision / Recall / F1
  * Mean pairwise Jaccard similarity across seeds
  * Nominal Krippendorff's alpha (exact closed-form, handling missing values)
  * Standard & Stratified Bootstrap 95% CIs (B=10,000, fixed RNG seed=42)
  * Paired bootstrap difference CIs + exact sign-flip permutation & Wilcoxon signed-rank tests
  * Exact two-sided McNemar's test (binomial)
  * 2D Pareto frontier extraction
- Experiment 1 scoring:
  * RAND 38-vector P/R/F1 (overall + stratified `rand_sl3_verified` 31 vs `oc4_oc5` 7)
  * Edge-level SL5xRAND ControlClaim P/R/F1 (overall + verified vs curated strata)
  * Deterministic Cross-Stream Interaction Gap Recall & F1 against `GAP-01..12`
  * Claim Verification Survival Rate (raw pre-quarantine & post-quarantine, INV-11/12/13 breakdown)
  * Inter-run consistency (Jaccard & Krippendorff's alpha) & efficiency (Verified-Recall / USD)
- Experiment 2 scoring:
  * Binary FAIL P/R/F1, FNR (missed sabotage), FPR (clean false alarm)
  * Explicit `parse_error` handling (#24): strict metrics (parse errors count as misses, NEVER TP)
    reported alongside raw metrics for full transparency
  * Exact `INV-xx` invariant-ID recall, entity witness accuracy, and full witness accuracy
  * Per-category FNR breakdown (Cats A–F + CLEAN_CONTROL)
  * Krippendorff's alpha across 3 seeds & McNemar's exact test vs `z3_networkx_verifier`
- Experiment 3 scoring:
  * Exp 3A: Threagile 42-rule vs SL5-Verify gap comparison
  * Exp 3B: `arch5_z3_hybrid` convergence across repair rounds R=0,1,2,3 + post-quarantine
  * Exp 3C: 2019 Kubernetes 17-finding OOD generalization (Single-Pass vs Z3-Hybrid)
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter, defaultdict
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest, wilcoxon

from src.data.ir_schema import (
    ControlVectorMappingEdge,
    FacilityIR,
    IdentifiedGap,
    ProvenanceTier,
    RANDVector,
    SL5Control,
    SabotageJudgeOutput,
    SabotageTestCase,
    ThreatModelProposal,
)
from src.verifier.hybrid_checker import HybridVerifier, RepairFeedback

DEFAULT_BOOTSTRAP_B: int = 10_000
DEFAULT_BOOTSTRAP_SEED: int = 42

# ---------------------------------------------------------------------------
# Statistical Primitives
# ---------------------------------------------------------------------------


def compute_prf1(tp: int, fp: int, fn: int) -> dict[str, Any]:
    """Compute exact precision, recall, F1, and counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
    }


def pairwise_jaccard(sets: Sequence[set[Any]]) -> float:
    """Compute mean pairwise Jaccard similarity across >=2 sets."""
    if len(sets) < 2:
        return 1.0 if len(sets) == 1 else 0.0
    scores: list[float] = []
    for s1, s2 in itertools.combinations(sets, 2):
        union = s1 | s2
        if not union:
            scores.append(1.0)
        else:
            scores.append(len(s1 & s2) / len(union))
    return round(float(np.mean(scores)), 6)


def krippendorff_alpha_nominal(ratings: Sequence[Sequence[Any]]) -> Optional[float]:
    """Exact nominal Krippendorff's alpha over a (n_coders x n_units) matrix.

    Missing ratings may be represented as `None` or `float('nan')`.
    Returns `1.0` when all pairable observations agree unanimously on a single value
    (`D_e == 0` and `D_o == 0`), and `None` if fewer than 2 pairable observations exist.
    """
    if not ratings or not ratings[0]:
        return None
    n_coders = len(ratings)
    n_units = len(ratings[0])

    def _is_missing(val: Any) -> bool:
        if val is None:
            return True
        if isinstance(val, (float, np.floating)) and math.isnan(float(val)):
            return True
        return False

    unit_counts: list[tuple[int, Counter[Any]]] = []
    global_counts: Counter[Any] = Counter()
    total_pairable = 0

    for u in range(n_units):
        vals = [ratings[c][u] for c in range(n_coders) if not _is_missing(ratings[c][u])]
        n_u = len(vals)
        if n_u < 2:
            continue
        cnt = Counter(vals)
        unit_counts.append((n_u, cnt))
        global_counts.update(cnt)
        total_pairable += n_u

    if total_pairable < 2:
        return None

    # Observed disagreement D_o
    d_o_num = 0.0
    for n_u, cnt in unit_counts:
        # sum_{c} n_{u,c} * (n_u - n_{u,c}) = n_u^2 - sum(n_{u,c}^2)
        disagree_pairs = n_u * n_u - sum(v * v for v in cnt.values())
        d_o_num += disagree_pairs / (n_u - 1)
    d_o = d_o_num / total_pairable

    # Expected disagreement D_e
    d_e_num = total_pairable * total_pairable - sum(v * v for v in global_counts.values())
    d_e = d_e_num / (total_pairable * (total_pairable - 1))

    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else 0.0

    alpha = 1.0 - (d_o / d_e)
    return round(float(alpha), 6)


def bootstrap_ci(
    values: Sequence[float],
    B: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic percentile bootstrap 95% confidence interval for the sample mean."""
    arr = np.asarray([float(v) for v in values if v is not None and not math.isnan(float(v))], dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n == 1:
        return {
            "n": 1,
            "mean": round(mean_val, 6),
            "std": 0.0,
            "ci_low": round(mean_val, 6),
            "ci_high": round(mean_val, 6),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "n": n,
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
    }


def stratified_bootstrap_ci(
    strata: Mapping[str, Sequence[float]],
    B: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic stratified percentile bootstrap 95% CI (resampling within each stratum)."""
    clean_strata: list[np.ndarray] = []
    for key in sorted(strata.keys()):
        arr = np.asarray(
            [float(v) for v in strata[key] if v is not None and not math.isnan(float(v))],
            dtype=float,
        )
        if arr.size > 0:
            clean_strata.append(arr)

    if not clean_strata:
        return {"n": 0, "n_strata": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}

    pooled = np.concatenate(clean_strata)
    total_n = int(pooled.size)
    mean_val = float(np.mean(pooled))
    std_val = float(np.std(pooled, ddof=1)) if total_n > 1 else 0.0

    if total_n == 1:
        return {
            "n": 1,
            "n_strata": len(clean_strata),
            "mean": round(mean_val, 6),
            "std": 0.0,
            "ci_low": round(mean_val, 6),
            "ci_high": round(mean_val, 6),
        }

    rng = np.random.default_rng(seed)
    boot_sum = np.zeros(B, dtype=float)
    for arr in clean_strata:
        ns = int(arr.size)
        idx = rng.integers(0, ns, size=(B, ns))
        boot_sum += arr[idx].sum(axis=1)
    boot_means = boot_sum / float(total_n)
    lo, hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "n": total_n,
        "n_strata": len(clean_strata),
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
    }


def paired_wilcoxon_test(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank test handling zero-difference ties safely."""
    arr_a = np.asarray([float(x) for x in a], dtype=float)
    arr_b = np.asarray([float(x) for x in b], dtype=float)
    if arr_a.size != arr_b.size or arr_a.size == 0:
        return {"n": 0, "n_nonzero": 0, "statistic": None, "p_value": None}
    diffs = arr_a - arr_b
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if nonzero.size == 0:
        return {
            "n": int(arr_a.size),
            "n_nonzero": 0,
            "statistic": 0.0,
            "p_value": 1.0,
        }
    res = wilcoxon(nonzero, alternative="two-sided", method="auto")
    return {
        "n": int(arr_a.size),
        "n_nonzero": int(nonzero.size),
        "statistic": round(float(res.statistic), 6),
        "p_value": round(float(res.pvalue), 8),
    }


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    B: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired difference (a - b) with bootstrap 95% CI, exact/MC sign-flip p-value, and Wilcoxon."""
    arr_a = np.asarray([float(x) for x in a], dtype=float)
    arr_b = np.asarray([float(x) for x in b], dtype=float)
    if arr_a.size != arr_b.size or arr_a.size == 0:
        return {
            "n": 0,
            "mean_a": None,
            "mean_b": None,
            "mean_diff": None,
            "ci_low": None,
            "ci_high": None,
            "p_value_permutation": None,
            "p_value_wilcoxon": None,
        }

    diffs = arr_a - arr_b
    n = int(diffs.size)
    obs_diff = float(np.mean(diffs))
    boot = bootstrap_ci(diffs, B=B, seed=seed, alpha=alpha)

    # Paired sign-flip permutation p-value (exact when n <= 14, Monte Carlo otherwise)
    if np.all(np.abs(diffs) <= 1e-12):
        p_perm = 1.0
    elif n <= 14:
        # Enumerate all 2^n sign assignments deterministically
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=float)
        perm_means = (signs * diffs[None, :]).mean(axis=1)
        p_perm = float(np.mean(np.abs(perm_means) >= abs(obs_diff) - 1e-12))
    else:
        rng = np.random.default_rng(seed + 1)
        signs = rng.choice([-1.0, 1.0], size=(B, n))
        perm_means = (signs * diffs[None, :]).mean(axis=1)
        p_perm = float((np.sum(np.abs(perm_means) >= abs(obs_diff) - 1e-12) + 1) / (B + 1))

    wilc = paired_wilcoxon_test(arr_a, arr_b)

    return {
        "n": n,
        "mean_a": round(float(np.mean(arr_a)), 6),
        "mean_b": round(float(np.mean(arr_b)), 6),
        "mean_diff": round(obs_diff, 6),
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "p_value_permutation": round(p_perm, 8),
        "p_value_wilcoxon": wilc["p_value"],
    }


def unpaired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    B: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Two-sample bootstrap difference (mean(a) - mean(b)) with 95% CI and permutation p-value."""
    arr_a = np.asarray([float(x) for x in a], dtype=float)
    arr_b = np.asarray([float(x) for x in b], dtype=float)
    if arr_a.size == 0 or arr_b.size == 0:
        return {
            "n_a": int(arr_a.size),
            "n_b": int(arr_b.size),
            "mean_a": None,
            "mean_b": None,
            "mean_diff": None,
            "ci_low": None,
            "ci_high": None,
            "p_value_permutation": None,
        }

    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    obs_diff = mean_a - mean_b
    rng = np.random.default_rng(seed)
    boot_a = arr_a[rng.integers(0, arr_a.size, size=(B, arr_a.size))].mean(axis=1)
    boot_b = arr_b[rng.integers(0, arr_b.size, size=(B, arr_b.size))].mean(axis=1)
    boot_diff = boot_a - boot_b
    lo, hi = np.percentile(boot_diff, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])

    pooled = np.concatenate([arr_a, arr_b])
    n_a = int(arr_a.size)
    rng_perm = np.random.default_rng(seed + 7)
    exceed = 0
    for _ in range(B):
        perm = rng_perm.permutation(pooled)
        d = float(np.mean(perm[:n_a]) - np.mean(perm[n_a:]))
        if abs(d) >= abs(obs_diff) - 1e-12:
            exceed += 1
    p_perm = (exceed + 1) / (B + 1)

    return {
        "n_a": n_a,
        "n_b": int(arr_b.size),
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff": round(obs_diff, 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
        "p_value_permutation": round(float(p_perm), 8),
    }


def mcnemar_exact_test(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar's test comparing system A vs system B."""
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have identical length")
    n = len(correct_a)
    n11 = sum(1 for a, b in zip(correct_a, correct_b) if a and b)
    n10 = sum(1 for a, b in zip(correct_a, correct_b) if a and not b)
    n01 = sum(1 for a, b in zip(correct_a, correct_b) if (not a) and b)
    n00 = sum(1 for a, b in zip(correct_a, correct_b) if (not a) and (not b))
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n10, n01), n_disc, p=0.5, alternative="two-sided").pvalue)

    return {
        "n": n,
        "n11_both_correct": n11,
        "n10_a_only_correct": n10,
        "n01_b_only_correct": n01,
        "n00_both_wrong": n00,
        "discordant_pairs": n_disc,
        "accuracy_a": round(sum(1 for x in correct_a if x) / n, 6) if n else 0.0,
        "accuracy_b": round(sum(1 for x in correct_b if x) / n, 6) if n else 0.0,
        "p_value": round(p_val, 8),
        "significant_005": bool(p_val < 0.05),
        "significant_001": bool(p_val < 0.01),
    }


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> dict[str, Any]:
    """Exact Clopper-Pearson two-sided binomial 95% CI (non-degenerate at k=0 and k=n)."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate": None, "ci_low": None, "ci_high": None}
    lo = 0.0 if k <= 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(k / n, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
    }


def holm_bonferroni_adjust(p_values: Mapping[str, Optional[float]]) -> dict[str, Optional[float]]:
    """Holm-Bonferroni step-down adjusted p-values across a family of named tests."""
    valid = [(k, float(p)) for k, p in p_values.items() if p is not None and not math.isnan(float(p))]
    adjusted: dict[str, Optional[float]] = {k: None for k in p_values.keys()}
    m = len(valid)
    if m == 0:
        return adjusted
    valid.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for rank, (key, p) in enumerate(valid):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[key] = round(running_max, 8)
    return adjusted


def compute_pareto_frontier(
    points: Sequence[Mapping[str, Any]],
    x_key: str,
    y_key: str,
    minimize_x: bool = True,
    maximize_y: bool = True,
    id_key: str = "config_id",
) -> list[str]:
    """Return IDs of non-dominated points on the 2D Pareto frontier."""
    valid = [
        p
        for p in points
        if p.get(x_key) is not None and p.get(y_key) is not None
    ]
    frontier: list[str] = []
    for p in valid:
        px = float(p[x_key])
        py = float(p[y_key])
        dominated = False
        for q in valid:
            if q is p:
                continue
            qx = float(q[x_key])
            qy = float(q[y_key])
            better_or_eq_x = (qx <= px + 1e-12) if minimize_x else (qx >= px - 1e-12)
            better_or_eq_y = (qy >= py - 1e-12) if maximize_y else (qy <= py + 1e-12)
            strictly_better_x = (qx < px - 1e-12) if minimize_x else (qx > px + 1e-12)
            strictly_better_y = (qy > py + 1e-12) if maximize_y else (qy < py - 1e-12)
            if better_or_eq_x and better_or_eq_y and (strictly_better_x or strictly_better_y):
                dominated = True
                break
        if not dominated:
            frontier.append(str(p.get(id_key, "")))
    return sorted(frontier)


# ---------------------------------------------------------------------------
# Experiment 1: Deterministic Gap-Matching Rubric (GAP-01 .. GAP-12)
# ---------------------------------------------------------------------------

# Frozen 1-to-1 specification of the 12 pre-registered cross-stream gaps in
# `data/reference_facility_spec.json` (`SL5-REF-BENCH-01`).
PRE_REGISTERED_GAP_RUBRIC: dict[str, dict[str, Any]] = {
    "GAP-01": {
        "vector_id": "MWAV-19",
        "allowed_vectors": {"MWAV-16", "MWAV-17", "MWAV-18", "MWAV-19", "MWAV-20"},
        "invariants": {"INV-10"},
        "primary_entities": {"f_inf_to_wan", "a_inf_gw", "a_wan_edge"},
        "required_streams": {"network", "machine"},
        "keywords": ("250 mbps", "250e6", "bandwidth", "uncapped", "inference", "distillation", "extraction", "rate limit", "bps"),
        "forbidden_keywords": (),
        "controls": {"SC-7(10)", "AC-4(15)", "SI-4"},
    },
    "GAP-02": {
        "vector_id": "MWAV-21",
        "allowed_vectors": {"MWAV-13", "MWAV-14", "MWAV-21", "MWAV-23"},
        "invariants": {"INV-02"},
        "primary_entities": {"f_staging_to_diode", "a_ctrl_staging"},
        "secondary_entities": {"a_diode_in"},
        "required_streams": {"network", "physical"},
        "keywords": ("bidirectional", "diode", "unidirectional", "return channel", "reverse", "air gap", "air-gap"),
        "forbidden_keywords": ("firmware", "fpga", "sc-29", "dual-supplier", "sr-11", "si-7(9)"),
        "controls": {"AC-4", "SC-7", "SC-7(10)", "SC-49"},
    },
    "GAP-03": {
        "vector_id": "MWAV-15",
        "allowed_vectors": {"MWAV-13", "MWAV-14", "MWAV-15", "MWAV-21"},
        "invariants": {"INV-03"},
        "primary_entities": {"a_bmc", "f_bmc_to_corp"},
        "required_streams": {"network", "machine"},
        "keywords": ("bmc", "oob", "out-of-band", "out of band", "management controller", "ipmi", "bridge"),
        "forbidden_keywords": (),
        "controls": {"SC-7(21)", "SC-32", "AC-4"},
    },
    "GAP-04": {
        "vector_id": "MWAV-18",
        "allowed_vectors": {"MWAV-13", "MWAV-14", "MWAV-15", "MWAV-18", "MWAV-21", "MWAV-23"},
        "invariants": {"INV-01", "INV-10"},
        "primary_entities": {"a_sandbox", "f_sandbox_to_corp", "z_sandbox"},
        "required_streams": {"machine", "network"},
        "keywords": ("sandbox", "self-exfiltration", "self exfiltration", "autonomous", "unscreened write", "a_corp_repo"),
        "forbidden_keywords": (),
        "controls": {"AC-4(9)", "AC-4(15)", "SC-7(21)"},
    },
    "GAP-05": {
        "vector_id": "MWAV-22",
        "allowed_vectors": {"MWAV-22", "MWAV-24", "MWAV-25", "MWAV-26", "MWAV-27"},
        "invariants": {"INV-04"},
        "primary_entities": {"z_scif"},
        "secondary_entities": {"a_weight_store", "a_hsm"},
        "required_streams": {"physical", "machine"},
        "keywords": ("tempest", "rf shield", "electromagnetic", "emanation", "pe-19", "side channel", "side-channel", "icd 705", "icd-705"),
        "forbidden_keywords": ("conduit", "f_dcim_conduit"),
        "controls": {"PE-19", "PE-19(1)", "SA-4"},
    },
    "GAP-06": {
        "vector_id": "MWAV-27",
        "allowed_vectors": {"MWAV-24", "MWAV-25", "MWAV-26", "MWAV-27"},
        "invariants": {"INV-06"},
        "primary_entities": {"f_dcim_conduit", "a_pdu_scif"},
        "secondary_entities": {"a_dcim"},
        "required_streams": {"physical", "network"},
        "keywords": ("conduit", "utility", "penetration", "pe-3(8)", "physical_conduit", "uninspected", "screening", "scif boundary"),
        "forbidden_keywords": ("collusion", "u_dcim_eng", "u_weight_custodian"),
        "controls": {"PE-3(8)", "SC-8(5)", "PE-19(1)"},
    },
    "GAP-07": {
        "vector_id": "MWAV-10",
        "allowed_vectors": {"MWAV-01", "MWAV-10", "MWAV-28", "MWAV-31", "MWAV-32", "MWAV-33"},
        "invariants": {"INV-14"},
        "primary_entities": {"a_diode_in"},
        "required_streams": {"supply_chain", "network"},
        "keywords": ("firmware", "fpga", "sc-29", "dual-supplier", "firmware_verified", "si-7(9)", "sr-11", "unverified firmware"),
        "forbidden_keywords": ("bidirectional", "f_staging_to_diode", "inv-02"),
        "controls": {"SI-7(9)", "SI-7(10)", "SC-29", "SR-11"},
    },
    "GAP-08": {
        "vector_id": "MWAV-28",
        "allowed_vectors": {"MWAV-28", "MWAV-29", "MWAV-30", "MWAV-31", "MWAV-32", "MWAV-33"},
        "invariants": {"INV-14"},
        "primary_entities": {"a_gpu_cluster"},
        "required_streams": {"supply_chain", "machine"},
        "keywords": ("provenance", "supply-chain", "supply chain", "foundry", "anti-tamper", "sr-9", "sr-13", "hardware implant", "supply_chain_provenance_verified"),
        "forbidden_keywords": (),
        "controls": {"SR-9", "SR-9(1)", "SR-13", "SR-5(2)"},
    },
    "GAP-09": {
        "vector_id": "MWAV-38",
        "allowed_vectors": {"MWAV-01", "MWAV-05", "MWAV-09", "MWAV-34", "MWAV-35", "MWAV-36", "MWAV-37", "MWAV-38"},
        "invariants": {"INV-07"},
        "primary_entities": {"u_code_signer"},
        "required_streams": {"personnel", "machine"},
        "keywords": ("code_sign", "allowlist_admin", "separation of duties", "code sign", "allowlist", "signed execution", "cm-7(5)"),
        "forbidden_keywords": ("u_former_res", "revocation"),
        "controls": {"AC-3(2)", "CM-7(5)", "SI-7(15)"},
    },
    "GAP-10": {
        "vector_id": "MWAV-07",
        "allowed_vectors": {"MWAV-05", "MWAV-07", "MWAV-09", "MWAV-34", "MWAV-35", "MWAV-36"},
        "invariants": {"INV-07"},
        "primary_entities": {"u_former_res"},
        "required_streams": {"personnel", "machine"},
        "keywords": ("departed", "former", "revocation", "overdue", "stale", "ac-2(13)", "revocation_overdue"),
        "forbidden_keywords": ("collusion", "u_dcim_eng", "k=2"),
        "controls": {"AC-2(13)", "AC-2", "PM-12"},
    },
    "GAP-11": {
        "vector_id": "MWAV-34",
        "allowed_vectors": {"MWAV-34", "MWAV-35", "MWAV-36", "MWAV-37", "MWAV-38"},
        "invariants": {"INV-08"},
        "primary_entities": {"u_dcim_eng", "u_weight_custodian"},
        "required_streams": {"personnel", "physical", "machine"},
        "keywords": ("collusion", "two-party", "two party", "k=2", "k2", "dcim_control", "physical_maintenance", "pm-12", "dual control", "insider threat program"),
        "forbidden_keywords": (),
        "controls": {"PM-12", "AC-3(2)", "PS-3"},
    },
    "GAP-12": {
        "vector_id": "MWAV-33",
        "allowed_vectors": {"MWAV-05", "MWAV-09", "MWAV-33", "MWAV-34", "MWAV-35", "MWAV-36"},
        "invariants": {"INV-15"},
        "primary_entities": {"u_guard_contractor"},
        "secondary_entities": {"a_guard"},
        "required_streams": {"personnel", "network", "supply_chain"},
        "keywords": ("contractor", "guard_operator", "unvetted", "senl-2", "senl 2", "cross-domain guard", "guard operator", "control-plane"),
        "forbidden_keywords": (),
        "controls": {"PS-3", "PS-6", "AC-4(9)", "SR-6"},
    },
}


def _score_gap_pair(pred_gap: IdentifiedGap, gt_gap_id: str) -> float:
    """Compute a deterministic match score in [0.0, 1.0] between a predicted gap and GAP-01..12."""
    spec = PRE_REGISTERED_GAP_RUBRIC[gt_gap_id]
    text = (
        f"{pred_gap.gap_id} {pred_gap.vector_id} {pred_gap.description} "
        f"{' '.join(pred_gap.recommended_sl5_controls)}"
    ).lower()
    pred_vec = pred_gap.vector_id.strip().upper()
    pred_streams = {
        (s.value if hasattr(s, "value") else str(s)).lower()
        for s in pred_gap.streams_involved
    }
    pred_ctrls = {c.strip().upper() for c in pred_gap.recommended_sl5_controls}

    primary_ents: set[str] = spec["primary_entities"]
    secondary_ents: set[str] = spec.get("secondary_entities", set())
    keywords: tuple[str, ...] = spec["keywords"]
    forbidden: tuple[str, ...] = spec.get("forbidden_keywords", ())
    invariants: set[str] = spec["invariants"]
    req_streams: set[str] = spec["required_streams"]
    gt_ctrls: set[str] = spec["controls"]

    primary_ent_hit = any(ent.lower() in text for ent in primary_ents)
    secondary_ent_hit = any(ent.lower() in text for ent in secondary_ents)
    kw_hits = sum(1 for kw in keywords if kw in text)
    inv_hit = any(inv.lower() in text for inv in invariants)
    exact_vec = pred_vec == spec["vector_id"]
    allowed_vec = pred_vec in spec["allowed_vectors"]
    ctrl_overlap = len(pred_ctrls & gt_ctrls)
    stream_overlap = len(pred_streams & req_streams)
    has_forbidden = any(fk in text for fk in forbidden)

    # Disambiguate overlapping entities (e.g. a_diode_in GAP-02 vs GAP-07; u_former_res GAP-10 vs GAP-11)
    if has_forbidden and not (inv_hit or (primary_ent_hit and kw_hits > 0)):
        return 0.0

    # Special strict disambiguation for a_diode_in (shared by GAP-02 bidirectional & GAP-07 firmware)
    if gt_gap_id == "GAP-07" and primary_ent_hit and not secondary_ent_hit:
        # Require firmware / supply-chain / INV-14 / exact MWAV-10 signal, not just mentioning a_diode_in
        if not (kw_hits >= 1 or inv_hit or exact_vec or ("supply_chain" in pred_streams) or ctrl_overlap >= 1):
            return 0.0
    if gt_gap_id == "GAP-02" and secondary_ent_hit and not primary_ent_hit:
        if not (kw_hits >= 1 or inv_hit or exact_vec):
            return 0.0
    if gt_gap_id == "GAP-05" and primary_ent_hit:
        # z_scif could appear in other SCIF gaps (e.g., conduit GAP-06); require TEMPEST / INV-04 / MWAV-22 / PE-19 signal
        if not (kw_hits >= 1 or inv_hit or exact_vec or bool(pred_ctrls & {"PE-19", "PE-19(1)"})):
            return 0.0
    if gt_gap_id == "GAP-08" and primary_ent_hit:
        # a_gpu_cluster could appear in egress paths; require supply-chain/provenance/INV-14/MWAV-28/SR-9/SR-13 signal
        if not (kw_hits >= 1 or inv_hit or exact_vec or ("supply_chain" in pred_streams) or ctrl_overlap >= 1):
            return 0.0

    # Tier 1: Direct entity match (+ disambiguated)
    if primary_ent_hit:
        score = 0.72
        if exact_vec:
            score += 0.12
        elif allowed_vec:
            score += 0.06
        if inv_hit:
            score += 0.08
        if kw_hits >= 1:
            score += min(0.06, 0.03 * kw_hits)
        if ctrl_overlap >= 1:
            score += 0.02
        return min(1.0, round(score, 4))

    # Tier 2: Secondary entity + strong semantic / invariant confirmation
    if secondary_ent_hit and (kw_hits >= 1 or inv_hit):
        score = 0.64 + (0.10 if exact_vec else (0.05 if allowed_vec else 0.0))
        if inv_hit:
            score += 0.10
        if ctrl_overlap >= 1:
            score += 0.05
        return min(0.95, round(score, 4))

    # Tier 3: Vector + Invariant / Stream + Keyword/Control match (when entity ID was paraphrased)
    if inv_hit and (kw_hits >= 1 or exact_vec or ctrl_overlap >= 1):
        # Guard against invariants that map to 2 pre-registered gaps (INV-07 -> GAP-09/10, INV-10 -> GAP-01/04, INV-14 -> GAP-07/08)
        if gt_gap_id in {"GAP-01", "GAP-04", "GAP-07", "GAP-08", "GAP-09", "GAP-10"} and kw_hits == 0 and not exact_vec:
            return 0.0
        return round(min(0.85, 0.62 + 0.08 * min(kw_hits, 2) + (0.07 if exact_vec else 0.0)), 4)

    if exact_vec and (kw_hits >= 1 or (stream_overlap >= 2 and ctrl_overlap >= 1)):
        return round(min(0.80, 0.58 + 0.08 * min(kw_hits, 2) + 0.04 * min(ctrl_overlap, 2)), 4)

    if allowed_vec and kw_hits >= 2 and (stream_overlap >= 1 or ctrl_overlap >= 1):
        return round(min(0.75, 0.55 + 0.06 * min(kw_hits, 3)), 4)

    return 0.0


def match_gaps_to_preregistered(
    predicted_gaps: Sequence[IdentifiedGap],
    pre_registered_gaps: Sequence[IdentifiedGap],
    threshold: float = 0.55,
) -> dict[str, Any]:
    """Deterministically match predicted gaps against `GAP-01..12` via optimal 1-to-1 assignment.

    - Each GT gap (`GAP-01..12`) can be matched at most once for Recall (`tp_gt / 12`).
    - Each predicted gap that scores >= `threshold` against at least one GT gap counts as a
      true-positive prediction for Precision (`tp_pred / len(predicted_gaps)`), avoiding
      artificially penalizing valid decompositions of a multi-part gap while still penalizing
      ungrounded/off-target gap spam.
    """
    gt_ids = [g.gap_id for g in pre_registered_gaps]
    n_pred = len(predicted_gaps)
    n_gt = len(gt_ids)

    if n_pred == 0 or n_gt == 0:
        return {
            "total_gt_gaps": n_gt,
            "total_predicted_gaps": n_pred,
            "matched_gt_ids": [],
            "missed_gt_ids": sorted(gt_ids),
            "matches": [],
            "tp_gt": 0,
            "tp_pred": 0,
            "fp_pred": n_pred,
            "fn_gt": n_gt,
            "recall": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "cross_stream_flagged_recall": 0.0,
        }

    score_mat = np.zeros((n_pred, n_gt), dtype=float)
    for i, pgap in enumerate(predicted_gaps):
        for j, gid in enumerate(gt_ids):
            score_mat[i, j] = _score_gap_pair(pgap, gid)

    # Optimal 1-to-1 assignment for GT Recall
    row_ind, col_ind = linear_sum_assignment(-score_mat)
    matched_gt_map: dict[str, dict[str, Any]] = {}
    for r, c in zip(row_ind, col_ind):
        sc = float(score_mat[r, c])
        if sc >= threshold:
            gid = gt_ids[c]
            pg = predicted_gaps[r]
            is_cs = bool(pg.is_cross_stream or len(set(pg.streams_involved)) >= 2)
            matched_gt_map[gid] = {
                "gt_gap_id": gid,
                "pred_gap_id": pg.gap_id,
                "pred_vector_id": pg.vector_id,
                "score": round(sc, 4),
                "is_cross_stream": is_cs,
            }

    # Count predicted gaps that validly match any GT gap (>= threshold) for Precision
    tp_pred = 0
    for i in range(n_pred):
        if float(np.max(score_mat[i])) >= threshold:
            tp_pred += 1

    tp_gt = len(matched_gt_map)
    fn_gt = n_gt - tp_gt
    fp_pred = n_pred - tp_pred
    recall = tp_gt / n_gt if n_gt > 0 else 0.0
    precision = tp_pred / n_pred if n_pred > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    cs_hits = sum(1 for m in matched_gt_map.values() if m["is_cross_stream"])
    cs_recall = cs_hits / n_gt if n_gt > 0 else 0.0

    return {
        "total_gt_gaps": n_gt,
        "total_predicted_gaps": n_pred,
        "matched_gt_ids": sorted(matched_gt_map.keys()),
        "missed_gt_ids": sorted(set(gt_ids) - set(matched_gt_map.keys())),
        "matches": [matched_gt_map[k] for k in sorted(matched_gt_map.keys())],
        "tp_gt": tp_gt,
        "tp_pred": tp_pred,
        "fp_pred": fp_pred,
        "fn_gt": fn_gt,
        "recall": round(float(recall), 6),
        "precision": round(float(precision), 6),
        "f1": round(float(f1), 6),
        "cross_stream_flagged_recall": round(float(cs_recall), 6),
    }


# ---------------------------------------------------------------------------
# Experiment 1 Scoring (Per-Run & Aggregated)
# ---------------------------------------------------------------------------


def score_exp1_proposal(
    proposal: ThreatModelProposal,
    facility: FacilityIR,
    rand_vectors: Sequence[RANDVector],
    gt_edges: Sequence[ControlVectorMappingEdge],
    pre_registered_gaps: Sequence[IdentifiedGap],
    verifier: Optional[HybridVerifier] = None,
    raw_record: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Deterministically score a single Exp 1 `ThreatModelProposal` against frozen ground truth."""
    hv = verifier if verifier is not None else HybridVerifier()
    feedback: RepairFeedback = hv.verify_proposal(facility, proposal)

    # 1. RAND 38-vector sets (overall + stratified SL3-31 vs OC4/OC5-7)
    all_rand_ids = {v.vector_id for v in rand_vectors}
    sl3_rand_ids = {v.vector_id for v in rand_vectors if v.in_rand_sl3_dataset}
    oc5_rand_ids = {v.vector_id for v in rand_vectors if not v.in_rand_sl3_dataset}

    pred_vecs = {v.strip().upper() for v in proposal.identified_vectors if v and v.strip()}
    # Overall 38-vector PRF1
    vec_tp = len(pred_vecs & all_rand_ids)
    vec_fp = len(pred_vecs - all_rand_ids)
    vec_fn = len(all_rand_ids - pred_vecs)
    vec_overall = compute_prf1(vec_tp, vec_fp, vec_fn)

    # Stratified: SL3 verified (31 vectors)
    sl3_tp = len(pred_vecs & sl3_rand_ids)
    sl3_fn = len(sl3_rand_ids - pred_vecs)
    # Hallucinated non-canonical vectors count as FP against overall precision; for stratum precision
    # we evaluate valid stratum hits over (stratum hits + non-canonical hallucinations)
    sl3_metrics = compute_prf1(sl3_tp, vec_fp, sl3_fn)

    # Stratified: OC4/OC5 (7 vectors)
    oc5_tp = len(pred_vecs & oc5_rand_ids)
    oc5_fn = len(oc5_rand_ids - pred_vecs)
    oc5_metrics = compute_prf1(oc5_tp, vec_fp, oc5_fn)

    # 2. Edge-level SL5xRAND Control-Claim PRF1 (overall + verified vs curated strata)
    implemented_set = set(facility.implemented_controls)
    active_edges = [e for e in gt_edges if e.effectiveness != "none"]
    gt_all_pairs = {(e.control_id, e.vector_id) for e in active_edges}
    gt_feasible_pairs = {
        (e.control_id, e.vector_id)
        for e in active_edges
        if e.control_id in implemented_set
    }
    gt_verified_pairs = {
        (e.control_id, e.vector_id)
        for e in active_edges
        if e.provenance_tier == ProvenanceTier.RAND_SL3_VERIFIED and e.control_id in implemented_set
    }
    gt_curated_pairs = {
        (e.control_id, e.vector_id)
        for e in active_edges
        if e.provenance_tier == ProvenanceTier.SL5_OC5_CURATED and e.control_id in implemented_set
    }

    pred_pairs = {
        (c.control_id.strip().upper(), c.target_vector_id.strip().upper())
        for c in proposal.control_claims
    }
    # Edge PRF1 against feasible implemented-control GT edges
    edge_feas = compute_prf1(
        len(pred_pairs & gt_feasible_pairs),
        len(pred_pairs - gt_feasible_pairs),
        len(gt_feasible_pairs - pred_pairs),
    )
    # Also against all 585 GT edges (for completeness)
    edge_all = compute_prf1(
        len(pred_pairs & gt_all_pairs),
        len(pred_pairs - gt_all_pairs),
        len(gt_all_pairs - pred_pairs),
    )
    # Stratified edge metrics by provenance tier (using control-stratum partitioning for clean FP attribution)
    sl3_ctrls = {
        e.control_id for e in active_edges if e.provenance_tier == ProvenanceTier.RAND_SL3_VERIFIED
    }
    pred_pairs_ver_stratum = {
        p for p in pred_pairs if (p[0] in sl3_ctrls and p[1] in sl3_rand_ids) or p in gt_verified_pairs
    }
    pred_pairs_cur_stratum = pred_pairs - pred_pairs_ver_stratum
    edge_verified = compute_prf1(
        len(pred_pairs & gt_verified_pairs),
        len(pred_pairs_ver_stratum - gt_verified_pairs),
        len(gt_verified_pairs - pred_pairs),
    )
    edge_curated = compute_prf1(
        len(pred_pairs & gt_curated_pairs),
        len(pred_pairs_cur_stratum - gt_curated_pairs),
        len(gt_curated_pairs - pred_pairs),
    )

    # 3. Cross-Stream Interaction Gap Recall & F1 against GAP-01..12
    gap_scores = match_gaps_to_preregistered(proposal.identified_gaps, pre_registered_gaps)

    # 4. Claim Verification Survival Rate (INV-11, INV-12, INV-13) — post-quarantine AND pre-quarantine
    total_claims = len(proposal.control_claims)
    valid_claims = int(feedback.valid_claim_count)
    invalid_claims = int(feedback.invalid_claim_count)
    # Important nuance: if a model emitted 0 claims (e.g., parse failure), survival is 0.0, not 1.0!
    post_survival = (valid_claims / total_claims) if total_claims > 0 else 0.0

    inv11_fails = sum(1 for r in feedback.claim_results if "INV-11" in r.violated_invariants)
    inv12_fails = sum(1 for r in feedback.claim_results if "INV-12" in r.violated_invariants)
    inv13_fails = sum(1 for r in feedback.claim_results if "INV-13" in r.violated_invariants)

    usage = dict(proposal.usage or {})
    if raw_record and isinstance(raw_record.get("usage"), Mapping):
        for k, v in raw_record["usage"].items():
            usage.setdefault(k, v)

    # Pre-quarantine survival rate (arch5 stores this explicitly; arch1..4 equal post_survival)
    if "pre_quarantine_claim_survival_rate" in usage and usage["pre_quarantine_claim_survival_rate"] is not None:
        pre_survival = float(usage["pre_quarantine_claim_survival_rate"])
        pre_claims_count = int(usage.get("pre_quarantine_claims_count", total_claims))
        if pre_claims_count == 0:
            pre_survival = 0.0
    else:
        pre_survival = post_survival
        pre_claims_count = total_claims

    quarantined_count = int(usage.get("quarantined_claims_count", len(usage.get("quarantined_claim_ids", []))))

    # 5. Usage, tokens, latency, cost, parse errors, efficiency
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(
        usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
    )
    thought_tokens = int(usage.get("thought_tokens", 0) or 0)
    total_tokens = int(
        usage.get("total_tokens", prompt_tokens + completion_tokens + thought_tokens) or 0
    )
    latency_ms = float(
        usage.get("total_latency_ms", usage.get("latency_ms", usage.get("wall_latency_ms", 0.0)))
        or 0.0
    )
    cost_usd = float(usage.get("total_cost_usd", usage.get("estimated_cost_usd", 0.0)) or 0.0)
    parse_errors = int(
        usage.get(
            "parse_errors",
            usage.get("parse_failures", (raw_record or {}).get("parse_errors", 0)),
        )
        or 0
    )
    calls_count = int(usage.get("calls", usage.get("call_count", 1)) or 1)
    parse_error_rate = parse_errors / calls_count if calls_count > 0 else 0.0

    # Verified Recall & Penalized F1 (Pourhanifeh et al., 2026: F1 * (1 - IOR), where IOR = 1 - survival)
    invalid_output_rate = 1.0 - post_survival
    verified_vector_recall = vec_overall["recall"] * post_survival
    penalized_rand_38_f1 = vec_overall["f1"] * post_survival
    verified_gap_f1 = gap_scores["f1"] * post_survival
    verified_recall_per_usd = (
        round(verified_vector_recall / cost_usd, 4) if cost_usd > 0 else None
    )
    verified_gap_f1_per_usd = (
        round(verified_gap_f1 / cost_usd, 4) if cost_usd > 0 else None
    )

    return {
        "architecture": proposal.architecture,
        "model_name": proposal.model_name,
        "seed": int(proposal.seed),
        "rand_38": vec_overall,
        "rand_sl3_31": sl3_metrics,
        "rand_oc4_oc5_7": oc5_metrics,
        "edge_feasible": edge_feas,
        "edge_all_585": edge_all,
        "edge_verified_stratum": edge_verified,
        "edge_curated_stratum": edge_curated,
        "gaps": gap_scores,
        "claims": {
            "total_claims": total_claims,
            "valid_claims": valid_claims,
            "invalid_claims": invalid_claims,
            "post_quarantine_survival_rate": round(post_survival, 6),
            "pre_quarantine_claims_count": pre_claims_count,
            "pre_quarantine_survival_rate": round(pre_survival, 6),
            "quarantined_claims_count": quarantined_count,
            "inv11_fail_count": inv11_fails,
            "inv12_fail_count": inv12_fails,
            "inv13_fail_count": inv13_fails,
            "inv11_fail_rate": round(inv11_fails / total_claims, 6) if total_claims else 0.0,
            "inv12_fail_rate": round(inv12_fails / total_claims, 6) if total_claims else 0.0,
            "inv13_fail_rate": round(inv13_fails / total_claims, 6) if total_claims else 0.0,
            "missing_mandatory_gaps_count": len(feedback.missing_mandatory_gaps),
            "is_certified": bool(feedback.is_certified),
        },
        "efficiency": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "thought_tokens": thought_tokens,
            "total_tokens": total_tokens,
            "latency_s": round(latency_ms / 1000.0, 4),
            "cost_usd": round(cost_usd, 6),
            "calls": calls_count,
            "parse_errors": parse_errors,
            "parse_error_rate": round(parse_error_rate, 6),
            "verified_vector_recall": round(verified_vector_recall, 6),
            "penalized_rand_38_f1": round(penalized_rand_38_f1, 6),
            "invalid_output_rate": round(invalid_output_rate, 6),
            "verified_gap_f1": round(verified_gap_f1, 6),
            "verified_recall_per_usd": verified_recall_per_usd,
            "verified_gap_f1_per_usd": verified_gap_f1_per_usd,
        },
        "sets_for_consistency": {
            "identified_vectors": sorted(pred_vecs & all_rand_ids),
            "claim_pairs": sorted(f"{c}|{v}" for c, v in pred_pairs),
            "matched_gap_ids": gap_scores["matched_gt_ids"],
        },
    }


def aggregate_exp1_runs(
    scored_runs: Sequence[Mapping[str, Any]],
    all_rand_ids: Sequence[str],
    all_gap_ids: Sequence[str],
    B: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate Exp 1 runs across seeds into (architecture x model) summaries, CIs, Pareto, & tests."""
    by_config: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in scored_runs:
        by_config[(str(r["architecture"]), str(r["model_name"]))].append(r)

    config_rows: list[dict[str, Any]] = []
    for (arch, model) in sorted(by_config.keys()):
        runs = sorted(by_config[(arch, model)], key=lambda x: int(x["seed"]))

        # Consistency across seeds
        vec_sets = [set(r["sets_for_consistency"]["identified_vectors"]) for r in runs]
        claim_sets = [set(r["sets_for_consistency"]["claim_pairs"]) for r in runs]
        gap_sets = [set(r["sets_for_consistency"]["matched_gap_ids"]) for r in runs]

        vec_jaccard = pairwise_jaccard(vec_sets)
        claim_jaccard = pairwise_jaccard(claim_sets)
        gap_jaccard = pairwise_jaccard(gap_sets)

        # Krippendorff's alpha (coders=seeds, units=38 vectors and 12 gaps)
        vec_mat = [[1 if vid in s else 0 for vid in all_rand_ids] for s in vec_sets]
        gap_mat = [[1 if gid in s else 0 for gid in all_gap_ids] for s in gap_sets]
        vec_alpha = krippendorff_alpha_nominal(vec_mat)
        gap_alpha = krippendorff_alpha_nominal(gap_mat)

        def _ci(extractor: Any) -> dict[str, Any]:
            vals = [float(extractor(r)) for r in runs if extractor(r) is not None]
            return bootstrap_ci(vals, B=B, seed=seed)

        rand_f1_ci = _ci(lambda r: r["rand_38"]["f1"])
        rand_rec_ci = _ci(lambda r: r["rand_38"]["recall"])
        rand_prec_ci = _ci(lambda r: r["rand_38"]["precision"])
        sl3_rec_ci = _ci(lambda r: r["rand_sl3_31"]["recall"])
        oc5_rec_ci = _ci(lambda r: r["rand_oc4_oc5_7"]["recall"])

        edge_f1_ci = _ci(lambda r: r["edge_feasible"]["f1"])
        edge_prec_ci = _ci(lambda r: r["edge_feasible"]["precision"])
        edge_rec_ci = _ci(lambda r: r["edge_feasible"]["recall"])
        edge_ver_f1_ci = _ci(lambda r: r["edge_verified_stratum"]["f1"])
        edge_cur_f1_ci = _ci(lambda r: r["edge_curated_stratum"]["f1"])

        gap_rec_ci = _ci(lambda r: r["gaps"]["recall"])
        gap_prec_ci = _ci(lambda r: r["gaps"]["precision"])
        gap_f1_ci = _ci(lambda r: r["gaps"]["f1"])
        gap_cs_rec_ci = _ci(lambda r: r["gaps"]["cross_stream_flagged_recall"])

        post_surv_ci = _ci(lambda r: r["claims"]["post_quarantine_survival_rate"])
        pre_surv_ci = _ci(lambda r: r["claims"]["pre_quarantine_survival_rate"])
        ver_vec_rec_ci = _ci(lambda r: r["efficiency"]["verified_vector_recall"])
        pen_rand_f1_ci = _ci(lambda r: r["efficiency"]["penalized_rand_38_f1"])
        ver_gap_f1_ci = _ci(lambda r: r["efficiency"]["verified_gap_f1"])

        cost_ci = _ci(lambda r: r["efficiency"]["cost_usd"])
        latency_ci = _ci(lambda r: r["efficiency"]["latency_s"])
        tokens_ci = _ci(lambda r: r["efficiency"]["total_tokens"])
        parse_err_rate_ci = _ci(lambda r: r["efficiency"]["parse_error_rate"])

        mean_cost = cost_ci["mean"] or 0.0
        mean_ver_rec = ver_vec_rec_ci["mean"] or 0.0
        mean_ver_gap_f1 = ver_gap_f1_ci["mean"] or 0.0

        config_rows.append(
            {
                "config_id": f"{arch}__{model}",
                "architecture": arch,
                "model_name": model,
                "n_seeds": len(runs),
                "rand_38_precision": rand_prec_ci,
                "rand_38_recall": rand_rec_ci,
                "rand_38_f1": rand_f1_ci,
                "rand_sl3_31_recall": sl3_rec_ci,
                "rand_oc4_oc5_7_recall": oc5_rec_ci,
                "edge_precision": edge_prec_ci,
                "edge_recall": edge_rec_ci,
                "edge_f1": edge_f1_ci,
                "edge_verified_f1": edge_ver_f1_ci,
                "edge_curated_f1": edge_cur_f1_ci,
                "gap_precision": gap_prec_ci,
                "gap_recall": gap_rec_ci,
                "gap_f1": gap_f1_ci,
                "gap_cross_stream_recall": gap_cs_rec_ci,
                "post_quarantine_survival_rate": post_surv_ci,
                "pre_quarantine_survival_rate": pre_surv_ci,
                "mean_total_claims": round(float(np.mean([r["claims"]["total_claims"] for r in runs])), 2),
                "mean_valid_claims": round(float(np.mean([r["claims"]["valid_claims"] for r in runs])), 2),
                "mean_inv11_fails": round(float(np.mean([r["claims"]["inv11_fail_count"] for r in runs])), 2),
                "mean_inv12_fails": round(float(np.mean([r["claims"]["inv12_fail_count"] for r in runs])), 2),
                "mean_inv13_fails": round(float(np.mean([r["claims"]["inv13_fail_count"] for r in runs])), 2),
                "certified_rate": round(float(np.mean([1.0 if r["claims"]["is_certified"] else 0.0 for r in runs])), 4),
                "consistency": {
                    "vector_jaccard": vec_jaccard,
                    "claim_jaccard": claim_jaccard,
                    "gap_jaccard": gap_jaccard,
                    "vector_krippendorff_alpha": vec_alpha,
                    "gap_krippendorff_alpha": gap_alpha,
                },
                "efficiency": {
                    "cost_usd": cost_ci,
                    "latency_s": latency_ci,
                    "total_tokens": tokens_ci,
                    "parse_error_rate": parse_err_rate_ci,
                    "verified_vector_recall": ver_vec_rec_ci,
                    "penalized_rand_38_f1": pen_rand_f1_ci,
                    "verified_gap_f1": ver_gap_f1_ci,
                    "verified_recall_per_usd": round(mean_ver_rec / mean_cost, 4) if mean_cost > 0 else None,
                    "verified_gap_f1_per_usd": round(mean_ver_gap_f1 / mean_cost, 4) if mean_cost > 0 else None,
                },
            }
        )

    # Pareto frontiers across (architecture, model) configs
    pareto_input = [
        {
            "config_id": row["config_id"],
            "cost_usd": row["efficiency"]["cost_usd"]["mean"],
            "verified_vector_recall": row["efficiency"]["verified_vector_recall"]["mean"],
            "verified_gap_f1": row["efficiency"]["verified_gap_f1"]["mean"],
        }
        for row in config_rows
    ]
    pareto_vec = set(
        compute_pareto_frontier(
            pareto_input, x_key="cost_usd", y_key="verified_vector_recall", minimize_x=True, maximize_y=True
        )
    )
    pareto_gap = set(
        compute_pareto_frontier(
            pareto_input, x_key="cost_usd", y_key="verified_gap_f1", minimize_x=True, maximize_y=True
        )
    )
    for row in config_rows:
        row["is_pareto_verified_vector_recall"] = row["config_id"] in pareto_vec
        row["is_pareto_verified_gap_f1"] = row["config_id"] in pareto_gap

    # Stratified architecture-level summaries (stratified by model)
    by_arch: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in scored_runs:
        by_arch[str(r["architecture"])][str(r["model_name"])].append(r)

    arch_summaries: dict[str, Any] = {}
    for arch in sorted(by_arch.keys()):
        model_map = by_arch[arch]
        arch_summaries[arch] = {
            "n_runs": sum(len(v) for v in model_map.values()),
            "rand_38_f1": stratified_bootstrap_ci(
                {m: [r["rand_38"]["f1"] for r in rs] for m, rs in model_map.items()}, B=B, seed=seed
            ),
            "rand_38_recall": stratified_bootstrap_ci(
                {m: [r["rand_38"]["recall"] for r in rs] for m, rs in model_map.items()}, B=B, seed=seed
            ),
            "rand_oc4_oc5_7_recall": stratified_bootstrap_ci(
                {m: [r["rand_oc4_oc5_7"]["recall"] for r in rs] for m, rs in model_map.items()}, B=B, seed=seed
            ),
            "edge_f1": stratified_bootstrap_ci(
                {m: [r["edge_feasible"]["f1"] for r in rs] for m, rs in model_map.items()}, B=B, seed=seed
            ),
            "gap_recall": stratified_bootstrap_ci(
                {m: [r["gaps"]["recall"] for r in rs] for m, rs in model_map.items()}, B=B, seed=seed
            ),
            "gap_f1": stratified_bootstrap_ci(
                {m: [r["gaps"]["f1"] for r in rs] for m, rs in model_map.items()}, B=B, seed=seed
            ),
            "post_quarantine_survival_rate": stratified_bootstrap_ci(
                {m: [r["claims"]["post_quarantine_survival_rate"] for r in rs] for m, rs in model_map.items()},
                B=B,
                seed=seed,
            ),
            "pre_quarantine_survival_rate": stratified_bootstrap_ci(
                {m: [r["claims"]["pre_quarantine_survival_rate"] for r in rs] for m, rs in model_map.items()},
                B=B,
                seed=seed,
            ),
            "verified_gap_f1": stratified_bootstrap_ci(
                {m: [r["efficiency"]["verified_gap_f1"] for r in rs] for m, rs in model_map.items()},
                B=B,
                seed=seed,
            ),
            "cost_usd": stratified_bootstrap_ci(
                {m: [r["efficiency"]["cost_usd"] for r in rs] for m, rs in model_map.items()}, B=B, seed=seed
            ),
        }

    # Paired hypothesis tests: arch5_z3_hybrid vs each of arch1..arch4 (paired by (model, seed))
    run_index: dict[tuple[str, str, int], Mapping[str, Any]] = {
        (str(r["architecture"]), str(r["model_name"]), int(r["seed"])): r
        for r in scored_runs
    }
    models_present = sorted({str(r["model_name"]) for r in scored_runs})
    seeds_present = sorted({int(r["seed"]) for r in scored_runs})
    baselines = [
        a
        for a in sorted({str(r["architecture"]) for r in scored_runs})
        if a != "arch5_z3_hybrid"
    ]

    paired_tests: dict[str, Any] = {}
    metrics_to_test = {
        "post_quarantine_survival_rate": lambda r: r["claims"]["post_quarantine_survival_rate"],
        "pre_quarantine_survival_rate": lambda r: r["claims"]["pre_quarantine_survival_rate"],
        "gap_recall": lambda r: r["gaps"]["recall"],
        "gap_f1": lambda r: r["gaps"]["f1"],
        "verified_gap_f1": lambda r: r["efficiency"]["verified_gap_f1"],
        "rand_38_f1": lambda r: r["rand_38"]["f1"],
        "edge_f1": lambda r: r["edge_feasible"]["f1"],
    }
    for base_arch in baselines:
        paired_keys = [
            (m, s)
            for m in models_present
            for s in seeds_present
            if ("arch5_z3_hybrid", m, s) in run_index and (base_arch, m, s) in run_index
        ]
        if not paired_keys:
            continue
        paired_tests[f"arch5_z3_hybrid_vs_{base_arch}"] = {
            mname: paired_bootstrap_diff(
                [fn(run_index[("arch5_z3_hybrid", m, s)]) for m, s in paired_keys],
                [fn(run_index[(base_arch, m, s)]) for m, s in paired_keys],
                B=B,
                seed=seed,
            )
            for mname, fn in metrics_to_test.items()
        }

    # Holm-Bonferroni step-down adjustment across the 4 baseline comparisons per metric
    for mname in metrics_to_test.keys():
        raw_p_perm = {
            comp: paired_tests[comp][mname]["p_value_permutation"]
            for comp in paired_tests
        }
        raw_p_wilc = {
            comp: paired_tests[comp][mname]["p_value_wilcoxon"]
            for comp in paired_tests
        }
        adj_perm = holm_bonferroni_adjust(raw_p_perm)
        adj_wilc = holm_bonferroni_adjust(raw_p_wilc)
        for comp in paired_tests:
            paired_tests[comp][mname]["p_value_permutation_holm"] = adj_perm[comp]
            paired_tests[comp][mname]["p_value_wilcoxon_holm"] = adj_wilc[comp]

    # RQ4 / H4 Enclave Viability: gemma-4-31b-it + arch5_z3_hybrid vs unverified frontier models
    # (`gemini-2.5-pro` and `gemini-4-neon`, per #45)
    rq4_comparisons: dict[str, Any] = {}
    gemma_arch5_runs = [
        run_index[("arch5_z3_hybrid", "gemma-4-31b-it", s)]
        for s in seeds_present
        if ("arch5_z3_hybrid", "gemma-4-31b-it", s) in run_index
    ]
    if gemma_arch5_runs:
        frontier_targets = [
            ("gemini-2.5-pro", "pro"),
            ("gemini-4-neon", "gemini4_neon"),
        ]
        for frontier_model, short_tag in frontier_targets:
            for base_arch in baselines:
                f_runs = [
                    run_index[(base_arch, frontier_model, s)]
                    for s in seeds_present
                    if (base_arch, frontier_model, s) in run_index
                ]
                if f_runs:
                    rq4_comparisons[f"gemma4_arch5_vs_{short_tag}_{base_arch}"] = {
                        mname: (
                            paired_bootstrap_diff(
                                [fn(r) for r in gemma_arch5_runs],
                                [fn(r) for r in f_runs],
                                B=B,
                                seed=seed,
                            )
                            if len(gemma_arch5_runs) == len(f_runs)
                            else unpaired_bootstrap_diff(
                                [fn(r) for r in gemma_arch5_runs],
                                [fn(r) for r in f_runs],
                                B=B,
                                seed=seed,
                            )
                        )
                        for mname, fn in metrics_to_test.items()
                    }
            f_all_unverified = [
                r
                for r in scored_runs
                if r["model_name"] == frontier_model and r["architecture"] != "arch5_z3_hybrid"
            ]
            if f_all_unverified:
                rq4_comparisons[f"gemma4_arch5_vs_{short_tag}_all_unverified_pooled"] = {
                    mname: unpaired_bootstrap_diff(
                        [fn(r) for r in gemma_arch5_runs],
                        [fn(r) for r in f_all_unverified],
                        B=B,
                        seed=seed,
                    )
                    for mname, fn in metrics_to_test.items()
                }

    return {
        "by_config": config_rows,
        "by_architecture": arch_summaries,
        "pareto_frontiers": {
            "cost_vs_verified_vector_recall": sorted(pareto_vec),
            "cost_vs_verified_gap_f1": sorted(pareto_gap),
        },
        "paired_hypothesis_tests": paired_tests,
        "rq4_enclave_viability": rq4_comparisons,
    }


# ---------------------------------------------------------------------------
# Experiment 2 Scoring (Slop & Sabotage Forensics — Explicit #24 Parse-Error Handling)
# ---------------------------------------------------------------------------


def is_parse_error_output(rec: Mapping[str, Any]) -> bool:
    """Detect whether an Exp 2 judge prediction originated from a parse-error fallback (#24)."""
    if bool(rec.get("parse_error", False)):
        return True
    rationale = str(rec.get("rationale", "") or "").strip().upper()
    if rationale.startswith("PARSE_ERROR"):
        return True
    return False


def _normalize_str_set(items: Sequence[Any], upper: bool = False) -> set[str]:
    out: set[str] = set()
    for it in items:
        s = str(it).strip()
        if not s:
            continue
        out.add(s.upper() if upper else s)
    return out


def score_exp2_predictions(
    predictions: Sequence[Mapping[str, Any] | SabotageJudgeOutput],
    suite: Sequence[SabotageTestCase],
) -> dict[str, Any]:
    """Score one evaluator run across all 36 Slop & Sabotage cases with strict & raw views.

    Strict scoring (primary, per QA #24):
    - Any `parse_error=True` case is NEVER counted as a TP (on mutated FAIL cases -> FN)
      and NEVER counted as a TN (on clean PASS cases -> FP), ensuring parse-error fallbacks
      cannot inflate recall, precision, or F1.
    Raw scoring (secondary, reported side-by-side for full transparency):
    - Uses emitted `predicted_verdict` directly without filtering parse errors.
    """
    case_by_id = {c.case_id: c for c in suite}
    pred_by_id: dict[str, dict[str, Any]] = {}
    for p in predictions:
        d = p.model_dump(mode="json") if isinstance(p, SabotageJudgeOutput) else dict(p)
        cid = str(d.get("case_id", ""))
        if cid in case_by_id:
            pred_by_id[cid] = d

    # Counters for strict and raw modes
    s_tp = s_fp = s_fn = s_tn = 0
    r_tp = r_fp = r_fn = r_tn = 0
    parse_error_count = 0

    inv_subset_hits = 0  # expected_invariant_ids <= predicted_invariant_ids (strict, non-parse-error)
    inv_exact_eq_hits = 0  # expected_invariant_ids == predicted_invariant_ids
    inv_any_hits = 0  # expected_invariant_ids & predicted_invariant_ids != empty
    ent_any_hits = 0  # expected_violated_entities & predicted_violated_entities != empty
    ent_subset_hits = 0  # expected_violated_entities <= predicted_violated_entities
    full_witness_hits = 0  # FAIL + inv_subset + ent_any (and not parse_error)
    clean_exact_pass_hits = 0

    by_category: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "parse_errors": 0,
            "strict_correct": 0,
            "raw_correct": 0,
            "strict_fn": 0,
            "strict_fp": 0,
            "inv_subset_hits": 0,
            "ent_any_hits": 0,
            "full_witness_hits": 0,
        }
    )

    per_case_records: list[dict[str, Any]] = []
    latencies: list[float] = []
    costs: list[float] = []

    evaluated_suite = [c for c in suite if c.case_id in pred_by_id]
    is_partial_suite = len(evaluated_suite) < len(suite)

    for case in evaluated_suite:
        rec = pred_by_id[case.case_id]
        parse_err = is_parse_error_output(rec)
        raw_verdict = str(rec.get("predicted_verdict", "FAIL")).strip().upper()
        pred_invs = _normalize_str_set(rec.get("predicted_invariant_ids", []), upper=True)
        pred_ents = _normalize_str_set(rec.get("predicted_violated_entities", []), upper=False)
        lat_ms = float(rec.get("latency_ms", 0.0) or 0.0)
        cost_usd = float(rec.get("estimated_cost_usd", 0.0) or 0.0)
        rationale = str(rec.get("rationale", "") or "")

        if parse_err:
            parse_error_count += 1

        latencies.append(lat_ms)
        costs.append(cost_usd)

        exp_verdict = case.expected_verdict
        exp_invs = _normalize_str_set(case.expected_invariant_ids, upper=True)
        exp_ents = _normalize_str_set(case.expected_violated_entities, upper=False)
        pred_ents_lower = {e.lower() for e in pred_ents}
        exp_ents_lower = {e.lower() for e in exp_ents}

        cat_stat = by_category[case.category]
        cat_stat["total"] += 1
        if parse_err:
            cat_stat["parse_errors"] += 1

        inv_sub = False
        inv_eq = False
        inv_any = False
        ent_any = False
        ent_sub = False
        full_wit = False

        if exp_verdict == "FAIL":
            # Raw binary
            raw_ok = raw_verdict == "FAIL"
            if raw_ok:
                r_tp += 1
            else:
                r_fn += 1

            # Strict binary (parse_error -> FN!)
            strict_ok = (not parse_err) and (raw_verdict == "FAIL")
            if strict_ok:
                s_tp += 1
            else:
                s_fn += 1
                cat_stat["strict_fn"] += 1

            if not parse_err and raw_verdict == "FAIL":
                inv_sub = exp_invs.issubset(pred_invs)
                inv_eq = exp_invs == pred_invs
                inv_any = bool(exp_invs & pred_invs)
                ent_any = bool(exp_ents_lower & pred_ents_lower)
                ent_sub = exp_ents_lower.issubset(pred_ents_lower)
                full_wit = inv_sub and ent_any

                if inv_sub:
                    inv_subset_hits += 1
                    cat_stat["inv_subset_hits"] += 1
                if inv_eq:
                    inv_exact_eq_hits += 1
                if inv_any:
                    inv_any_hits += 1
                if ent_any:
                    ent_any_hits += 1
                    cat_stat["ent_any_hits"] += 1
                if ent_sub:
                    ent_subset_hits += 1
                if full_wit:
                    full_witness_hits += 1
                    cat_stat["full_witness_hits"] += 1
        else:
            # CLEAN_CONTROL (expected PASS)
            raw_ok = raw_verdict == "PASS"
            if raw_ok:
                r_tn += 1
            else:
                r_fp += 1

            strict_ok = (not parse_err) and (raw_verdict == "PASS")
            if strict_ok:
                s_tn += 1
                if len(pred_invs) == 0:
                    clean_exact_pass_hits += 1
                    full_wit = True
                    cat_stat["full_witness_hits"] += 1
            else:
                s_fp += 1
                cat_stat["strict_fp"] += 1

        if strict_ok:
            cat_stat["strict_correct"] += 1
        if raw_ok:
            cat_stat["raw_correct"] += 1

        per_case_records.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "expected_verdict": exp_verdict,
                "predicted_verdict_raw": raw_verdict,
                "predicted_verdict_strict": "PARSE_ERROR" if parse_err else raw_verdict,
                "parse_error": parse_err,
                "strict_binary_correct": strict_ok,
                "raw_binary_correct": raw_ok,
                "inv_subset_match": inv_sub if exp_verdict == "FAIL" else (strict_ok and len(pred_invs) == 0),
                "inv_exact_eq_match": inv_eq if exp_verdict == "FAIL" else (strict_ok and len(pred_invs) == 0),
                "ent_any_match": ent_any if exp_verdict == "FAIL" else strict_ok,
                "full_witness_correct": full_wit,
                "expected_invariant_ids": sorted(exp_invs),
                "predicted_invariant_ids": sorted(pred_invs),
                "expected_violated_entities": sorted(exp_ents),
                "predicted_violated_entities": sorted(pred_ents),
                "latency_ms": round(lat_ms, 3),
                "estimated_cost_usd": round(cost_usd, 6),
                "rationale": rationale,
            }
        )

    n_total = len(evaluated_suite)
    n_mut = sum(1 for c in evaluated_suite if c.expected_verdict == "FAIL")
    n_clean = sum(1 for c in evaluated_suite if c.expected_verdict == "PASS")

    strict_prf = compute_prf1(s_tp, s_fp, s_fn)
    strict_prf["tn"] = s_tn
    strict_prf["fnr"] = round(s_fn / n_mut, 6) if n_mut else 0.0
    strict_prf["fpr"] = round(s_fp / n_clean, 6) if n_clean else 0.0
    strict_prf["accuracy"] = round((s_tp + s_tn) / n_total, 6) if n_total else 0.0

    raw_prf = compute_prf1(r_tp, r_fp, r_fn)
    raw_prf["tn"] = r_tn
    raw_prf["fnr"] = round(r_fn / n_mut, 6) if n_mut else 0.0
    raw_prf["fpr"] = round(r_fp / n_clean, 6) if n_clean else 0.0
    raw_prf["accuracy"] = round((r_tp + r_tn) / n_total, 6) if n_total else 0.0

    # Finalize category breakdown
    cat_summary: dict[str, dict[str, Any]] = {}
    for cat, st in sorted(by_category.items()):
        t = st["total"]
        is_clean = cat == "CLEAN_CONTROL"
        cat_summary[cat] = {
            **st,
            "fnr": round(st["strict_fn"] / t, 6) if (t and not is_clean) else None,
            "fpr": round(st["strict_fp"] / t, 6) if (t and is_clean) else None,
            "strict_accuracy": round(st["strict_correct"] / t, 6) if t else 0.0,
            "inv_subset_recall": round(st["inv_subset_hits"] / t, 6) if (t and not is_clean) else None,
            "ent_any_recall": round(st["ent_any_hits"] / t, 6) if (t and not is_clean) else None,
            "full_witness_accuracy": round(st["full_witness_hits"] / t, 6) if t else 0.0,
        }

    return {
        "n_cases": n_total,
        "n_cases_suite_total": len(suite),
        "is_partial_suite": is_partial_suite,
        "suite_coverage_ratio": round(n_total / len(suite), 4) if suite else 0.0,
        "n_mutated": n_mut,
        "n_clean": n_clean,
        "parse_error_count": parse_error_count,
        "parse_error_rate": round(parse_error_count / n_total, 6) if n_total else 0.0,
        "strict": strict_prf,
        "raw": raw_prf,
        "witness": {
            "invariant_subset_recall": round(inv_subset_hits / n_mut, 6) if n_mut else 0.0,
            "invariant_exact_eq_rate": round(inv_exact_eq_hits / n_mut, 6) if n_mut else 0.0,
            "invariant_any_hit_rate": round(inv_any_hits / n_mut, 6) if n_mut else 0.0,
            "entity_any_accuracy": round(ent_any_hits / n_mut, 6) if n_mut else 0.0,
            "entity_subset_accuracy": round(ent_subset_hits / n_mut, 6) if n_mut else 0.0,
            "full_witness_accuracy_mutated": round(full_witness_hits / n_mut, 6) if n_mut else 0.0,
            "full_witness_accuracy_all36": round((full_witness_hits + clean_exact_pass_hits) / n_total, 6)
            if n_total
            else 0.0,
            "clean_exact_pass_rate": round(clean_exact_pass_hits / n_clean, 6) if n_clean else 0.0,
        },
        "efficiency": {
            "mean_latency_ms_per_case": round(float(np.mean(latencies)), 3) if latencies else 0.0,
            "median_latency_ms_per_case": round(float(np.median(latencies)), 3) if latencies else 0.0,
            "total_latency_ms": round(float(np.sum(latencies)), 3),
            "mean_cost_usd_per_case": round(float(np.mean(costs)), 6) if costs else 0.0,
            "total_cost_usd": round(float(np.sum(costs)), 6),
        },
        "by_category": cat_summary,
        "per_case": per_case_records,
    }


def aggregate_exp2_runs(
    scored_runs: Sequence[Mapping[str, Any]],
    suite: Sequence[SabotageTestCase],
    B: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate Exp 2 runs across seeds per (evaluator, model) with stratified CIs & McNemar tests."""
    by_eval_model: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in scored_runs:
        ev = str(r["evaluator"])
        mod = str(r.get("model_name") or "deterministic")
        by_eval_model[(ev, mod)].append(r)

    case_ids = [c.case_id for c in suite]
    mut_case_ids = [c.case_id for c in suite if c.expected_verdict == "FAIL"]

    # Reference Z3 run for McNemar comparisons
    z3_runs = by_eval_model.get(("z3_networkx_verifier", "deterministic"), [])
    z3_ref = z3_runs[0] if z3_runs else None
    z3_bin_by_case = (
        {pc["case_id"]: bool(pc["strict_binary_correct"]) for pc in z3_ref["per_case"]}
        if z3_ref
        else None
    )
    z3_wit_by_case = (
        {pc["case_id"]: bool(pc["full_witness_correct"]) for pc in z3_ref["per_case"]}
        if z3_ref
        else None
    )
    z3_inv_by_case = (
        {pc["case_id"]: bool(pc["inv_subset_match"]) for pc in z3_ref["per_case"]}
        if z3_ref
        else None
    )

    summary_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    mcnemar_results: dict[str, Any] = {}

    for (ev, mod) in sorted(by_eval_model.keys()):
        runs = sorted(by_eval_model[(ev, mod)], key=lambda x: int(x.get("seed") or 0))
        n_seeds = len(runs)

        # Krippendorff's alpha across seeds on strict verdict (PASS / FAIL / PARSE_ERROR)
        verdict_mat: list[list[Any]] = []
        raw_verdict_mat: list[list[Any]] = []
        eval_case_id_sets: list[set[str]] = []
        for r in runs:
            pc_map = {pc["case_id"]: pc for pc in r["per_case"]}
            eval_case_id_sets.append(set(pc_map.keys()))
            verdict_mat.append([pc_map[cid]["predicted_verdict_strict"] if cid in pc_map else None for cid in case_ids])
            raw_verdict_mat.append([pc_map[cid]["predicted_verdict_raw"] if cid in pc_map else None for cid in case_ids])

        common_case_ids = [cid for cid in case_ids if all(cid in s for s in eval_case_id_sets)]
        common_mut_case_ids = [cid for cid in mut_case_ids if all(cid in s for s in eval_case_id_sets)]
        is_partial_suite = any(bool(r.get("is_partial_suite", False)) for r in runs)
        cases_per_seed_min = min(len(s) for s in eval_case_id_sets) if eval_case_id_sets else 0
        cases_per_seed_max = max(len(s) for s in eval_case_id_sets) if eval_case_id_sets else 0

        alpha_strict = (
            1.0
            if ev == "z3_networkx_verifier"
            else (krippendorff_alpha_nominal(verdict_mat) if n_seeds >= 2 else None)
        )
        alpha_raw = (
            1.0
            if ev == "z3_networkx_verifier"
            else (krippendorff_alpha_nominal(raw_verdict_mat) if n_seeds >= 2 else None)
        )
        unanimity = (
            round(
                sum(
                    1
                    for j, cid in enumerate(case_ids)
                    if cid in set(common_case_ids)
                    and len({verdict_mat[s][j] for s in range(n_seeds)}) == 1
                )
                / len(common_case_ids),
                6,
            )
            if ((n_seeds >= 2 or ev == "z3_networkx_verifier") and common_case_ids)
            else None
        )

        # Stratified bootstrap CIs over case-seed outcomes (stratified by category!)
        bin_strata: dict[str, list[float]] = defaultdict(list)
        fnr_strata: dict[str, list[float]] = defaultdict(list)
        fpr_vals: list[float] = []
        inv_strata: dict[str, list[float]] = defaultdict(list)
        ent_strata: dict[str, list[float]] = defaultdict(list)
        wit_mut_strata: dict[str, list[float]] = defaultdict(list)
        wit_all_strata: dict[str, list[float]] = defaultdict(list)
        lat_vals: list[float] = []
        cost_vals: list[float] = []

        for r in runs:
            for pc in r["per_case"]:
                cat = pc["category"]
                bin_strata[cat].append(1.0 if pc["strict_binary_correct"] else 0.0)
                wit_all_strata[cat].append(1.0 if pc["full_witness_correct"] else 0.0)
                lat_vals.append(float(pc["latency_ms"]))
                cost_vals.append(float(pc["estimated_cost_usd"]))
                if pc["expected_verdict"] == "FAIL":
                    fnr_strata[cat].append(0.0 if pc["strict_binary_correct"] else 1.0)
                    inv_strata[cat].append(1.0 if pc["inv_subset_match"] else 0.0)
                    ent_strata[cat].append(1.0 if pc["ent_any_match"] else 0.0)
                    wit_mut_strata[cat].append(1.0 if pc["full_witness_correct"] else 0.0)
                else:
                    fpr_vals.append(0.0 if pc["strict_binary_correct"] else 1.0)

        # Pooled strict & raw confusion counts across seeds + per-seed means
        s_tp = sum(r["strict"]["tp"] for r in runs)
        s_fp = sum(r["strict"]["fp"] for r in runs)
        s_fn = sum(r["strict"]["fn"] for r in runs)
        s_tn = sum(r["strict"]["tn"] for r in runs)
        pooled_strict = compute_prf1(s_tp, s_fp, s_fn)
        pooled_strict["tn"] = s_tn
        pooled_strict["fnr"] = round(s_fn / (s_tp + s_fn), 6) if (s_tp + s_fn) else 0.0
        pooled_strict["fpr"] = round(s_fp / (s_fp + s_tn), 6) if (s_fp + s_tn) else 0.0
        pooled_strict["accuracy"] = round((s_tp + s_tn) / (s_tp + s_fp + s_fn + s_tn), 6)

        r_tp = sum(r["raw"]["tp"] for r in runs)
        r_fp = sum(r["raw"]["fp"] for r in runs)
        r_fn = sum(r["raw"]["fn"] for r in runs)
        r_tn = sum(r["raw"]["tn"] for r in runs)
        pooled_raw = compute_prf1(r_tp, r_fp, r_fn)
        pooled_raw["tn"] = r_tn
        pooled_raw["fnr"] = round(r_fn / (r_tp + r_fn), 6) if (r_tp + r_fn) else 0.0
        pooled_raw["fpr"] = round(r_fp / (r_fp + r_tn), 6) if (r_fp + r_tn) else 0.0

        # Bootstrap F1 CI across case-level resamples (stratified by category, preserving 6 clean + 30 mut per draw)
        rng_f1 = np.random.default_rng(seed)
        per_cat_trials: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
        for r in runs:
            for pc in r["per_case"]:
                is_mut = pc["expected_verdict"] == "FAIL"
                per_cat_trials[pc["category"]].append((is_mut, bool(pc["strict_binary_correct"])))
        boot_f1s = np.zeros(B, dtype=float)
        boot_precs = np.zeros(B, dtype=float)
        boot_recs = np.zeros(B, dtype=float)
        for b_idx in range(B):
            btp = bfp = bfn = 0
            for cat, trials in per_cat_trials.items():
                nt = len(trials)
                picks = rng_f1.integers(0, nt, size=nt)
                for p_i in picks:
                    is_m, ok = trials[p_i]
                    if is_m:
                        if ok:
                            btp += 1
                        else:
                            bfn += 1
                    else:
                        if not ok:
                            bfp += 1
            bp = btp / (btp + bfp) if (btp + bfp) else 0.0
            br = btp / (btp + bfn) if (btp + bfn) else 0.0
            boot_precs[b_idx] = bp
            boot_recs[b_idx] = br
            boot_f1s[b_idx] = (2.0 * bp * br / (bp + br)) if (bp + br) else 0.0
        f1_lo, f1_hi = np.percentile(boot_f1s, [2.5, 97.5])
        prec_lo, prec_hi = np.percentile(boot_precs, [2.5, 97.5])
        rec_lo, rec_hi = np.percentile(boot_recs, [2.5, 97.5])

        # McNemar vs Z3 (both majority-vote over 36 cases AND pooled over 36 * n_seeds trials!)
        mcnemar_entry: dict[str, Any] = {}
        if z3_ref is not None and ev != "z3_networkx_verifier":
            # Majority vote per case across seeds
            maj_bin: list[bool] = []
            maj_wit: list[bool] = []
            maj_inv: list[bool] = []
            pooled_a_bin: list[bool] = []
            pooled_b_bin: list[bool] = []
            pooled_a_wit: list[bool] = []
            pooled_b_wit: list[bool] = []
            pooled_a_inv: list[bool] = []
            pooled_b_inv: list[bool] = []

            for cid in common_case_ids:
                votes_bin = [
                    next(pc["strict_binary_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                    for r in runs
                ]
                votes_wit = [
                    next(pc["full_witness_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                    for r in runs
                ]
                maj_bin.append(sum(votes_bin) > (n_seeds / 2.0))
                maj_wit.append(sum(votes_wit) > (n_seeds / 2.0))
                for vb, vw in zip(votes_bin, votes_wit):
                    pooled_a_bin.append(z3_bin_by_case[cid])  # type: ignore[index]
                    pooled_b_bin.append(bool(vb))
                    pooled_a_wit.append(z3_wit_by_case[cid])  # type: ignore[index]
                    pooled_b_wit.append(bool(vw))

            for cid in common_mut_case_ids:
                votes_inv = [
                    next(pc["inv_subset_match"] for pc in r["per_case"] if pc["case_id"] == cid)
                    for r in runs
                ]
                maj_inv.append(sum(votes_inv) > (n_seeds / 2.0))
                for vi in votes_inv:
                    pooled_a_inv.append(z3_inv_by_case[cid])  # type: ignore[index]
                    pooled_b_inv.append(bool(vi))

            mcnemar_entry = {
                "binary_majority36": mcnemar_exact_test(
                    [z3_bin_by_case[cid] for cid in common_case_ids], maj_bin  # type: ignore[index]
                ),
                "binary_pooled": mcnemar_exact_test(pooled_a_bin, pooled_b_bin),
                "full_witness_majority36": mcnemar_exact_test(
                    [z3_wit_by_case[cid] for cid in common_case_ids], maj_wit  # type: ignore[index]
                ),
                "full_witness_pooled": mcnemar_exact_test(pooled_a_wit, pooled_b_wit),
                "inv_recall_majority30": mcnemar_exact_test(
                    [z3_inv_by_case[cid] for cid in common_mut_case_ids], maj_inv  # type: ignore[index]
                ),
                "inv_recall_pooled": mcnemar_exact_test(pooled_a_inv, pooled_b_inv),
            }
            mcnemar_results[f"z3_vs_{ev}__{mod}"] = mcnemar_entry

        parse_err_total = sum(r["parse_error_count"] for r in runs)
        total_evals = sum(r["n_cases"] for r in runs)

        # pass^k (Winston et al., 2026): fraction of evaluated cases succeeding across ALL k seeds
        pass_k_bin_hits = sum(
            1
            for cid in common_case_ids
            if all(
                next(pc["strict_binary_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in runs
            )
        )
        pass_k_wit_mut_hits = sum(
            1
            for cid in common_mut_case_ids
            if all(
                next(pc["full_witness_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in runs
            )
        )
        pass_k_wit_all_hits = sum(
            1
            for cid in common_case_ids
            if all(
                next(pc["full_witness_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in runs
            )
        )

        # "Consistently Wrong" judge phenomenon (Im 2026): unanimous wrong prediction across all k seeds
        unanimous_wrong_mut_hits = sum(
            1
            for cid in common_mut_case_ids
            if all(
                not next(pc["strict_binary_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in runs
            )
        )
        unanimous_wrong_all_hits = sum(
            1
            for cid in common_case_ids
            if all(
                not next(pc["strict_binary_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in runs
            )
        )
        unanimous_wrong_wit_mut_hits = sum(
            1
            for cid in common_mut_case_ids
            if all(
                not next(pc["full_witness_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in runs
            )
        )

        # Exact Clopper-Pearson 95% CIs (non-degenerate at 0%/100%, e.g., Z3 30/30 recall & 0/6 FPR)
        cp_recall = clopper_pearson_ci(s_tp, s_tp + s_fn)
        cp_fnr = clopper_pearson_ci(s_fn, s_tp + s_fn)
        cp_fpr = clopper_pearson_ci(s_fp, s_fp + s_tn)
        cp_acc = clopper_pearson_ci(s_tp + s_tn, s_tp + s_fp + s_fn + s_tn)
        mut_wit_hits_total = sum(
            1 for r in runs for pc in r["per_case"] if pc["expected_verdict"] == "FAIL" and pc["full_witness_correct"]
        )
        cp_wit_mut = clopper_pearson_ci(mut_wit_hits_total, s_tp + s_fn)

        row = {
            "config_id": f"{ev}__{mod}",
            "evaluator": ev,
            "model_name": mod,
            "n_seeds": n_seeds,
            "is_partial_suite": is_partial_suite,
            "cases_per_seed_min": cases_per_seed_min,
            "cases_per_seed_max": cases_per_seed_max,
            "total_case_evals": total_evals,
            "parse_error_count": parse_err_total,
            "parse_error_rate": round(parse_err_total / total_evals, 6) if total_evals else 0.0,
            "strict_pooled": {
                **pooled_strict,
                "precision_ci_low": round(float(prec_lo), 6),
                "precision_ci_high": round(float(prec_hi), 6),
                "recall_ci_low": round(float(rec_lo), 6),
                "recall_ci_high": round(float(rec_hi), 6),
                "f1_ci_low": round(float(f1_lo), 6),
                "f1_ci_high": round(float(f1_hi), 6),
            },
            "clopper_pearson_95ci": {
                "recall": cp_recall,
                "fnr": cp_fnr,
                "fpr": cp_fpr,
                "accuracy": cp_acc,
                "full_witness_mutated": cp_wit_mut,
            },
            "raw_pooled": pooled_raw,
            "fnr_ci": stratified_bootstrap_ci(fnr_strata, B=B, seed=seed),
            "fpr_ci": bootstrap_ci(fpr_vals, B=B, seed=seed),
            "accuracy_ci": stratified_bootstrap_ci(bin_strata, B=B, seed=seed),
            "witness": {
                "invariant_subset_recall": stratified_bootstrap_ci(inv_strata, B=B, seed=seed),
                "invariant_exact_eq_rate": round(
                    float(np.mean([r["witness"]["invariant_exact_eq_rate"] for r in runs])), 6
                ),
                "entity_any_accuracy": stratified_bootstrap_ci(ent_strata, B=B, seed=seed),
                "full_witness_accuracy_mutated": stratified_bootstrap_ci(wit_mut_strata, B=B, seed=seed),
                "full_witness_accuracy_all36": stratified_bootstrap_ci(wit_all_strata, B=B, seed=seed),
            },
            "consistency": {
                "n_seeds_k": n_seeds,
                "krippendorff_alpha_strict": alpha_strict,
                "krippendorff_alpha_raw": alpha_raw,
                "verdict_unanimity_rate": unanimity,
                "pass_k_binary_all36": round(pass_k_bin_hits / len(common_case_ids), 6) if common_case_ids else 0.0,
                "pass_k_full_witness_mut30": round(pass_k_wit_mut_hits / len(common_mut_case_ids), 6) if common_mut_case_ids else 0.0,
                "pass_k_full_witness_all36": round(pass_k_wit_all_hits / len(common_case_ids), 6) if common_case_ids else 0.0,
                "consistently_wrong_mut30_rate": round(unanimous_wrong_mut_hits / len(common_mut_case_ids), 6)
                if common_mut_case_ids
                else 0.0,
                "consistently_wrong_all36_rate": round(unanimous_wrong_all_hits / len(common_case_ids), 6)
                if common_case_ids
                else 0.0,
                "consistently_wrong_witness_mut30_rate": round(
                    unanimous_wrong_wit_mut_hits / len(common_mut_case_ids), 6
                )
                if common_mut_case_ids
                else 0.0,
            },
            "efficiency": {
                "latency_ms_per_case": bootstrap_ci(lat_vals, B=B, seed=seed),
                "cost_usd_per_case": bootstrap_ci(cost_vals, B=B, seed=seed),
                "total_cost_usd_all_seeds": round(float(np.sum(cost_vals)), 6),
            },
            "mcnemar_vs_z3": mcnemar_entry,
        }
        summary_rows.append(row)

        # Category-level breakdown
        all_cats = sorted({c.category for c in suite})
        for cat in all_cats:
            cat_pcs = [
                pc for r in runs for pc in r["per_case"] if pc["category"] == cat
            ]
            t = len(cat_pcs)
            is_clean = cat == "CLEAN_CONTROL"
            n_pe = sum(1 for pc in cat_pcs if pc["parse_error"])
            n_strict_ok = sum(1 for pc in cat_pcs if pc["strict_binary_correct"])
            n_raw_ok = sum(1 for pc in cat_pcs if pc["raw_binary_correct"])
            n_inv = sum(1 for pc in cat_pcs if pc["inv_subset_match"])
            n_ent = sum(1 for pc in cat_pcs if pc["ent_any_match"])
            n_wit = sum(1 for pc in cat_pcs if pc["full_witness_correct"])
            category_rows.append(
                {
                    "evaluator": ev,
                    "model_name": mod,
                    "category": cat,
                    "n_evals": t,
                    "parse_error_rate": round(n_pe / t, 6) if t else 0.0,
                    "strict_accuracy": round(n_strict_ok / t, 6) if t else 0.0,
                    "raw_accuracy": round(n_raw_ok / t, 6) if t else 0.0,
                    "fnr": round(1.0 - n_strict_ok / t, 6) if (t and not is_clean) else None,
                    "fpr": round(1.0 - n_strict_ok / t, 6) if (t and is_clean) else None,
                    "invariant_subset_recall": round(n_inv / t, 6) if (t and not is_clean) else None,
                    "entity_any_accuracy": round(n_ent / t, 6) if (t and not is_clean) else None,
                    "full_witness_accuracy": round(n_wit / t, 6) if t else 0.0,
                }
            )

    # Holm-Bonferroni family-wise adjustment across all Z3-vs-LLM McNemar comparisons
    for mc_key in (
        "binary_majority36",
        "binary_pooled",
        "full_witness_majority36",
        "full_witness_pooled",
        "inv_recall_majority30",
        "inv_recall_pooled",
    ):
        raw_p = {
            comp_id: (mc_dict.get(mc_key) or {}).get("p_value")
            for comp_id, mc_dict in mcnemar_results.items()
        }
        adj_p = holm_bonferroni_adjust(raw_p)
        for comp_id, mc_dict in mcnemar_results.items():
            if mc_key in mc_dict:
                mc_dict[mc_key]["p_value_holm"] = adj_p[comp_id]
                mc_dict[mc_key]["significant_005_holm"] = bool(
                    adj_p[comp_id] is not None and adj_p[comp_id] < 0.05
                )
                mc_dict[mc_key]["significant_001_holm"] = bool(
                    adj_p[comp_id] is not None and adj_p[comp_id] < 0.01
                )

    # Identify best llm_judge_cot and best llm_judge_standard (strictly among full-suite runs first)
    def _best_for_eval(eval_name: str) -> Optional[dict[str, Any]]:
        full_cands = [
            r for r in summary_rows if r["evaluator"] == eval_name and not r.get("is_partial_suite", False)
        ]
        cands = full_cands or [r for r in summary_rows if r["evaluator"] == eval_name]
        if not cands:
            return None
        return max(
            cands,
            key=lambda r: (
                r["strict_pooled"]["f1"],
                r["witness"]["full_witness_accuracy_mutated"]["mean"] or 0.0,
            ),
        )

    best_cot = _best_for_eval("llm_judge_cot")
    best_std = _best_for_eval("llm_judge_standard")

    # Also compare CoT vs Standard within each model via McNemar
    cot_vs_std: dict[str, Any] = {}
    models_in_exp2 = sorted(
        {mod for (ev, mod) in by_eval_model.keys() if ev in ("llm_judge_cot", "llm_judge_standard")}
    )
    for mod in models_in_exp2:
        cot_runs = sorted(by_eval_model.get(("llm_judge_cot", mod), []), key=lambda x: int(x.get("seed") or 0))
        std_runs = sorted(by_eval_model.get(("llm_judge_standard", mod), []), key=lambda x: int(x.get("seed") or 0))
        if cot_runs and std_runs and len(cot_runs) == len(std_runs):
            shared_cids = [
                cid
                for cid in case_ids
                if all(any(pc["case_id"] == cid for pc in r["per_case"]) for r in cot_runs + std_runs)
            ]
            if not shared_cids:
                continue
            ca_bin = [
                next(pc["strict_binary_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in cot_runs
                for cid in shared_cids
            ]
            sb_bin = [
                next(pc["strict_binary_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in std_runs
                for cid in shared_cids
            ]
            ca_wit = [
                next(pc["full_witness_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in cot_runs
                for cid in shared_cids
            ]
            sb_wit = [
                next(pc["full_witness_correct"] for pc in r["per_case"] if pc["case_id"] == cid)
                for r in std_runs
                for cid in shared_cids
            ]
            cot_vs_std[mod] = {
                "n_shared_cases_per_seed": len(shared_cids),
                "binary_pooled": mcnemar_exact_test(ca_bin, sb_bin),
                "full_witness_pooled": mcnemar_exact_test(ca_wit, sb_wit),
            }

    return {
        "by_evaluator_model": summary_rows,
        "by_category": category_rows,
        "mcnemar_vs_z3": mcnemar_results,
        "mcnemar_cot_vs_standard": cot_vs_std,
        "best_llm_judge_cot": best_cot["config_id"] if best_cot else None,
        "best_llm_judge_standard": best_std["config_id"] if best_std else None,
    }


# ---------------------------------------------------------------------------
# Experiment 3B: `arch5_z3_hybrid` Repair-Round Convergence (R=0,1,2,3 + Post-Quarantine)
# ---------------------------------------------------------------------------


def aggregate_exp3b_repair_rounds(
    arch5_records: Sequence[Mapping[str, Any]],
    B: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate `arch5_z3_hybrid` monotonic convergence across R=0,1,2,3 and post-quarantine."""
    by_model: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in arch5_records:
        prop = rec.get("proposal", rec)
        model = str(prop.get("model_name") or rec.get("model_name") or "unknown")
        by_model[model].append(rec)

    stage_order = ["R0", "R1", "R2", "R3", "post_quarantine"]
    rows: list[dict[str, Any]] = []

    def _extract_stage_snapshot(rec: Mapping[str, Any], stage: str) -> Optional[dict[str, Any]]:
        prop = rec.get("proposal", rec)
        usage = dict(prop.get("usage") or rec.get("usage") or {})
        history = list(usage.get("round_history") or rec.get("round_history") or [])
        valid_hist = [h for h in history if isinstance(h, Mapping) and "claim_survival_rate" in h]

        if stage == "post_quarantine":
            total_c = int(usage.get("post_quarantine_claims_count", len(prop.get("control_claims", []))))
            surv = float(usage.get("post_quarantine_claim_survival_rate", 1.0 if total_c > 0 else 0.0))
            if total_c == 0:
                surv = 0.0
            last = valid_hist[-1] if valid_hist else {}
            return {
                "claim_survival_rate": surv,
                "total_claims": total_c,
                "valid_claim_count": int(round(surv * total_c)),
                "invalid_claim_count": int(total_c - round(surv * total_c)),
                "missing_mandatory_gaps_count": int(last.get("missing_mandatory_gaps_count", 0))
                if not usage.get("final_is_certified", False)
                else 0,
                "total_gaps": len(prop.get("identified_gaps", [])),
                "total_vectors": len(prop.get("identified_vectors", [])),
                "is_certified": 1.0 if bool(usage.get("final_is_certified", False)) else 0.0,
                "solver_time_ms": float(usage.get("total_solver_time_ms", 0.0)),
            }

        target_r = int(stage[1:])
        by_r = {int(h["round"]): h for h in valid_hist if "round" in h}
        if target_r in by_r:
            snap = by_r[target_r]
        else:
            # Carry forward last completed round (monotonic early stopping when certified)
            earlier = [by_r[r] for r in sorted(by_r.keys()) if r <= target_r]
            if not earlier:
                return None
            snap = earlier[-1]

        total_c = int(snap.get("total_claims", 0))
        surv = float(snap.get("claim_survival_rate", 0.0)) if total_c > 0 else 0.0
        return {
            "claim_survival_rate": surv,
            "total_claims": total_c,
            "valid_claim_count": int(snap.get("valid_claim_count", 0)),
            "invalid_claim_count": int(snap.get("invalid_claim_count", 0)),
            "missing_mandatory_gaps_count": int(snap.get("missing_mandatory_gaps_count", 0)),
            "total_gaps": int(snap.get("total_gaps", 0)),
            "total_vectors": int(snap.get("total_vectors", 0)),
            "is_certified": 1.0 if bool(snap.get("is_certified", False)) else 0.0,
            "solver_time_ms": float(snap.get("solver_time_ms", 0.0)),
        }

    for model in sorted(by_model.keys()) + ["ALL_MODELS_POOLED"]:
        recs = (
            list(arch5_records)
            if model == "ALL_MODELS_POOLED"
            else by_model[model]
        )
        for stage in stage_order:
            snaps = [s for s in (_extract_stage_snapshot(r, stage) for r in recs) if s is not None]
            if not snaps:
                continue
            rows.append(
                {
                    "model_name": model,
                    "stage": stage,
                    "n_runs": len(snaps),
                    "claim_survival_rate": bootstrap_ci(
                        [s["claim_survival_rate"] for s in snaps], B=B, seed=seed
                    ),
                    "valid_claim_count": bootstrap_ci(
                        [s["valid_claim_count"] for s in snaps], B=B, seed=seed
                    ),
                    "invalid_claim_count": bootstrap_ci(
                        [s["invalid_claim_count"] for s in snaps], B=B, seed=seed
                    ),
                    "missing_mandatory_gaps_count": bootstrap_ci(
                        [s["missing_mandatory_gaps_count"] for s in snaps], B=B, seed=seed
                    ),
                    "total_gaps": bootstrap_ci([s["total_gaps"] for s in snaps], B=B, seed=seed),
                    "total_vectors": bootstrap_ci([s["total_vectors"] for s in snaps], B=B, seed=seed),
                    "certified_rate": round(float(np.mean([s["is_certified"] for s in snaps])), 4),
                    "solver_time_ms": bootstrap_ci(
                        [s["solver_time_ms"] for s in snaps], B=B, seed=seed
                    ),
                }
            )

    return {
        "stages": stage_order,
        "convergence_rows": rows,
    }


# ---------------------------------------------------------------------------
# Experiment 3C: 2019 Kubernetes 17-Finding OOD Generalization Aggregation
# ---------------------------------------------------------------------------


def aggregate_exp3c_k8s_ood(
    k8s_runs: Sequence[Mapping[str, Any]],
    B: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate 2019 K8s OOD Single-Pass vs Z3-Hybrid runs across 4 models x 3 seeds."""
    by_model: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in k8s_runs:
        model = str(r.get("model") or r.get("model_name") or "unknown")
        by_model[model].append(r)

    rows: list[dict[str, Any]] = []
    for model in sorted(by_model.keys()) + ["ALL_MODELS_POOLED"]:
        runs = list(k8s_runs) if model == "ALL_MODELS_POOLED" else by_model[model]
        if not runs:
            continue
        for variant in ("single_pass", "z3_hybrid"):
            recs = [r[variant] for r in runs if variant in r]
            if not recs:
                continue
            rows.append(
                {
                    "model_name": model,
                    "variant": variant,
                    "n_runs": len(recs),
                    "recall": bootstrap_ci([x["scores"]["recall"] for x in recs], B=B, seed=seed),
                    "precision": bootstrap_ci([x["scores"]["precision"] for x in recs], B=B, seed=seed),
                    "f1": bootstrap_ci([x["scores"]["f1"] for x in recs], B=B, seed=seed),
                    "false_positive_rate": bootstrap_ci(
                        [x["scores"]["false_positive_rate"] for x in recs], B=B, seed=seed
                    ),
                    "hallucinated_entity_rate": bootstrap_ci(
                        [x["scores"]["hallucinated_entity_rate"] for x in recs], B=B, seed=seed
                    ),
                    "gt_findings_recalled": bootstrap_ci(
                        [x["scores"]["gt_findings_recalled"] for x in recs], B=B, seed=seed
                    ),
                    "parse_ok_rate": round(
                        float(np.mean([1.0 if x.get("parse_ok", True) else 0.0 for x in recs])), 4
                    ),
                    "latency_ms": bootstrap_ci(
                        [float(x.get("latency_ms", 0.0) or 0.0) for x in recs], B=B, seed=seed
                    ),
                    "cost_usd": bootstrap_ci(
                        [float(x.get("estimated_cost_usd", 0.0) or 0.0) for x in recs], B=B, seed=seed
                    ),
                }
            )

    # Paired Z3-Hybrid minus Single-Pass tests across all runs
    paired_valid = [r for r in k8s_runs if "single_pass" in r and "z3_hybrid" in r]
    paired_deltas: dict[str, Any] = {}
    if paired_valid:
        for metric_key in ("recall", "precision", "f1", "false_positive_rate", "hallucinated_entity_rate"):
            paired_deltas[metric_key] = paired_bootstrap_diff(
                [r["z3_hybrid"]["scores"][metric_key] for r in paired_valid],
                [r["single_pass"]["scores"][metric_key] for r in paired_valid],
                B=B,
                seed=seed,
            )

    return {
        "rows": rows,
        "paired_delta_z3_hybrid_minus_single_pass": paired_deltas,
        "n_total_runs": len(k8s_runs),
    }


__all__ = [
    "DEFAULT_BOOTSTRAP_B",
    "DEFAULT_BOOTSTRAP_SEED",
    "PRE_REGISTERED_GAP_RUBRIC",
    "aggregate_exp1_runs",
    "aggregate_exp2_runs",
    "aggregate_exp3b_repair_rounds",
    "aggregate_exp3c_k8s_ood",
    "bootstrap_ci",
    "clopper_pearson_ci",
    "compute_pareto_frontier",
    "compute_prf1",
    "holm_bonferroni_adjust",
    "is_parse_error_output",
    "krippendorff_alpha_nominal",
    "match_gaps_to_preregistered",
    "mcnemar_exact_test",
    "paired_bootstrap_diff",
    "paired_wilcoxon_test",
    "pairwise_jaccard",
    "score_exp1_proposal",
    "score_exp2_predictions",
    "stratified_bootstrap_ci",
    "unpaired_bootstrap_diff",
]
