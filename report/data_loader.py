"""Programmatic Single-Source-of-Truth Data Loader for SL5-Verify Paper & Slides.

Reads ONLY verified local artifacts:
  - `results/exp0_deterministic/*.json`
  - `results/summary/{master_summary,key_numbers,failure_taxonomy}.json` & `*.csv`
  - `data/{sl5_controls,rand_38_vectors,slop_sabotage_suite,manifest}.json`
  - `src/verifier/tcb_checker.py` (physical LOC) & `remediation_optimizer.py` (MaxSAT)

ZERO hardcoded or invented experimental metrics are ever permitted.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
EXP0_DIR = RESULTS_DIR / "exp0_deterministic"
SUMMARY_DIR = RESULTS_DIR / "summary"
FIGURES_DIR = PROJECT_ROOT / "figures"
SUBMISSION_DIR = PROJECT_ROOT / "submission"
REPORT_DIR = PROJECT_ROOT / "report"


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def count_tcb_physical_loc() -> int:
    tcb_path = PROJECT_ROOT / "src" / "verifier" / "tcb_checker.py"
    if not tcb_path.exists():
        return 0
    return sum(1 for _ in tcb_path.read_text(encoding="utf-8").splitlines())


@dataclass
class PaperDataBundle:
    # Deterministic Exp 0 & catalogs (always available)
    coverage: dict[str, Any]
    cutsets: dict[str, Any]
    z3_exp2: dict[str, Any]
    threagile: dict[str, Any]
    sl5_controls: list[dict[str, Any]]
    rand_vectors: list[dict[str, Any]]
    sabotage_suite: list[dict[str, Any]]
    data_manifest: dict[str, Any]
    tcb_loc: int
    maxsat_roadmap: dict[str, Any]

    # Aggregated multi-model summaries from @stats-auditor
    summary_ready: bool
    master_summary: dict[str, Any]
    key_numbers: dict[str, Any]
    failure_taxonomy: dict[str, Any]
    exp1_rows: list[dict[str, str]]
    exp2_rows: list[dict[str, str]]
    exp2_by_cat_rows: list[dict[str, str]]
    exp3b_rows: list[dict[str, str]]
    exp3c_rows: list[dict[str, str]]

    # Figures availability
    figures: dict[str, Path | None]
    exp4a_raw: dict[str, Any]
    exp4b_raw: dict[str, Any]


def load_maxsat_deterministic(master_summary: dict[str, Any]) -> dict[str, Any]:
    """Read MaxSAT roadmap from master_summary if available, else compute deterministically."""
    vu = master_summary.get("verifier_upgrades") or {}
    ro = vu.get("remediation_optimizer")
    if isinstance(ro, dict) and ro.get("available"):
        return ro
    # Deterministic, zero-API fallback directly from src.verifier.remediation_optimizer
    try:
        from src.verifier.remediation_optimizer import RemediationOptimizer

        opt = RemediationOptimizer(data_dir=DATA_DIR)
        roadmap = opt.synthesize_sl3_to_sl5_roadmap()
        rd = roadmap.model_dump(mode="json") if hasattr(roadmap, "model_dump") else roadmap
        return {"available": True, "sl3_to_sl5_roadmap": rd}
    except Exception:
        return {"available": False}


def load_paper_data(require_summary: bool = True) -> PaperDataBundle:
    """Load all verified artifacts. Raises RuntimeError if `require_summary=True` and summary is missing."""
    coverage = _load_json(EXP0_DIR / "sl5_rand_coverage_matrix.json") or {}
    cutsets = _load_json(EXP0_DIR / "cutset_and_criticality.json") or {}
    z3_exp2 = _load_json(EXP0_DIR / "z3_exp2_results.json") or {}
    threagile = _load_json(EXP0_DIR / "threagile_exp3a_results.json") or {}

    sl5_raw = _load_json(DATA_DIR / "sl5_controls.json")
    sl5_controls = sl5_raw.get("controls", sl5_raw) if isinstance(sl5_raw, dict) else (sl5_raw or [])
    rand_raw = _load_json(DATA_DIR / "rand_38_vectors.json")
    rand_vectors = rand_raw.get("vectors", rand_raw) if isinstance(rand_raw, dict) else (rand_raw or [])
    suite_raw = _load_json(DATA_DIR / "slop_sabotage_suite.json")
    sabotage_suite = suite_raw.get("cases", suite_raw) if isinstance(suite_raw, dict) else (suite_raw or [])
    data_manifest = _load_json(DATA_DIR / "manifest.json") or {}

    master_summary = _load_json(SUMMARY_DIR / "master_summary.json")
    key_numbers = _load_json(SUMMARY_DIR / "key_numbers.json")
    failure_taxonomy = _load_json(SUMMARY_DIR / "failure_taxonomy.json")
    summary_ready = isinstance(master_summary, dict) and isinstance(key_numbers, dict)

    if require_summary and not summary_ready:
        raise RuntimeError(
            "results/summary/master_summary.json or key_numbers.json not found yet! "
            "Run with --allow-draft for Stage 1 layout testing, or wait for @stats-auditor [done]."
        )

    ms = master_summary if isinstance(master_summary, dict) else {}
    kn = key_numbers if isinstance(key_numbers, dict) else {}
    ft = failure_taxonomy if isinstance(failure_taxonomy, dict) else {}

    tcb_loc = count_tcb_physical_loc()
    maxsat_roadmap = load_maxsat_deterministic(ms)

    def _find_fig(stem: str) -> Path | None:
        for ext in (".png", ".jpg"):
            p = FIGURES_DIR / f"{stem}{ext}"
            if p.exists():
                return p
        return None

    figures = {
        "fig1": _find_fig("fig1_architecture"),
        "fig2": _find_fig("fig2_sl5_coverage_criticality"),
        "fig3": _find_fig("fig3_exp1_pareto_scaling"),
        "fig4": _find_fig("fig4_exp2_sabotage_forensics"),
    }

    exp4a_raw = _load_json(RESULTS_DIR / "exp4_upgrades" / "exp4a_prose_to_ir.json") or {}
    exp4b_raw = _load_json(RESULTS_DIR / "exp4_upgrades" / "exp4b_tampered_llm.json") or {}

    return PaperDataBundle(
        coverage=coverage if isinstance(coverage, dict) else {},
        cutsets=cutsets if isinstance(cutsets, dict) else {},
        z3_exp2=z3_exp2 if isinstance(z3_exp2, dict) else {},
        threagile=threagile if isinstance(threagile, dict) else {},
        sl5_controls=list(sl5_controls),
        rand_vectors=list(rand_vectors),
        sabotage_suite=list(sabotage_suite),
        data_manifest=data_manifest if isinstance(data_manifest, dict) else {},
        tcb_loc=tcb_loc,
        maxsat_roadmap=maxsat_roadmap,
        summary_ready=summary_ready,
        master_summary=ms,
        key_numbers=kn,
        failure_taxonomy=ft,
        exp1_rows=_load_csv(SUMMARY_DIR / "exp1_table.csv"),
        exp2_rows=_load_csv(SUMMARY_DIR / "exp2_table.csv"),
        exp2_by_cat_rows=_load_csv(SUMMARY_DIR / "exp2_by_category.csv"),
        exp3b_rows=_load_csv(SUMMARY_DIR / "exp3b_repair_rounds.csv"),
        exp3c_rows=_load_csv(SUMMARY_DIR / "exp3c_k8s_ood.csv"),
        figures=figures,
        exp4a_raw=exp4a_raw if isinstance(exp4a_raw, dict) else {},
        exp4b_raw=exp4b_raw if isinstance(exp4b_raw, dict) else {},
    )


def fmt_pct(val: float | str | None, decimals: int = 1) -> str:
    if val is None or val == "":
        return "—"
    return f"{float(val) * 100:.{decimals}f}%"


def fmt_num(val: float | str | None, decimals: int = 3) -> str:
    if val is None or val == "":
        return "—"
    return f"{float(val):.{decimals}f}"


def fmt_usd(val: float | str | None, decimals: int = 3) -> str:
    if val is None or val == "":
        return "—"
    v = float(val)
    if v == 0.0:
        return "$0.00"
    if v < 0.001:
        return f"${v:.4f}"
    return f"${v:.{decimals}f}"


def fmt_p(val: float | str | None) -> str:
    if val is None or val == "":
        return "—"
    p = float(val)
    if p < 1e-4:
        return "<0.0001"
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"
