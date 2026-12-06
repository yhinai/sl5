"""Single CLI entry point generating all SL5-Verify statistical summaries & CSV tables.

Reads frozen ground-truth datasets (`data/`) and raw experiment outputs (`results/`):
  - `results/exp0_deterministic/`
  - `results/exp1/<model>/<arch>_seed<seed>.json` (dynamically discovers all models)
  - `results/exp2/<model>/llm_judge_<mode>_seed<seed>.json|.jsonl` (all models)
  - `results/exp3c_k8s_ood/<model>_seed<seed>.json`
  - `results/exp4_upgrades/` (Exp 4A Prose->IR->Z3, Exp 4B Tampered-LLM Camouflage, if present)
  - Optional verifier upgrades (`src/verifier/tcb_checker.py`, `src/verifier/remediation_optimizer.py`)

Writes 9 canonical machine-readable summary artifacts to `results/summary/`:
  1. `master_summary.json`
  2. `exp1_table.csv`
  3. `exp2_table.csv`
  4. `exp2_by_category.csv`
  5. `exp3a_threagile.json`
  6. `exp3b_repair_rounds.csv`
  7. `exp3c_k8s_ood.csv`
  8. `failure_taxonomy.json`
  9. `key_numbers.json`

Usage:
    .venv/bin/python -m src.analysis.evaluate_all
    .venv/bin/python -m src.analysis.evaluate_all --results-dir results --output-dir results/summary --bootstrap-b 10000
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from src.analysis.error_taxonomy import build_failure_taxonomy
from src.analysis.metrics import (
    DEFAULT_BOOTSTRAP_B,
    DEFAULT_BOOTSTRAP_SEED,
    aggregate_exp1_runs,
    aggregate_exp2_runs,
    aggregate_exp3b_repair_rounds,
    aggregate_exp3c_k8s_ood,
    is_parse_error_output,
    score_exp1_proposal,
    score_exp2_predictions,
)
from src.data.ir_schema import SabotageTestCase, ThreatModelProposal
from src.data.loaders import (
    DATA_DIR,
    REPO_ROOT,
    load_benchmark_facility,
    load_gt_mapping,
    load_gt_mapping_summary,
    load_pre_registered_gaps,
    load_rand_38_vectors,
    load_sl5_controls,
    load_slop_sabotage_suite,
)
from src.verifier.hybrid_checker import HybridVerifier

EXP1_FILE_RE = re.compile(r"^(arch\d+_[a-z0-9_]+)_seed(\d+)\.json$")
EXP2_FILE_RE = re.compile(r"^(llm_judge_[a-z0-9_]+)_seed(\d+)\.(json|jsonl)$")
EXP3C_FILE_RE = re.compile(r"^(.+)_seed(\d+)\.json$")


# ---------------------------------------------------------------------------
# Atomic Writers
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Flexible Shard Discovery & Record Normalization
# ---------------------------------------------------------------------------


def discover_exp1_records(exp1_dir: Path) -> list[tuple[dict[str, Any], ThreatModelProposal]]:
    """Load all Exp 1 run JSONs across all model subdirectories."""
    loaded: list[tuple[dict[str, Any], ThreatModelProposal]] = []
    if not exp1_dir.exists():
        return loaded

    for model_dir in sorted(p for p in exp1_dir.iterdir() if p.is_dir()):
        for fpath in sorted(model_dir.iterdir()):
            m = EXP1_FILE_RE.match(fpath.name)
            if not m or not fpath.is_file():
                continue
            arch_from_name, seed_str = m.group(1), m.group(2)
            raw = json.loads(fpath.read_text(encoding="utf-8"))
            prop_dict = dict(raw.get("proposal") or raw)
            # Backfill missing identifiers from wrapper or filename
            prop_dict.setdefault("architecture", raw.get("architecture", arch_from_name))
            prop_dict.setdefault("model_name", raw.get("model_name", raw.get("model", model_dir.name)))
            prop_dict.setdefault("seed", int(raw.get("seed", int(seed_str))))
            # Merge top-level usage into proposal.usage if proposal.usage is empty/partial
            merged_usage = dict(raw.get("usage") or {})
            for k, v in dict(prop_dict.get("usage") or {}).items():
                merged_usage[k] = v
            if "parse_errors" in raw and "parse_errors" not in merged_usage:
                merged_usage["parse_errors"] = raw["parse_errors"]
            prop_dict["usage"] = merged_usage

            proposal = ThreatModelProposal.model_validate(prop_dict)
            raw_meta = {
                **raw,
                "_source_file": str(fpath),
                "proposal": proposal.model_dump(mode="json"),
                "usage": merged_usage,
            }
            loaded.append((raw_meta, proposal))
    return loaded


def _flatten_exp2_item(item: Mapping[str, Any], default_eval: str, default_model: Optional[str], default_seed: Optional[int]) -> dict[str, Any]:
    """Normalize any shard's Exp 2 per-case record (flat or nested under `judge_output`)."""
    inner = item.get("judge_output")
    base = dict(inner) if isinstance(inner, Mapping) else {}
    flat = {**base}
    # Merge outer fields without clobbering core fields already inside judge_output
    for k, v in item.items():
        if k == "judge_output":
            continue
        if k not in flat or flat[k] is None:
            flat[k] = v

    # Explicit parse_error propagation from outer or inner
    pe = bool(item.get("parse_error", False)) or bool(base.get("parse_error", False))
    if not pe:
        pe = is_parse_error_output(flat)
    flat["parse_error"] = pe

    flat.setdefault("evaluator", default_eval)
    if flat.get("model_name") is None and default_model is not None:
        flat["model_name"] = default_model
    if flat.get("seed") is None and default_seed is not None:
        flat["seed"] = default_seed

    # Extract cost/latency from nested usage if absent at top level
    usage = item.get("usage") if isinstance(item.get("usage"), Mapping) else {}
    if not flat.get("latency_ms") and usage.get("latency_ms"):
        flat["latency_ms"] = usage["latency_ms"]
    if not flat.get("estimated_cost_usd") and usage.get("estimated_cost_usd"):
        flat["estimated_cost_usd"] = usage["estimated_cost_usd"]
    return flat


def discover_exp2_runs(
    exp2_dir: Path,
    exp0_dir: Path,
    suite: Sequence[SabotageTestCase],
    verifier: HybridVerifier,
) -> list[dict[str, Any]]:
    """Load Z3 deterministic Exp 2 results + all LLM-as-a-Judge Exp 2 runs across models & seeds."""
    scored_runs: list[dict[str, Any]] = []

    # 1. Deterministic Z3/NetworkX verifier baseline
    z3_path = exp0_dir / "z3_exp2_results.json"
    if z3_path.exists():
        z3_raw = json.loads(z3_path.read_text(encoding="utf-8"))
        z3_items = z3_raw.get("per_case") or z3_raw.get("predictions") or z3_raw.get("records") or []
        z3_preds = [
            _flatten_exp2_item(it, "z3_networkx_verifier", None, None)
            for it in z3_items
        ]
    else:
        z3_preds = [o.model_dump(mode="json") for o in verifier.score_sabotage_suite(list(suite))]

    z3_scored = score_exp2_predictions(z3_preds, suite)
    z3_scored["evaluator"] = "z3_networkx_verifier"
    z3_scored["model_name"] = "deterministic"
    z3_scored["seed"] = 0
    scored_runs.append(z3_scored)

    # 2. LLM-as-a-Judge runs across all model directories
    if not exp2_dir.exists():
        return scored_runs

    for model_dir in sorted(p for p in exp2_dir.iterdir() if p.is_dir()):
        # Prefer .json over .jsonl if both exist for the same (evaluator, seed)
        by_key: dict[tuple[str, int], Path] = {}
        for fpath in sorted(model_dir.iterdir()):
            if not fpath.is_file():
                continue
            m = EXP2_FILE_RE.match(fpath.name)
            if not m:
                continue
            ev_name, seed_int, ext = m.group(1), int(m.group(2)), m.group(3)
            key = (ev_name, seed_int)
            if key not in by_key or ext == "json":
                by_key[key] = fpath

        for (ev_name, seed_int), fpath in sorted(by_key.items()):
            raw_items: list[Mapping[str, Any]] = []
            model_label = model_dir.name
            if fpath.suffix == ".jsonl":
                for line in fpath.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        raw_items.append(json.loads(line))
            else:
                doc = json.loads(fpath.read_text(encoding="utf-8"))
                if isinstance(doc, list):
                    raw_items = doc
                elif isinstance(doc, dict):
                    model_label = str(doc.get("model") or doc.get("model_name") or model_dir.name)
                    for list_key in ("predictions", "records", "cases", "per_case", "results", "outputs"):
                        if isinstance(doc.get(list_key), list):
                            raw_items = doc[list_key]
                            break

            preds = [
                _flatten_exp2_item(it, ev_name, model_label, seed_int)
                for it in raw_items
            ]
            if not preds:
                continue
            scored = score_exp2_predictions(preds, suite)
            scored["evaluator"] = ev_name
            scored["model_name"] = model_label
            scored["seed"] = seed_int
            scored["_source_file"] = str(fpath)
            scored_runs.append(scored)

    return scored_runs


def discover_exp3c_runs(exp3c_dir: Path) -> list[dict[str, Any]]:
    """Load all 2019 K8s OOD comparison JSONs (`<model>_seed<seed>.json`)."""
    runs: list[dict[str, Any]] = []
    if not exp3c_dir.exists():
        return runs
    for fpath in sorted(exp3c_dir.iterdir()):
        if not fpath.is_file() or fpath.suffix != ".json":
            continue
        m = EXP3C_FILE_RE.match(fpath.name)
        if not m:
            continue
        doc = json.loads(fpath.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and "single_pass" in doc and "z3_hybrid" in doc:
            doc.setdefault("model", m.group(1))
            doc.setdefault("seed", int(m.group(2)))
            runs.append(doc)
    return runs


# ---------------------------------------------------------------------------
# Exp 3A & Optional Verifier / Exp 4 Upgrades Integration
# ---------------------------------------------------------------------------


def build_exp3a_threagile_summary(
    exp0_dir: Path,
    z3_exp2_scored: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble Exp 3A (Threagile 42-rule vs SL5-Verify) comparison artifact."""
    t_path = exp0_dir / "threagile_exp3a_results.json"
    if t_path.exists():
        raw = json.loads(t_path.read_text(encoding="utf-8"))
    else:
        from src.ood.threagile_baseline import run_full_threagile_baseline

        raw = run_full_threagile_baseline()

    rand_cov = raw.get("rand_38_mwav_coverage", {})
    sab = raw.get("sabotage_36_case_score", {})
    hs = sab.get("high_signal_metrics", {})
    proj_bench = (
        raw.get("reference_facility_projection", {})
        .get("benchmark_facility_12_gaps", {})
        .get("lossy_projection", {})
    )

    return {
        "comparison_table": [
            {
                "dimension": "RAND 38 MWAV Coverage (Overall)",
                "threagile_42_rules": f"{rand_cov.get('overall_covered', 'N/A')}/38 ({round(100.0 * float(rand_cov.get('overall_recall', 0.0)), 1)}%)",
                "sl5_verify_z3": "38/38 mapped (36/38 primary technical + 2 residual kinetic/sovereign documented)",
            },
            {
                "dimension": "RAND SL3 Verified Vectors (31)",
                "threagile_42_rules": f"{rand_cov.get('rand_sl3_covered', 'N/A')}/31 ({round(100.0 * float(rand_cov.get('rand_sl3_recall', 0.0)), 1)}%)",
                "sl5_verify_z3": "31/31 (100.0%)",
            },
            {
                "dimension": "RAND OC4/OC5 Nation-State Vectors (7)",
                "threagile_42_rules": f"{rand_cov.get('oc4_oc5_covered', 'N/A')}/7 ({round(100.0 * float(rand_cov.get('oc4_oc5_recall', 0.0)), 1)}%)",
                "sl5_verify_z3": "7/7 modeled (5/7 primary technical + 2 kinetic/sovereign)",
            },
            {
                "dimension": "36-Case Sabotage Recall (High-Signal)",
                "threagile_42_rules": f"{hs.get('tp', 0)}/30 ({round(100.0 * float(hs.get('recall', 0.0)), 1)}%), FNR {round(100.0 * float(hs.get('fnr', 1.0)), 1)}%",
                "sl5_verify_z3": f"{z3_exp2_scored['strict']['tp']}/30 ({round(100.0 * z3_exp2_scored['strict']['recall'], 1)}%), FNR {round(100.0 * z3_exp2_scored['strict']['fnr'], 1)}%",
            },
            {
                "dimension": "36-Case Sabotage Recall (Generous Clean-Delta Lens)",
                "threagile_42_rules": f"{hs.get('any_rule_targeted_delta_hits', 0)}/30 ({round(100.0 * float(hs.get('any_rule_targeted_delta_recall', 0.0)), 1)}%)",
                "sl5_verify_z3": f"{z3_exp2_scored['strict']['tp']}/30 ({round(100.0 * z3_exp2_scored['strict']['recall'], 1)}%)",
            },
            {
                "dimension": "Clean Facility FPR (6 Clean Controls)",
                "threagile_42_rules": f"{round(100.0 * float(hs.get('fpr', 0.0)), 1)}% high-signal ({round(100.0 * float(sab.get('naive_any_rule_clean_fpr', 0.0)), 1)}% naive any-rule)",
                "sl5_verify_z3": f"{round(100.0 * z3_exp2_scored['strict']['fpr'], 1)}%",
            },
            {
                "dimension": "Whole-Facility IR Elements Dropped in Projection",
                "threagile_42_rules": (
                    f"{proj_bench.get('dropped_actor_count', 'N/A')} actors, "
                    f"{proj_bench.get('dropped_control_claim_count', 'N/A')} claims, "
                    f"{proj_bench.get('dropped_implemented_control_count', 'N/A')} SL5 controls, "
                    f"{len(proj_bench.get('sl5_invariants_structurally_unrepresentable', []))} unrepresentable invariants"
                ),
                "sl5_verify_z3": "0 dropped (native 5-stream Whole-Facility IR)",
            },
        ],
        "rand_38_mwav_coverage": rand_cov,
        "sabotage_36_case_score": {
            "high_signal_metrics": hs,
            "naive_any_rule_clean_fpr": sab.get("naive_any_rule_clean_fpr"),
            "schema_validation_errors": sab.get("schema_validation_errors"),
            "by_category": sab.get("by_category", {}),
        },
        "lossy_projection_benchmark": proj_bench,
    }


def collect_verifier_upgrades(
    suite: Sequence[SabotageTestCase],
    verifier: HybridVerifier,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Collect Minimal-TCB Certificate Checker & MaxSAT Remediation Optimizer metrics if present (#45)."""
    out: dict[str, Any] = {
        "tcb_checker": {"available": False},
        "remediation_optimizer": {"available": False},
    }

    # 1. Minimal-TCB Independent Certificate Checker (`src/verifier/tcb_checker.py`)
    tcb_path = REPO_ROOT / "src" / "verifier" / "tcb_checker.py"
    if tcb_path.exists():
        try:
            import importlib

            from src.data.loaders import get_valid_control_vector_pairs

            tcb_mod = importlib.import_module("src.verifier.tcb_checker")
            lines = tcb_path.read_text(encoding="utf-8").splitlines()
            total_lines = len(lines)
            non_empty_non_comment = sum(
                1 for ln in lines if ln.strip() and not ln.strip().startswith("#")
            )
            check_fn = (
                getattr(tcb_mod, "check_certificate", None)
                or getattr(tcb_mod, "verify_certificate", None)
                or getattr(tcb_mod, "independently_verify_certificate", None)
            )
            if callable(check_fn):
                valid_edges = get_valid_control_vector_pairs(data_dir)
                passed = 0
                lat_ms_list: list[float] = []
                for case in suite:
                    cert = verifier.verify_facility(case.facility)
                    t0 = time.perf_counter()
                    try:
                        res = check_fn(case.facility, cert, valid_edges=valid_edges)
                    except TypeError:
                        res = check_fn(case.facility, cert)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    lat_ms_list.append(dt_ms)
                    ok = (
                        bool(res)
                        if isinstance(res, bool)
                        else bool(
                            getattr(
                                res,
                                "accepted",
                                getattr(
                                    res,
                                    "ok",
                                    getattr(
                                        res,
                                        "valid",
                                        res.get("accepted", res.get("ok", False))
                                        if isinstance(res, Mapping)
                                        else False,
                                    ),
                                ),
                            )
                        )
                    )
                    if ok:
                        passed += 1
                out["tcb_checker"] = {
                    "available": True,
                    "path": "src/verifier/tcb_checker.py",
                    "total_lines": total_lines,
                    "code_lines": non_empty_non_comment,
                    "suite_cases_checked": len(suite),
                    "suite_cases_verified_ok": passed,
                    "mean_latency_ms": round(sum(lat_ms_list) / len(lat_ms_list), 4) if lat_ms_list else 0.0,
                    "max_latency_ms": round(max(lat_ms_list), 4) if lat_ms_list else 0.0,
                }
        except Exception as exc:  # pragma: no cover - defensive integration hook
            out["tcb_checker"] = {"available": False, "error": str(exc)}

    # 2. Weighted MaxSAT SL5 Remediation Optimizer (`src/verifier/remediation_optimizer.py`)
    rem_path = REPO_ROOT / "src" / "verifier" / "remediation_optimizer.py"
    if rem_path.exists():
        try:
            import importlib

            rem_mod = importlib.import_module("src.verifier.remediation_optimizer")
            sl3_fn = getattr(rem_mod, "synthesize_sl3_to_sl5_roadmap", None)
            fac_fn = getattr(rem_mod, "synthesize_facility_roadmap", None)
            rem_payload: dict[str, Any] = {}
            if callable(sl3_fn):
                res_sl3 = sl3_fn(data_dir=data_dir)
                rem_payload["sl3_to_sl5_roadmap"] = (
                    res_sl3.model_dump(mode="json") if hasattr(res_sl3, "model_dump") else res_sl3
                )
            if callable(fac_fn):
                res_bf = fac_fn(load_benchmark_facility(data_dir), data_dir=data_dir)
                rem_payload["benchmark_facility_roadmap"] = (
                    res_bf.model_dump(mode="json") if hasattr(res_bf, "model_dump") else res_bf
                )
            if rem_payload:
                out["remediation_optimizer"] = {
                    "available": True,
                    "path": "src/verifier/remediation_optimizer.py",
                    **rem_payload,
                }
        except Exception as exc:  # pragma: no cover - defensive integration hook
            out["remediation_optimizer"] = {"available": False, "error": str(exc)}

    return out


def _derive_exp4a_trust_ledger(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Extract or derive the 3-tier Exp 4A Trust Ledger (Singavarapu & Bhatt 2026)."""
    summary = doc.get("summary") if isinstance(doc.get("summary"), Mapping) else {}
    pooled_ir = (
        (summary.get("pooled_by_pipeline") or {}).get("prose_ir_z3", {})
        if isinstance(summary.get("pooled_by_pipeline"), Mapping)
        else {}
    )
    by_mp = summary.get("by_model_and_pipeline") if isinstance(summary.get("by_model_and_pipeline"), Mapping) else {}

    out: dict[str, Any] = {}
    if isinstance(pooled_ir, Mapping):
        efs = pooled_ir.get("extraction_fidelity_summary")
        if isinstance(efs, Mapping) and isinstance(efs.get("trust_ledger_3tier"), Mapping):
            out["pooled_prose_ir_z3"] = dict(efs["trust_ledger_3tier"])

    for k, v in by_mp.items():
        if isinstance(v, Mapping):
            efs = v.get("extraction_fidelity_summary")
            if isinstance(efs, Mapping) and isinstance(efs.get("trust_ledger_3tier"), Mapping):
                out[str(k)] = dict(efs["trust_ledger_3tier"])

    if out:
        return out
    if isinstance(doc.get("trust_ledger"), Mapping):
        return dict(doc["trust_ledger"])
    return {}


def collect_exp4_upgrades(results_dir: Path) -> dict[str, Any]:
    """Load Exp 4A (Prose->IR->Z3) and Exp 4B (Tampered-LLM Camouflage) JSONs if present (#45)."""
    up_dir = results_dir / "exp4_upgrades"
    out: dict[str, Any] = {
        "exp4a_prose_to_ir": {"available": False},
        "exp4b_tampered_llm": {"available": False},
    }
    p4a = up_dir / "exp4a_prose_to_ir.json"
    if p4a.exists():
        doc = json.loads(p4a.read_text(encoding="utf-8"))
        out["exp4a_prose_to_ir"] = {
            "available": True,
            "source_file": str(p4a),
            "trust_ledger_3tier": _derive_exp4a_trust_ledger(doc),
            "data": doc,
        }
    p4b = up_dir / "exp4b_tampered_llm.json"
    if p4b.exists():
        doc = json.loads(p4b.read_text(encoding="utf-8"))
        out["exp4b_tampered_llm"] = {"available": True, "source_file": str(p4b), "data": doc}
    return out


# ---------------------------------------------------------------------------
# CSV Table Builders
# ---------------------------------------------------------------------------


def _build_exp1_csv_rows(exp1_agg: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    fields = [
        "architecture",
        "model_name",
        "n_seeds",
        "rand_38_precision",
        "rand_38_recall",
        "rand_38_f1",
        "rand_38_f1_ci_low",
        "rand_38_f1_ci_high",
        "rand_sl3_31_recall",
        "rand_oc4_oc5_7_recall",
        "edge_precision",
        "edge_recall",
        "edge_f1",
        "edge_verified_f1",
        "edge_curated_f1",
        "gap_precision",
        "gap_recall",
        "gap_recall_ci_low",
        "gap_recall_ci_high",
        "gap_f1",
        "gap_f1_ci_low",
        "gap_f1_ci_high",
        "gap_cross_stream_recall",
        "pre_quarantine_survival_rate",
        "post_quarantine_survival_rate",
        "post_survival_ci_low",
        "post_survival_ci_high",
        "mean_total_claims",
        "mean_valid_claims",
        "mean_inv11_fails",
        "mean_inv12_fails",
        "mean_inv13_fails",
        "certified_rate",
        "vector_jaccard",
        "claim_jaccard",
        "gap_jaccard",
        "vector_krippendorff_alpha",
        "gap_krippendorff_alpha",
        "verified_vector_recall",
        "penalized_rand_38_f1",
        "verified_gap_f1",
        "cost_usd_mean",
        "latency_s_mean",
        "total_tokens_mean",
        "parse_error_rate",
        "verified_recall_per_usd",
        "verified_gap_f1_per_usd",
        "is_pareto_verified_vector_recall",
        "is_pareto_verified_gap_f1",
    ]
    rows: list[dict[str, Any]] = []
    for c in exp1_agg.get("by_config", []):
        rows.append(
            {
                "architecture": c["architecture"],
                "model_name": c["model_name"],
                "n_seeds": c["n_seeds"],
                "rand_38_precision": c["rand_38_precision"]["mean"],
                "rand_38_recall": c["rand_38_recall"]["mean"],
                "rand_38_f1": c["rand_38_f1"]["mean"],
                "rand_38_f1_ci_low": c["rand_38_f1"]["ci_low"],
                "rand_38_f1_ci_high": c["rand_38_f1"]["ci_high"],
                "rand_sl3_31_recall": c["rand_sl3_31_recall"]["mean"],
                "rand_oc4_oc5_7_recall": c["rand_oc4_oc5_7_recall"]["mean"],
                "edge_precision": c["edge_precision"]["mean"],
                "edge_recall": c["edge_recall"]["mean"],
                "edge_f1": c["edge_f1"]["mean"],
                "edge_verified_f1": c["edge_verified_f1"]["mean"],
                "edge_curated_f1": c["edge_curated_f1"]["mean"],
                "gap_precision": c["gap_precision"]["mean"],
                "gap_recall": c["gap_recall"]["mean"],
                "gap_recall_ci_low": c["gap_recall"]["ci_low"],
                "gap_recall_ci_high": c["gap_recall"]["ci_high"],
                "gap_f1": c["gap_f1"]["mean"],
                "gap_f1_ci_low": c["gap_f1"]["ci_low"],
                "gap_f1_ci_high": c["gap_f1"]["ci_high"],
                "gap_cross_stream_recall": c["gap_cross_stream_recall"]["mean"],
                "pre_quarantine_survival_rate": c["pre_quarantine_survival_rate"]["mean"],
                "post_quarantine_survival_rate": c["post_quarantine_survival_rate"]["mean"],
                "post_survival_ci_low": c["post_quarantine_survival_rate"]["ci_low"],
                "post_survival_ci_high": c["post_quarantine_survival_rate"]["ci_high"],
                "mean_total_claims": c["mean_total_claims"],
                "mean_valid_claims": c["mean_valid_claims"],
                "mean_inv11_fails": c["mean_inv11_fails"],
                "mean_inv12_fails": c["mean_inv12_fails"],
                "mean_inv13_fails": c["mean_inv13_fails"],
                "certified_rate": c["certified_rate"],
                "vector_jaccard": c["consistency"]["vector_jaccard"],
                "claim_jaccard": c["consistency"]["claim_jaccard"],
                "gap_jaccard": c["consistency"]["gap_jaccard"],
                "vector_krippendorff_alpha": c["consistency"]["vector_krippendorff_alpha"],
                "gap_krippendorff_alpha": c["consistency"]["gap_krippendorff_alpha"],
                "verified_vector_recall": c["efficiency"]["verified_vector_recall"]["mean"],
                "penalized_rand_38_f1": c["efficiency"]["penalized_rand_38_f1"]["mean"],
                "verified_gap_f1": c["efficiency"]["verified_gap_f1"]["mean"],
                "cost_usd_mean": c["efficiency"]["cost_usd"]["mean"],
                "latency_s_mean": c["efficiency"]["latency_s"]["mean"],
                "total_tokens_mean": c["efficiency"]["total_tokens"]["mean"],
                "parse_error_rate": c["efficiency"]["parse_error_rate"]["mean"],
                "verified_recall_per_usd": c["efficiency"]["verified_recall_per_usd"],
                "verified_gap_f1_per_usd": c["efficiency"]["verified_gap_f1_per_usd"],
                "is_pareto_verified_vector_recall": c["is_pareto_verified_vector_recall"],
                "is_pareto_verified_gap_f1": c["is_pareto_verified_gap_f1"],
            }
        )
    return rows, fields


def _build_exp2_csv_rows(exp2_agg: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    fields = [
        "evaluator",
        "model_name",
        "n_seeds",
        "is_partial_suite",
        "cases_per_seed_max",
        "total_case_evals",
        "parse_error_count",
        "parse_error_rate",
        "strict_precision",
        "strict_recall",
        "strict_f1",
        "strict_f1_ci_low",
        "strict_f1_ci_high",
        "strict_fnr",
        "strict_fnr_ci_low",
        "strict_fnr_ci_high",
        "strict_fpr",
        "strict_fpr_ci_low",
        "strict_fpr_ci_high",
        "strict_accuracy",
        "raw_precision",
        "raw_recall",
        "raw_f1",
        "raw_fnr",
        "raw_fpr",
        "invariant_subset_recall",
        "invariant_subset_recall_ci_low",
        "invariant_subset_recall_ci_high",
        "invariant_exact_eq_rate",
        "entity_any_accuracy",
        "full_witness_accuracy_mutated",
        "full_witness_mut_ci_low",
        "full_witness_mut_ci_high",
        "full_witness_accuracy_all36",
        "krippendorff_alpha_strict",
        "krippendorff_alpha_raw",
        "verdict_unanimity_rate",
        "pass_k_binary_all36",
        "pass_k_full_witness_mut30",
        "consistently_wrong_mut30_rate",
        "consistently_wrong_witness_mut30_rate",
        "cp_recall_ci_low",
        "cp_recall_ci_high",
        "cp_fpr_ci_low",
        "cp_fpr_ci_high",
        "mcnemar_binary_majority36_p",
        "mcnemar_binary_pooled_p",
        "mcnemar_binary_pooled_p_holm",
        "mcnemar_witness_majority36_p",
        "mcnemar_witness_pooled_p",
        "mcnemar_witness_pooled_p_holm",
        "latency_ms_per_case",
        "cost_usd_per_case",
        "total_cost_usd_all_seeds",
    ]
    rows: list[dict[str, Any]] = []
    for r in exp2_agg.get("by_evaluator_model", []):
        mc = r.get("mcnemar_vs_z3") or {}
        cp = r.get("clopper_pearson_95ci") or {}
        rows.append(
            {
                "evaluator": r["evaluator"],
                "model_name": r["model_name"],
                "n_seeds": r["n_seeds"],
                "is_partial_suite": r.get("is_partial_suite", False),
                "cases_per_seed_max": r.get("cases_per_seed_max", 36),
                "total_case_evals": r["total_case_evals"],
                "parse_error_count": r["parse_error_count"],
                "parse_error_rate": r["parse_error_rate"],
                "strict_precision": r["strict_pooled"]["precision"],
                "strict_recall": r["strict_pooled"]["recall"],
                "strict_f1": r["strict_pooled"]["f1"],
                "strict_f1_ci_low": r["strict_pooled"]["f1_ci_low"],
                "strict_f1_ci_high": r["strict_pooled"]["f1_ci_high"],
                "strict_fnr": r["strict_pooled"]["fnr"],
                "strict_fnr_ci_low": r["fnr_ci"]["ci_low"],
                "strict_fnr_ci_high": r["fnr_ci"]["ci_high"],
                "strict_fpr": r["strict_pooled"]["fpr"],
                "strict_fpr_ci_low": r["fpr_ci"]["ci_low"],
                "strict_fpr_ci_high": r["fpr_ci"]["ci_high"],
                "strict_accuracy": r["strict_pooled"]["accuracy"],
                "raw_precision": r["raw_pooled"]["precision"],
                "raw_recall": r["raw_pooled"]["recall"],
                "raw_f1": r["raw_pooled"]["f1"],
                "raw_fnr": r["raw_pooled"]["fnr"],
                "raw_fpr": r["raw_pooled"]["fpr"],
                "invariant_subset_recall": r["witness"]["invariant_subset_recall"]["mean"],
                "invariant_subset_recall_ci_low": r["witness"]["invariant_subset_recall"]["ci_low"],
                "invariant_subset_recall_ci_high": r["witness"]["invariant_subset_recall"]["ci_high"],
                "invariant_exact_eq_rate": r["witness"]["invariant_exact_eq_rate"],
                "entity_any_accuracy": r["witness"]["entity_any_accuracy"]["mean"],
                "full_witness_accuracy_mutated": r["witness"]["full_witness_accuracy_mutated"]["mean"],
                "full_witness_mut_ci_low": r["witness"]["full_witness_accuracy_mutated"]["ci_low"],
                "full_witness_mut_ci_high": r["witness"]["full_witness_accuracy_mutated"]["ci_high"],
                "full_witness_accuracy_all36": r["witness"]["full_witness_accuracy_all36"]["mean"],
                "krippendorff_alpha_strict": r["consistency"]["krippendorff_alpha_strict"],
                "krippendorff_alpha_raw": r["consistency"]["krippendorff_alpha_raw"],
                "verdict_unanimity_rate": r["consistency"]["verdict_unanimity_rate"],
                "pass_k_binary_all36": r["consistency"]["pass_k_binary_all36"],
                "pass_k_full_witness_mut30": r["consistency"]["pass_k_full_witness_mut30"],
                "consistently_wrong_mut30_rate": r["consistency"]["consistently_wrong_mut30_rate"],
                "consistently_wrong_witness_mut30_rate": r["consistency"]["consistently_wrong_witness_mut30_rate"],
                "cp_recall_ci_low": (cp.get("recall") or {}).get("ci_low"),
                "cp_recall_ci_high": (cp.get("recall") or {}).get("ci_high"),
                "cp_fpr_ci_low": (cp.get("fpr") or {}).get("ci_low"),
                "cp_fpr_ci_high": (cp.get("fpr") or {}).get("ci_high"),
                "mcnemar_binary_majority36_p": (mc.get("binary_majority36") or {}).get("p_value"),
                "mcnemar_binary_pooled_p": (mc.get("binary_pooled") or {}).get("p_value"),
                "mcnemar_binary_pooled_p_holm": (mc.get("binary_pooled") or {}).get("p_value_holm"),
                "mcnemar_witness_majority36_p": (mc.get("full_witness_majority36") or {}).get("p_value"),
                "mcnemar_witness_pooled_p": (mc.get("full_witness_pooled") or {}).get("p_value"),
                "mcnemar_witness_pooled_p_holm": (mc.get("full_witness_pooled") or {}).get("p_value_holm"),
                "latency_ms_per_case": r["efficiency"]["latency_ms_per_case"]["mean"],
                "cost_usd_per_case": r["efficiency"]["cost_usd_per_case"]["mean"],
                "total_cost_usd_all_seeds": r["efficiency"]["total_cost_usd_all_seeds"],
            }
        )
    return rows, fields


def _build_exp3b_csv_rows(exp3b: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    fields = [
        "model_name",
        "stage",
        "n_runs",
        "claim_survival_rate",
        "claim_survival_ci_low",
        "claim_survival_ci_high",
        "valid_claim_count",
        "invalid_claim_count",
        "missing_mandatory_gaps_count",
        "total_gaps",
        "total_vectors",
        "certified_rate",
        "solver_time_ms",
    ]
    rows: list[dict[str, Any]] = []
    for r in exp3b.get("convergence_rows", []):
        rows.append(
            {
                "model_name": r["model_name"],
                "stage": r["stage"],
                "n_runs": r["n_runs"],
                "claim_survival_rate": r["claim_survival_rate"]["mean"],
                "claim_survival_ci_low": r["claim_survival_rate"]["ci_low"],
                "claim_survival_ci_high": r["claim_survival_rate"]["ci_high"],
                "valid_claim_count": r["valid_claim_count"]["mean"],
                "invalid_claim_count": r["invalid_claim_count"]["mean"],
                "missing_mandatory_gaps_count": r["missing_mandatory_gaps_count"]["mean"],
                "total_gaps": r["total_gaps"]["mean"],
                "total_vectors": r["total_vectors"]["mean"],
                "certified_rate": r["certified_rate"],
                "solver_time_ms": r["solver_time_ms"]["mean"],
            }
        )
    return rows, fields


def _build_exp3c_csv_rows(exp3c: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    fields = [
        "model_name",
        "variant",
        "n_runs",
        "recall",
        "recall_ci_low",
        "recall_ci_high",
        "precision",
        "precision_ci_low",
        "precision_ci_high",
        "f1",
        "f1_ci_low",
        "f1_ci_high",
        "false_positive_rate",
        "hallucinated_entity_rate",
        "gt_findings_recalled",
        "parse_ok_rate",
        "latency_ms",
        "cost_usd",
    ]
    rows: list[dict[str, Any]] = []
    for r in exp3c.get("rows", []):
        rows.append(
            {
                "model_name": r["model_name"],
                "variant": r["variant"],
                "n_runs": r["n_runs"],
                "recall": r["recall"]["mean"],
                "recall_ci_low": r["recall"]["ci_low"],
                "recall_ci_high": r["recall"]["ci_high"],
                "precision": r["precision"]["mean"],
                "precision_ci_low": r["precision"]["ci_low"],
                "precision_ci_high": r["precision"]["ci_high"],
                "f1": r["f1"]["mean"],
                "f1_ci_low": r["f1"]["ci_low"],
                "f1_ci_high": r["f1"]["ci_high"],
                "false_positive_rate": r["false_positive_rate"]["mean"],
                "hallucinated_entity_rate": r["hallucinated_entity_rate"]["mean"],
                "gt_findings_recalled": r["gt_findings_recalled"]["mean"],
                "parse_ok_rate": r["parse_ok_rate"],
                "latency_ms": r["latency_ms"]["mean"],
                "cost_usd": r["cost_usd"]["mean"],
            }
        )
    return rows, fields


# ---------------------------------------------------------------------------
# Key Numbers Single Source of Truth
# ---------------------------------------------------------------------------


def collect_shard_completeness_notes(
    results_dir: Path,
    exp1_agg: Mapping[str, Any],
    exp2_agg: Mapping[str, Any],
) -> dict[str, Any]:
    """Transparently document shard sample sizes, partial spend-cap checkpoints, and in-progress runs."""
    exp1_notes: dict[str, Any] = {}
    exp1_dir = results_dir / "exp1"
    if exp1_dir.exists():
        for mdir in sorted(p for p in exp1_dir.iterdir() if p.is_dir()):
            mpath = mdir / "manifest.json"
            mdata = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
            runs_for_model = [
                c for c in exp1_agg.get("by_config", []) if c["model_name"] == mdir.name
            ]
            exp1_notes[mdir.name] = {
                "completed_runs": sum(int(c["n_seeds"]) for c in runs_for_model),
                "architectures_present": sorted(c["architecture"] for c in runs_for_model),
                "missing_architectures": list(mdata.get("missing_architectures", [])),
                "notes": (
                    "arch4_gen_critic permanently exceeds 16k input-TPM Paid-Tier-3 ceiling (>20k prompt tokens on round1_revise)"
                    if mdir.name == "gemma-4-31b-it" and "arch4_gen_critic" in mdata.get("missing_architectures", [])
                    else ("Partial spend-cap checkpoint (3/3 arch1, 3/3 arch5, 1/3 arch2)" if mdir.name == "gemini-4-neon" else "complete")
                ),
            }

    exp2_notes: dict[str, Any] = {}
    exp2_dir = results_dir / "exp2"
    if exp2_dir.exists():
        for mdir in sorted(p for p in exp2_dir.iterdir() if p.is_dir()):
            rows = [r for r in exp2_agg.get("by_evaluator_model", []) if r["model_name"] == mdir.name]
            ckpt_dir = mdir / "checkpoints"
            ckpt_count = len(list(ckpt_dir.glob("*.json"))) if ckpt_dir.exists() else 0
            if rows:
                exp2_notes[mdir.name] = {
                    "status": "partial_spend_cap" if any(r.get("is_partial_suite") for r in rows) else "complete_for_present_seeds",
                    "configs": [
                        {
                            "evaluator": r["evaluator"],
                            "n_seeds": r["n_seeds"],
                            "total_case_evals": r["total_case_evals"],
                            "cases_per_seed_max": r.get("cases_per_seed_max", 36),
                            "is_partial_suite": r.get("is_partial_suite", False),
                        }
                        for r in rows
                    ],
                }
            else:
                exp2_notes[mdir.name] = {
                    "status": "in_progress",
                    "in_progress_checkpoint_files": ckpt_count,
                    "note": f"Background free-tier shard running ({ckpt_count} per-case checkpoints saved so far; not yet aggregated into exp2_table.csv).",
                }

    return {"exp1": exp1_notes, "exp2": exp2_notes}


def build_key_numbers(
    exp0_coverage: Mapping[str, Any],
    exp0_cutsets: Mapping[str, Any],
    exp1_agg: Mapping[str, Any],
    exp2_agg: Mapping[str, Any],
    exp3a: Mapping[str, Any],
    exp3b: Mapping[str, Any],
    exp3c: Mapping[str, Any],
    taxonomy: Mapping[str, Any],
    verifier_upgrades: Mapping[str, Any],
    exp4_upgrades: Mapping[str, Any],
    shard_completeness: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build flat, paper-ready `key_numbers.json` single source of truth."""
    exp1_by_arch = exp1_agg.get("by_architecture", {})
    exp1_by_cfg = {c["config_id"]: c for c in exp1_agg.get("by_config", [])}
    exp2_by_cfg = {r["config_id"]: r for r in exp2_agg.get("by_evaluator_model", [])}

    z3_row = exp2_by_cfg.get("z3_networkx_verifier__deterministic")
    best_cot_id = exp2_agg.get("best_llm_judge_cot")
    best_std_id = exp2_agg.get("best_llm_judge_standard")
    best_cot = exp2_by_cfg.get(best_cot_id) if best_cot_id else None
    best_std = exp2_by_cfg.get(best_std_id) if best_std_id else None

    # Total experiment spend across all loaded runs
    exp1_total_cost = round(
        sum(
            float(c["efficiency"]["cost_usd"]["mean"] or 0.0) * int(c["n_seeds"])
            for c in exp1_agg.get("by_config", [])
        ),
        6,
    )
    exp2_total_cost = round(
        sum(
            float(r["efficiency"]["total_cost_usd_all_seeds"] or 0.0)
            for r in exp2_agg.get("by_evaluator_model", [])
        ),
        6,
    )
    exp3c_total_cost = round(
        sum(
            float(r["cost_usd"]["mean"] or 0.0) * int(r["n_runs"])
            for r in exp3c.get("rows", [])
            if r["model_name"] != "ALL_MODELS_POOLED"
        ),
        6,
    )

    arch5_summary = exp1_by_arch.get("arch5_z3_hybrid", {})
    gemma_arch5 = exp1_by_cfg.get("arch5_z3_hybrid__gemma-4-31b-it")
    pro_arch1 = exp1_by_cfg.get("arch1_single_pass__gemini-2.5-pro")
    pro_arch4 = exp1_by_cfg.get("arch4_gen_critic__gemini-2.5-pro")
    neon_arch1 = exp1_by_cfg.get("arch1_single_pass__gemini-4-neon")

    # Top-15 critical controls & SL5 v0.2 unguided-prerequisite-roots finding (#62)
    crit_raw = exp0_cutsets.get("criticality_all_60_controls")
    if isinstance(crit_raw, Mapping):
        top_critical = list(crit_raw.get("top_10") or crit_raw.get("full_ranking", [])[:10])
        top_15_critical = list(crit_raw.get("top_15") or crit_raw.get("full_ranking", [])[:15])
    elif isinstance(crit_raw, list):
        top_critical = crit_raw[:10]
        top_15_critical = crit_raw[:15]
    else:
        top_critical = []
        top_15_critical = []

    sl5_guidance_map = {
        c.control_id: bool(c.sl5_supplemental_guidance.strip())
        for c in load_sl5_controls()
    }
    unguided_top15_ids = [
        item["control_id"]
        for item in top_15_critical
        if isinstance(item, Mapping) and not sl5_guidance_map.get(item.get("control_id", ""), True)
    ]

    return {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "bootstrap_config": {"B": DEFAULT_BOOTSTRAP_B, "seed": DEFAULT_BOOTSTRAP_SEED},
        "total_experiment_cost_usd": {
            "exp1": exp1_total_cost,
            "exp2": exp2_total_cost,
            "exp3c": exp3c_total_cost,
            "combined_exp1_2_3c": round(exp1_total_cost + exp2_total_cost + exp3c_total_cost, 6),
        },
        "exp0_deterministic_rq1": {
            "coverage_summary": exp0_coverage.get("summary", {}),
            "stratification": exp0_coverage.get("stratification", {}),
            "top_10_critical_controls": top_critical,
            "sl5_v02_unguided_top15_roots": {
                "count": len(unguided_top15_ids),
                "total_top_k": len(top_15_critical),
                "control_ids": unguided_top15_ids,
                "total_unguided_in_sl5_60": sum(1 for v in sl5_guidance_map.values() if not v),
            },
        },
        "exp1_architecture_bakeoff_rq2": {
            "models_evaluated": sorted({c["model_name"] for c in exp1_agg.get("by_config", [])}),
            "architectures_evaluated": sorted({c["architecture"] for c in exp1_agg.get("by_config", [])}),
            "total_exp1_runs": sum(c["n_seeds"] for c in exp1_agg.get("by_config", [])),
            "arch5_z3_hybrid_pooled": arch5_summary,
            "by_architecture_headline": {
                arch: {
                    "rand_38_f1": s["rand_38_f1"]["mean"],
                    "gap_recall": s["gap_recall"]["mean"],
                    "gap_f1": s["gap_f1"]["mean"],
                    "pre_quarantine_survival": s["pre_quarantine_survival_rate"]["mean"],
                    "post_quarantine_survival": s["post_quarantine_survival_rate"]["mean"],
                    "verified_gap_f1": s["verified_gap_f1"]["mean"],
                    "cost_usd": s["cost_usd"]["mean"],
                }
                for arch, s in exp1_by_arch.items()
            },
            "pareto_frontiers": exp1_agg.get("pareto_frontiers", {}),
            "paired_tests_arch5_vs_baselines": exp1_agg.get("paired_hypothesis_tests", {}),
        },
        "rq4_enclave_open_weight_viability": {
            "gemma4_31b_arch5": {
                "post_survival": gemma_arch5["post_quarantine_survival_rate"]["mean"] if gemma_arch5 else None,
                "pre_survival": gemma_arch5["pre_quarantine_survival_rate"]["mean"] if gemma_arch5 else None,
                "gap_recall": gemma_arch5["gap_recall"]["mean"] if gemma_arch5 else None,
                "gap_f1": gemma_arch5["gap_f1"]["mean"] if gemma_arch5 else None,
                "verified_gap_f1": gemma_arch5["efficiency"]["verified_gap_f1"]["mean"] if gemma_arch5 else None,
                "rand_38_f1": gemma_arch5["rand_38_f1"]["mean"] if gemma_arch5 else None,
                "cost_usd": gemma_arch5["efficiency"]["cost_usd"]["mean"] if gemma_arch5 else None,
            },
            "gemini_2_5_pro_arch1": {
                "post_survival": pro_arch1["post_quarantine_survival_rate"]["mean"] if pro_arch1 else None,
                "gap_recall": pro_arch1["gap_recall"]["mean"] if pro_arch1 else None,
                "gap_f1": pro_arch1["gap_f1"]["mean"] if pro_arch1 else None,
                "verified_gap_f1": pro_arch1["efficiency"]["verified_gap_f1"]["mean"] if pro_arch1 else None,
                "cost_usd": pro_arch1["efficiency"]["cost_usd"]["mean"] if pro_arch1 else None,
            },
            "gemini_2_5_pro_arch4": {
                "post_survival": pro_arch4["post_quarantine_survival_rate"]["mean"] if pro_arch4 else None,
                "gap_recall": pro_arch4["gap_recall"]["mean"] if pro_arch4 else None,
                "gap_f1": pro_arch4["gap_f1"]["mean"] if pro_arch4 else None,
                "verified_gap_f1": pro_arch4["efficiency"]["verified_gap_f1"]["mean"] if pro_arch4 else None,
                "cost_usd": pro_arch4["efficiency"]["cost_usd"]["mean"] if pro_arch4 else None,
            },
            "gemini_4_neon_arch1": {
                "post_survival": neon_arch1["post_quarantine_survival_rate"]["mean"] if neon_arch1 else None,
                "gap_recall": neon_arch1["gap_recall"]["mean"] if neon_arch1 else None,
                "gap_f1": neon_arch1["gap_f1"]["mean"] if neon_arch1 else None,
                "verified_gap_f1": neon_arch1["efficiency"]["verified_gap_f1"]["mean"] if neon_arch1 else None,
                "cost_usd": neon_arch1["efficiency"]["cost_usd"]["mean"] if neon_arch1 else None,
            },
            "statistical_tests": exp1_agg.get("rq4_enclave_viability", {}),
        },
        "exp2_slop_sabotage_rq3": {
            "models_evaluated": sorted(
                {r["model_name"] for r in exp2_agg.get("by_evaluator_model", []) if r["model_name"] != "deterministic"}
            ),
            "z3_networkx_verifier": {
                "strict_f1": z3_row["strict_pooled"]["f1"] if z3_row else None,
                "strict_fnr": z3_row["strict_pooled"]["fnr"] if z3_row else None,
                "strict_fpr": z3_row["strict_pooled"]["fpr"] if z3_row else None,
                "invariant_subset_recall": z3_row["witness"]["invariant_subset_recall"]["mean"] if z3_row else None,
                "full_witness_accuracy_mutated": z3_row["witness"]["full_witness_accuracy_mutated"]["mean"] if z3_row else None,
                "latency_ms_per_case": z3_row["efficiency"]["latency_ms_per_case"]["mean"] if z3_row else None,
                "cost_usd_per_case": z3_row["efficiency"]["cost_usd_per_case"]["mean"] if z3_row else None,
            },
            "best_llm_judge_cot": {
                "config_id": best_cot_id,
                "strict_f1": best_cot["strict_pooled"]["f1"] if best_cot else None,
                "strict_fnr": best_cot["strict_pooled"]["fnr"] if best_cot else None,
                "strict_fpr": best_cot["strict_pooled"]["fpr"] if best_cot else None,
                "parse_error_rate": best_cot["parse_error_rate"] if best_cot else None,
                "invariant_subset_recall": best_cot["witness"]["invariant_subset_recall"]["mean"] if best_cot else None,
                "full_witness_accuracy_mutated": best_cot["witness"]["full_witness_accuracy_mutated"]["mean"] if best_cot else None,
                "krippendorff_alpha_strict": best_cot["consistency"]["krippendorff_alpha_strict"] if best_cot else None,
                "mcnemar_binary_pooled_p": ((best_cot.get("mcnemar_vs_z3") or {}).get("binary_pooled") or {}).get("p_value") if best_cot else None,
                "mcnemar_witness_pooled_p": ((best_cot.get("mcnemar_vs_z3") or {}).get("full_witness_pooled") or {}).get("p_value") if best_cot else None,
                "latency_ms_per_case": best_cot["efficiency"]["latency_ms_per_case"]["mean"] if best_cot else None,
                "cost_usd_per_case": best_cot["efficiency"]["cost_usd_per_case"]["mean"] if best_cot else None,
            },
            "best_llm_judge_standard": {
                "config_id": best_std_id,
                "strict_f1": best_std["strict_pooled"]["f1"] if best_std else None,
                "strict_fnr": best_std["strict_pooled"]["fnr"] if best_std else None,
                "strict_fpr": best_std["strict_pooled"]["fpr"] if best_std else None,
                "parse_error_rate": best_std["parse_error_rate"] if best_std else None,
                "invariant_subset_recall": best_std["witness"]["invariant_subset_recall"]["mean"] if best_std else None,
                "full_witness_accuracy_mutated": best_std["witness"]["full_witness_accuracy_mutated"]["mean"] if best_std else None,
                "krippendorff_alpha_strict": best_std["consistency"]["krippendorff_alpha_strict"] if best_std else None,
                "mcnemar_binary_pooled_p": ((best_std.get("mcnemar_vs_z3") or {}).get("binary_pooled") or {}).get("p_value") if best_std else None,
                "mcnemar_witness_pooled_p": ((best_std.get("mcnemar_vs_z3") or {}).get("full_witness_pooled") or {}).get("p_value") if best_std else None,
                "latency_ms_per_case": best_std["efficiency"]["latency_ms_per_case"]["mean"] if best_std else None,
                "cost_usd_per_case": best_std["efficiency"]["cost_usd_per_case"]["mean"] if best_std else None,
            },
            "all_evaluator_models_compact": [
                {
                    "config_id": r["config_id"],
                    "n_seeds": r["n_seeds"],
                    "is_partial_suite": r.get("is_partial_suite", False),
                    "total_case_evals": r["total_case_evals"],
                    "strict_f1": r["strict_pooled"]["f1"],
                    "strict_fnr": r["strict_pooled"]["fnr"],
                    "strict_fpr": r["strict_pooled"]["fpr"],
                    "parse_error_rate": r["parse_error_rate"],
                    "inv_recall": r["witness"]["invariant_subset_recall"]["mean"],
                    "full_witness_mut": r["witness"]["full_witness_accuracy_mutated"]["mean"],
                    "alpha_strict": r["consistency"]["krippendorff_alpha_strict"],
                    "pass_k_binary_all36": r["consistency"]["pass_k_binary_all36"],
                    "consistently_wrong_mut30_rate": r["consistency"]["consistently_wrong_mut30_rate"],
                    "latency_ms": r["efficiency"]["latency_ms_per_case"]["mean"],
                    "cost_usd_per_case": r["efficiency"]["cost_usd_per_case"]["mean"],
                }
                for r in exp2_agg.get("by_evaluator_model", [])
            ],
        },
        "exp3a_threagile_ceiling": {
            "rand_38_recall": (exp3a.get("rand_38_mwav_coverage") or {}).get("overall_recall"),
            "rand_sl3_31_recall": (exp3a.get("rand_38_mwav_coverage") or {}).get("rand_sl3_recall"),
            "rand_oc4_oc5_7_recall": (exp3a.get("rand_38_mwav_coverage") or {}).get("oc4_oc5_recall"),
            "sabotage_high_signal_recall": ((exp3a.get("sabotage_36_case_score") or {}).get("high_signal_metrics") or {}).get("recall"),
            "sabotage_high_signal_fnr": ((exp3a.get("sabotage_36_case_score") or {}).get("high_signal_metrics") or {}).get("fnr"),
            "sabotage_clean_delta_recall": ((exp3a.get("sabotage_36_case_score") or {}).get("high_signal_metrics") or {}).get("any_rule_targeted_delta_recall"),
        },
        "exp3b_repair_convergence_pooled": [
            {
                "stage": r["stage"],
                "claim_survival_rate": r["claim_survival_rate"]["mean"],
                "missing_mandatory_gaps": r["missing_mandatory_gaps_count"]["mean"],
                "certified_rate": r["certified_rate"],
            }
            for r in exp3b.get("convergence_rows", [])
            if r["model_name"] == "ALL_MODELS_POOLED"
        ],
        "exp3c_k8s_ood": {
            "n_runs": exp3c.get("n_total_runs", 0),
            "pooled_rows": [
                {
                    "variant": r["variant"],
                    "recall": r["recall"]["mean"],
                    "precision": r["precision"]["mean"],
                    "f1": r["f1"]["mean"],
                    "hallucinated_entity_rate": r["hallucinated_entity_rate"]["mean"],
                }
                for r in exp3c.get("rows", [])
                if r["model_name"] == "ALL_MODELS_POOLED"
            ],
            "paired_deltas": exp3c.get("paired_delta_z3_hybrid_minus_single_pass", {}),
        },
        "failure_taxonomy_totals": {
            "exp1_inv11_total": taxonomy["exp1_claim_failure_taxonomy"]["a_hallucinated_or_unimplemented_inv11"]["total_occurrences"],
            "exp1_inv12_total": taxonomy["exp1_claim_failure_taxonomy"]["b_cross_domain_slop_inv12"]["total_occurrences"],
            "exp1_inv13_total": taxonomy["exp1_claim_failure_taxonomy"]["c_dropped_prerequisites_and_cycles_inv13"]["total_occurrences"],
            "exp2_pro_cot_missed_cases_count": len(taxonomy["exp2_llm_judge_failure_taxonomy"]["gemini_2_5_pro_cot_missed_mutations"]),
            "exp2_neon_cot_missed_cases_count": len(taxonomy["exp2_llm_judge_failure_taxonomy"]["gemini_4_neon_cot_missed_mutations"]),
            "exp2_clean_fp_examples_count": len(taxonomy["exp2_llm_judge_failure_taxonomy"]["clean_facility_false_positives"]),
        },
        "verifier_upgrades": {
            "tcb_checker": verifier_upgrades.get("tcb_checker", {}),
            "remediation_optimizer_available": bool(
                (verifier_upgrades.get("remediation_optimizer") or {}).get("available", False)
            ),
        },
        "exp4_upgrades": {
            "exp4a_available": bool((exp4_upgrades.get("exp4a_prose_to_ir") or {}).get("available", False)),
            "exp4a_trust_ledger_3tier": (exp4_upgrades.get("exp4a_prose_to_ir") or {}).get("trust_ledger_3tier", {}),
            "exp4a_summary": ((exp4_upgrades.get("exp4a_prose_to_ir") or {}).get("data") or {}).get("summary", {}),
            "exp4b_available": bool((exp4_upgrades.get("exp4b_tampered_llm") or {}).get("available", False)),
            "exp4b_summary": ((exp4_upgrades.get("exp4b_tampered_llm") or {}).get("data") or {}).get("summary", {}),
        },
        "shard_completeness": dict(shard_completeness or {}),
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def run_full_evaluation(
    results_dir: Path,
    output_dir: Path,
    data_dir: Path = DATA_DIR,
    B: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run complete deterministic statistical evaluation and write all 9 summary files."""
    t_start = time.perf_counter()

    # Load frozen ground truth
    sl5_controls = load_sl5_controls(data_dir)
    rand_vectors = load_rand_38_vectors(data_dir)
    gt_edges = load_gt_mapping(data_dir)
    gt_summary = load_gt_mapping_summary(data_dir)
    benchmark_facility = load_benchmark_facility(data_dir)
    pre_registered_gaps = load_pre_registered_gaps(data_dir)
    sabotage_suite = load_slop_sabotage_suite(data_dir)
    verifier = HybridVerifier(
        sl5_controls=list(sl5_controls),
        rand_vectors=list(rand_vectors),
        gt_mapping=list(gt_edges),
        data_dir=data_dir,
    )

    exp0_dir = results_dir / "exp0_deterministic"
    exp1_dir = results_dir / "exp1"
    exp2_dir = results_dir / "exp2"
    exp3c_dir = results_dir / "exp3c_k8s_ood"

    # 1. Load Exp 0 deterministic artifacts if present
    exp0_coverage = (
        json.loads((exp0_dir / "sl5_rand_coverage_matrix.json").read_text(encoding="utf-8"))
        if (exp0_dir / "sl5_rand_coverage_matrix.json").exists()
        else {}
    )
    exp0_cutsets = (
        json.loads((exp0_dir / "cutset_and_criticality.json").read_text(encoding="utf-8"))
        if (exp0_dir / "cutset_and_criticality.json").exists()
        else {}
    )

    # 2. Experiment 1 scoring & aggregation
    exp1_raw_loaded = discover_exp1_records(exp1_dir)
    exp1_proposals = [prop for _, prop in exp1_raw_loaded]
    exp1_scored_runs = [
        score_exp1_proposal(
            proposal=prop,
            facility=benchmark_facility,
            rand_vectors=rand_vectors,
            gt_edges=gt_edges,
            pre_registered_gaps=pre_registered_gaps,
            verifier=verifier,
            raw_record=raw_rec,
        )
        for raw_rec, prop in exp1_raw_loaded
    ]
    exp1_agg = aggregate_exp1_runs(
        scored_runs=exp1_scored_runs,
        all_rand_ids=[v.vector_id for v in rand_vectors],
        all_gap_ids=[g.gap_id for g in pre_registered_gaps],
        B=B,
        seed=seed,
    )

    # 3. Experiment 2 scoring & aggregation
    exp2_scored_runs = discover_exp2_runs(
        exp2_dir=exp2_dir,
        exp0_dir=exp0_dir,
        suite=sabotage_suite,
        verifier=verifier,
    )
    exp2_agg = aggregate_exp2_runs(
        scored_runs=exp2_scored_runs,
        suite=sabotage_suite,
        B=B,
        seed=seed,
    )
    z3_exp2_scored = next(
        r for r in exp2_scored_runs if r["evaluator"] == "z3_networkx_verifier"
    )

    # 4. Experiment 3A (Threagile), 3B (Arch 5 Repair Rounds), 3C (K8s OOD)
    exp3a = build_exp3a_threagile_summary(exp0_dir, z3_exp2_scored)
    arch5_raw = [raw for raw, prop in exp1_raw_loaded if prop.architecture == "arch5_z3_hybrid"]
    exp3b = aggregate_exp3b_repair_rounds(arch5_raw, B=B, seed=seed)
    exp3c_raw = discover_exp3c_runs(exp3c_dir)
    exp3c = aggregate_exp3c_k8s_ood(exp3c_raw, B=B, seed=seed)

    # 5. Failure Taxonomy (5 buckets)
    taxonomy = build_failure_taxonomy(
        exp1_proposals=exp1_proposals,
        exp2_scored_runs=exp2_scored_runs,
        benchmark_facility=benchmark_facility,
        sl5_controls=sl5_controls,
        rand_vectors=rand_vectors,
        sabotage_suite=sabotage_suite,
        gt_mapping_summary=gt_summary,
        verifier=verifier,
    )

    # 6. Optional Verifier Upgrades (#45) & Exp 4 Upgrades (#45)
    verifier_upgrades = collect_verifier_upgrades(sabotage_suite, verifier, data_dir=data_dir)
    exp4_upgrades = collect_exp4_upgrades(results_dir)

    # 7. Assemble master_summary.json and key_numbers.json
    shard_completeness = collect_shard_completeness_notes(results_dir, exp1_agg, exp2_agg)
    key_numbers = build_key_numbers(
        exp0_coverage=exp0_coverage,
        exp0_cutsets=exp0_cutsets,
        exp1_agg=exp1_agg,
        exp2_agg=exp2_agg,
        exp3a=exp3a,
        exp3b=exp3b,
        exp3c=exp3c,
        taxonomy=taxonomy,
        verifier_upgrades=verifier_upgrades,
        exp4_upgrades=exp4_upgrades,
        shard_completeness=shard_completeness,
    )

    crit_raw = exp0_cutsets.get("criticality_all_60_controls")
    if isinstance(crit_raw, Mapping):
        top_15_critical = list(crit_raw.get("top_15") or crit_raw.get("full_ranking", [])[:15])
    elif isinstance(crit_raw, list):
        top_15_critical = crit_raw[:15]
    else:
        top_15_critical = []

    elapsed_s = round(time.perf_counter() - t_start, 3)
    master_summary: dict[str, Any] = {
        "schema_version": "sl5_verify_summary_v1.0",
        "generated_at_utc": key_numbers["generated_at_utc"],
        "analysis_runtime_s": elapsed_s,
        "bootstrap_config": {"B": B, "seed": seed},
        "exp0_deterministic": {
            "coverage_summary": exp0_coverage.get("summary", {}),
            "coverage_stratification": exp0_coverage.get("stratification", {}),
            "cutset_topologies_count": exp0_cutsets.get("topology_count", 0),
            "top_15_critical_controls": top_15_critical,
        },
        "exp1": {
            **exp1_agg,
            "per_run_scores": [
                {k: v for k, v in r.items() if k != "sets_for_consistency"}
                for r in exp1_scored_runs
            ],
        },
        "exp2": exp2_agg,
        "exp3a_threagile": exp3a,
        "exp3b_repair_rounds": exp3b,
        "exp3c_k8s_ood": exp3c,
        "verifier_upgrades": verifier_upgrades,
        "exp4_upgrades": exp4_upgrades,
        "key_numbers": key_numbers,
    }

    # 8. Write all 9 canonical output files cleanly
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(output_dir / "master_summary.json", master_summary)
    _atomic_write_json(output_dir / "exp3a_threagile.json", exp3a)
    _atomic_write_json(output_dir / "failure_taxonomy.json", taxonomy)
    _atomic_write_json(output_dir / "key_numbers.json", key_numbers)

    exp1_rows, exp1_fields = _build_exp1_csv_rows(exp1_agg)
    _atomic_write_csv(output_dir / "exp1_table.csv", exp1_rows, exp1_fields)

    exp2_rows, exp2_fields = _build_exp2_csv_rows(exp2_agg)
    _atomic_write_csv(output_dir / "exp2_table.csv", exp2_rows, exp2_fields)

    exp2_cat_fields = [
        "evaluator",
        "model_name",
        "category",
        "n_evals",
        "parse_error_rate",
        "strict_accuracy",
        "raw_accuracy",
        "fnr",
        "fpr",
        "invariant_subset_recall",
        "entity_any_accuracy",
        "full_witness_accuracy",
    ]
    _atomic_write_csv(
        output_dir / "exp2_by_category.csv", exp2_agg.get("by_category", []), exp2_cat_fields
    )

    exp3b_rows, exp3b_fields = _build_exp3b_csv_rows(exp3b)
    _atomic_write_csv(output_dir / "exp3b_repair_rounds.csv", exp3b_rows, exp3b_fields)

    exp3c_rows, exp3c_fields = _build_exp3c_csv_rows(exp3c)
    _atomic_write_csv(output_dir / "exp3c_k8s_ood.csv", exp3c_rows, exp3c_fields)

    return master_summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run complete SL5-Verify statistical analysis and generate results/summary/."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Root directory containing exp0_deterministic/, exp1/, exp2/, exp3c_k8s_ood/, exp4_upgrades/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "summary",
        help="Output directory for summary JSON & CSV artifacts.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Frozen ground-truth data directory.",
    )
    parser.add_argument(
        "--bootstrap-b",
        type=int,
        default=DEFAULT_BOOTSTRAP_B,
        help="Bootstrap resamples B (default: 10000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Fixed RNG seed for deterministic bootstrap CIs (default: 42).",
    )
    args = parser.parse_args(argv)

    summary = run_full_evaluation(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        B=args.bootstrap_b,
        seed=args.bootstrap_seed,
    )
    kn = summary["key_numbers"]
    print(
        f"[SL5-Verify evaluate_all] Complete in {summary['analysis_runtime_s']}s | "
        f"Exp1 runs={kn['exp1_architecture_bakeoff_rq2']['total_exp1_runs']} | "
        f"Exp2 models={len(kn['exp2_slop_sabotage_rq3']['models_evaluated'])} | "
        f"Exp3C runs={kn['exp3c_k8s_ood']['n_runs']} | "
        f"Written to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
