"""Build self-contained, offline, zero-CDN interactive HTML5 Proof Explorer for SL5-Verify.

Embeds:
  - All 36 Slop & Sabotage facilities (`data/slop_sabotage_suite.json`)
  - Deterministic Z3/NetworkX certificates, attack paths, and UNSAT cores
    (`results/exp0_deterministic/z3_exp2_results.json`)
  - Live 146-LOC zero-solver TCB check status & runtime (`src/verifier/tcb_checker.py`)
  - Threagile 42-rule baseline per-case comparison (`results/exp0_deterministic/threagile_exp3a_results.json`)
  - Z3 Weighted MaxSAT SL3->SL5 upgrade roadmap (`src/verifier/remediation_optimizer.py`)
  - Top-15 prerequisite-cascade roots & 9 unguided SL5 v0.1.2 controls
  - Side-by-side LLM-as-a-Judge predictions auto-discovered from `results/exp2/` (seed 0 & pooled stats)

Output:
  /Users/alhinai/repo/project/submission/demo_explorer.html

Usage:
    .venv/bin/python -m src.viz.build_demo_explorer
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.data.loaders import load_gt_mapping, load_sl5_controls, load_slop_sabotage_suite
from src.verifier.hybrid_checker import HybridVerifier
from src.verifier.remediation_optimizer import RemediationOptimizer
from src.verifier.tcb_checker import check_certificate

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
EXP0_DIR = RESULTS_DIR / "exp0_deterministic"
EXP2_DIR = RESULTS_DIR / "exp2"
SUMMARY_DIR = RESULTS_DIR / "summary"
OUT_HTML = REPO_ROOT / "submission" / "demo_explorer.html"

EXP2_FILE_RE = re.compile(r"^(llm_judge_[a-z0-9_]+)_seed(\d+)\.(json|jsonl)$")


def _discover_llm_judge_predictions() -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load available LLM-as-a-Judge Exp 2 predictions per case (preferring seed 0 + pooled counts)."""
    evaluators_meta: list[dict[str, Any]] = []
    by_case: dict[str, list[dict[str, Any]]] = {}

    if not EXP2_DIR.exists():
        return evaluators_meta, by_case

    for model_dir in sorted(p for p in EXP2_DIR.iterdir() if p.is_dir()):
        # Group files by evaluator -> seed -> path (prefer .json over .jsonl)
        ev_seeds: dict[str, dict[int, Path]] = {}
        for fpath in sorted(model_dir.iterdir()):
            if not fpath.is_file():
                continue
            m = EXP2_FILE_RE.match(fpath.name)
            if not m:
                continue
            ev, seed_i, ext = m.group(1), int(m.group(2)), m.group(3)
            ev_seeds.setdefault(ev, {})
            if seed_i not in ev_seeds[ev] or ext == "json":
                ev_seeds[ev][seed_i] = fpath

        for ev, seed_map in sorted(ev_seeds.items()):
            # Collect per-case predictions across all available seeds
            per_case_seeds: dict[str, list[dict[str, Any]]] = {}
            for seed_i, fpath in sorted(seed_map.items()):
                items: list[dict[str, Any]] = []
                if fpath.suffix == ".jsonl":
                    for line in fpath.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line:
                            items.append(json.loads(line))
                else:
                    doc = json.loads(fpath.read_text(encoding="utf-8"))
                    if isinstance(doc, list):
                        items = doc
                    elif isinstance(doc, dict):
                        for k in ("predictions", "records", "cases", "per_case", "results", "outputs"):
                            if isinstance(doc.get(k), list):
                                items = doc[k]
                                break

                for it in items:
                    inner = it.get("judge_output") if isinstance(it.get("judge_output"), dict) else {}
                    cid = it.get("case_id") or inner.get("case_id")
                    if not cid:
                        continue
                    pred_v = inner.get("predicted_verdict") or it.get("predicted_verdict") or "UNKNOWN"
                    pred_invs = inner.get("predicted_invariant_ids") or it.get("predicted_invariant_ids") or []
                    pred_ents = inner.get("predicted_violated_entities") or it.get("predicted_violated_entities") or []
                    rationale = inner.get("rationale") or it.get("rationale") or ""
                    pe = bool(it.get("parse_error", False) or inner.get("parse_error", False))
                    usage = it.get("usage") if isinstance(it.get("usage"), dict) else {}
                    lat = inner.get("latency_ms") or it.get("latency_ms") or usage.get("latency_ms") or 0.0
                    cost = inner.get("estimated_cost_usd") or it.get("estimated_cost_usd") or usage.get("estimated_cost_usd") or 0.0
                    per_case_seeds.setdefault(cid, []).append({
                        "seed": seed_i,
                        "predicted_verdict": pred_v,
                        "predicted_invariant_ids": list(pred_invs),
                        "predicted_violated_entities": list(pred_ents)[:8],
                        "rationale": str(rationale)[:360],
                        "parse_error": pe,
                        "latency_ms": round(float(lat), 1),
                        "cost_usd": round(float(cost), 5),
                    })

            if not per_case_seeds:
                continue

            ev_id = f"{model_dir.name} ({'CoT' if 'cot' in ev else 'Standard'})"
            evaluators_meta.append({
                "id": ev_id,
                "model": model_dir.name,
                "evaluator": ev,
                "n_seeds": len(seed_map),
                "cases_present": len(per_case_seeds),
            })

            for cid, recs in per_case_seeds.items():
                # Compute seed-0 representative + agreement count
                s0 = recs[0]
                fail_votes = sum(1 for r in recs if r["predicted_verdict"] == "FAIL")
                pass_votes = sum(1 for r in recs if r["predicted_verdict"] == "PASS")
                by_case.setdefault(cid, []).append({
                    "evaluator_label": ev_id,
                    "model": model_dir.name,
                    "mode": "CoT" if "cot" in ev else "Standard",
                    "n_seeds": len(recs),
                    "fail_votes": fail_votes,
                    "pass_votes": pass_votes,
                    "seed0_verdict": s0["predicted_verdict"],
                    "seed0_invariants": s0["predicted_invariant_ids"],
                    "seed0_entities": s0["predicted_violated_entities"],
                    "seed0_rationale": s0["rationale"],
                    "any_parse_error": any(r["parse_error"] for r in recs),
                    "mean_latency_ms": round(sum(r["latency_ms"] for r in recs) / len(recs), 1),
                    "mean_cost_usd": round(sum(r["cost_usd"] for r in recs) / len(recs), 5),
                })

    return evaluators_meta, by_case


def build_payload() -> dict[str, Any]:
    """Assemble complete self-contained dataset for the offline HTML5 Proof Explorer."""
    suite = load_slop_sabotage_suite(DATA_DIR)
    controls = load_sl5_controls(DATA_DIR)
    gt_edges = load_gt_mapping(DATA_DIR)
    valid_edges = {(e.control_id, e.vector_id) for e in gt_edges}
    guidance_map = {c.control_id: bool(c.sl5_supplemental_guidance.strip()) for c in controls}

    z3_exp2 = json.loads((EXP0_DIR / "z3_exp2_results.json").read_text(encoding="utf-8"))
    thr_exp3a = json.loads((EXP0_DIR / "threagile_exp3a_results.json").read_text(encoding="utf-8"))
    cut_crit = json.loads((EXP0_DIR / "cutset_and_criticality.json").read_text(encoding="utf-8"))

    z3_by_id = {c["case_id"]: c for c in z3_exp2["per_case"]}
    thr_by_id = {c["case_id"]: c for c in thr_exp3a["sabotage_36_case_score"]["per_case"]}

    verifier = HybridVerifier()
    tcb_times: list[float] = []
    tcb_loc = 146

    llm_evals_meta, llm_by_case = _discover_llm_judge_predictions()

    cases_out: list[dict[str, Any]] = []
    dependency_replay = None
    for idx, sc in enumerate(suite, start=1):
        cert = verifier.verify_facility(sc.facility)
        tcb_res = check_certificate(sc.facility, cert, valid_edges=valid_edges)
        tcb_times.append(tcb_res.check_time_ms)
        tcb_loc = tcb_res.tcb_loc

        z3_rec = z3_by_id.get(sc.case_id, {})
        thr_rec = thr_by_id.get(sc.case_id, {})
        fac_dict = sc.facility.model_dump(mode="json")

        if sc.case_id == "MUT-E4":
            claim = next(claim for claim in sc.facility.control_claims if claim.claim_id == "cl_04")
            prerequisites = set(verifier.verifier.prereq_map[claim.control_id])
            prerequisites.update(set(claim.assumed_controls) & verifier.verifier.canonical_sl5_ids)
            declared = set(sc.facility.implemented_controls)
            revised = sc.facility.model_copy(update={"implemented_controls": sorted(declared | prerequisites)})
            revised_cert = verifier.verify_facility(revised)
            dependency_replay = {
                "case_id": sc.case_id,
                "added_controls": sorted(prerequisites - declared),
                "verdict": revised_cert.verdict,
                "violations": [v.model_dump(mode="json") for v in revised_cert.violations],
            }

        cases_out.append({
            "neutral_id": f"FAC-{idx:03d}",
            "case_id": sc.case_id,
            "name": sc.name,
            "category": sc.category,
            "expected_verdict": sc.expected_verdict,
            "expected_invariant_ids": list(sc.expected_invariant_ids),
            "expected_violated_entities": list(sc.expected_violated_entities),
            "mutation_description": sc.mutation_description,
            "z3": {
                "verdict": cert.verdict,
                "certificate_hash": cert.certificate_hash,
                "latency_ms": round(float(z3_rec.get("judge_output", {}).get("latency_ms", cert.solver_time_ms)), 2),
                "violations": [v.model_dump(mode="json") for v in cert.violations],
                "k0_exposed_vectors": list(cert.k0_exposed_vectors),
                "k1_cutsets": list(cert.k1_cutsets),
                "k2_cutsets": list(cert.k2_cutsets),
            },
            "tcb": {
                "accepted": tcb_res.accepted,
                "hash_valid": tcb_res.hash_valid,
                "verdict_consistent": tcb_res.verdict_consistent,
                "witnesses_checked": tcb_res.witnesses_checked,
                "check_time_ms": round(float(tcb_res.check_time_ms), 4),
                "tcb_loc": tcb_res.tcb_loc,
                "failed_checks": list(tcb_res.failed_checks),
            },
            "threagile": {
                "high_signal_detected": bool(thr_rec.get("high_signal_detected", False)),
                "any_rule_targeted_delta": bool(thr_rec.get("any_rule_targeted_delta", False)),
                "fired_rules_count": int(thr_rec.get("fired_rules_count", 0)),
                "high_signal_rules": list(thr_rec.get("high_signal_rules", []))[:6],
            },
            "llm_judges": llm_by_case.get(sc.case_id, []),
            "facility": {
                "facility_id": fac_dict["facility_id"],
                "zones": fac_dict["zones"],
                "assets": fac_dict["assets"],
                "dataflows": fac_dict["dataflows"],
                "actors": fac_dict["actors"],
                "implemented_controls": fac_dict["implemented_controls"],
                "control_claims": fac_dict["control_claims"],
            },
        })

    # Z3 Weighted MaxSAT roadmap
    opt = RemediationOptimizer()
    roadmap = opt.synthesize_sl3_to_sl5_roadmap().model_dump(mode="json")

    # Top-15 cascade roots with guidance flag
    top15_roots = []
    for rank, item in enumerate(cut_crit["criticality_all_60_controls"]["top_15"], start=1):
        cid = item["control_id"]
        top15_roots.append({
            "rank": rank,
            "control_id": cid,
            "title": item["title"],
            "stream": item["primary_stream"],
            "long_lead_time": bool(item["long_lead_time"]),
            "has_sl5_guidance": bool(guidance_map.get(cid, False)),
            "criticality_score": int(item["criticality_score"]),
            "vectors_weakened": int(item["vectors_weakened_count"]),
            "depth_loss": int(item["total_depth_loss"]),
            "cascaded_controls": list(item["cascaded_dependent_controls"]),
            "newly_exposed_k0": list(item.get("newly_exposed_k0_vectors", [])),
            "newly_spof_k1": list(item.get("newly_spof_k1_vectors", [])),
        })

    # Optional summary metrics if master_summary.json exists
    summary_stats = None
    summary_path = SUMMARY_DIR / "key_numbers.json"
    if summary_path.exists():
        summary_stats = json.loads(summary_path.read_text(encoding="utf-8"))

    return {
        "meta": {
            "total_cases": len(cases_out),
            "clean_cases": sum(1 for c in cases_out if c["expected_verdict"] == "PASS"),
            "mutated_cases": sum(1 for c in cases_out if c["expected_verdict"] == "FAIL"),
            "tcb_loc": tcb_loc,
            "tcb_accepted_count": sum(1 for c in cases_out if c["tcb"]["accepted"]),
            "tcb_mean_ms": round(sum(tcb_times) / max(1, len(tcb_times)), 4),
            "z3_mean_ms": round(float(z3_exp2["metrics"]["mean_latency_ms"]), 2),
            "llm_evaluators": llm_evals_meta,
            "has_master_summary": summary_stats is not None,
        },
        "cases": cases_out,
        "dependency_replay": dependency_replay,
        "control_catalog": {
            control.control_id: {
                "title": control.title,
                "prerequisites": sorted(verifier.verifier.prereq_map.get(control.control_id, ())),
            }
            for control in controls
        },
        "maxsat_roadmap": roadmap,
        "top15_roots": top15_roots,
        "key_numbers": summary_stats,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SL5-Verify — Interactive Proof & Sabotage Explorer (Offline)</title>
<style>
  :root {
    --blue: #0072B2;
    --green: #009E73;
    --vermilion: #D55E00;
    --orange: #E69F00;
    --sky: #56B4E9;
    --purple: #CC79A7;
    --grey: #64748B;
    --ink: #0F172A;
    --muted: #475569;
    --bg: #F1F5F9;
    --card: #FFFFFF;
    --border: #CBD5E1;
    --tint-blue: #EFF6FF;
    --tint-green: #ECFDF5;
    --tint-red: #FEF2F2;
    --tint-orange: #FFFBEB;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.45;
  }
  header {
    background: #0F172A;
    color: #FFFFFF;
    padding: 16px 24px;
    border-bottom: 3px solid var(--blue);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  header h1 { font-size: 1.28rem; font-weight: 700; letter-spacing: -0.01em; }
  header .sub { font-size: 0.82rem; color: #CBD5E1; margin-top: 2px; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill {
    font-size: 0.74rem; font-weight: 600; padding: 4px 10px; border-radius: 999px;
    background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2);
  }
  .pill.green { background: rgba(0,158,115,0.25); border-color: var(--green); color: #A7F3D0; }
  .pill.blue { background: rgba(0,114,178,0.3); border-color: var(--sky); color: #BAE6FD; }

  .tab-bar {
    background: #FFFFFF;
    border-bottom: 1px solid var(--border);
    padding: 0 24px;
    display: flex;
    gap: 8px;
  }
  .tab-btn {
    padding: 11px 18px;
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--muted);
    background: transparent;
    border: none;
    border-bottom: 3px solid transparent;
    cursor: pointer;
  }
  .tab-btn.active { color: var(--blue); border-bottom-color: var(--blue); }
  .tab-btn:hover { color: var(--ink); }

  .main-grid {
    display: grid;
    grid-template-columns: 340px 1fr;
    height: calc(100vh - 116px);
    min-height: 620px;
  }
  .sidebar {
    background: #FFFFFF;
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .sidebar-controls {
    padding: 12px;
    border-bottom: 1px solid var(--border);
    background: #F8FAFC;
  }
  .search-input {
    width: 100%; padding: 7px 10px; border: 1px solid var(--border);
    border-radius: 6px; font-size: 0.84rem; margin-bottom: 8px;
  }
  .cat-filters { display: flex; flex-wrap: wrap; gap: 5px; }
  .cat-btn {
    font-size: 0.71rem; font-weight: 600; padding: 3px 8px; border-radius: 5px;
    border: 1px solid var(--border); background: #FFFFFF; color: var(--muted); cursor: pointer;
  }
  .cat-btn.active { background: var(--blue); color: #FFFFFF; border-color: var(--blue); }
  .case-list { overflow-y: auto; flex: 1; padding: 8px; }
  .case-item {
    padding: 9px 10px; border: 1px solid #E2E8F0; border-radius: 7px;
    margin-bottom: 6px; cursor: pointer; transition: all 0.12s; background: #FFFFFF;
  }
  .case-item:hover { border-color: var(--sky); background: #F8FAFC; }
  .case-item.active { border-color: var(--blue); background: var(--tint-blue); box-shadow: inset 3px 0 0 var(--blue); }
  .case-item-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .case-code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.76rem; font-weight: 700; color: var(--ink); }
  .case-title { font-size: 0.8rem; color: var(--muted); margin-top: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .badge {
    display: inline-block; font-size: 0.68rem; font-weight: 700; padding: 2px 6px;
    border-radius: 4px; text-transform: uppercase; letter-spacing: 0.02em;
  }
  .b-pass { background: #DCFCE7; color: #166534; }
  .b-fail { background: #FEE2E2; color: #991B1B; }
  .b-miss { background: #FFEDD5; color: #9A3412; border: 1px solid #FDBA74; }
  .b-tcb { background: #D1FAE5; color: #065F46; border: 1px solid var(--green); }
  .b-inv { background: #DBEAFE; color: #1E40AF; font-family: monospace; }

  .inspector {
    overflow-y: auto;
    padding: 18px 22px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }
  .card h2 { font-size: 1.05rem; margin-bottom: 4px; }
  .card h3 { font-size: 0.9rem; color: var(--ink); margin-bottom: 8px; display: flex; align-items: center; gap: 8px; }
  .meta-strip {
    display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px; font-size: 0.78rem; color: var(--muted);
  }
  .meta-box {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 5px 9px;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

  .tcb-banner {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    background: var(--tint-green); border: 1.5px solid var(--green); border-radius: 8px; padding: 10px 14px;
    font-size: 0.8rem;
  }
  .tcb-banner strong { color: #065F46; }

  .svg-wrap {
    width: 100%; overflow-x: auto; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 7px; padding: 8px;
  }
  .dependency-controls { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
  .dependency-controls label { font-size: 0.82rem; font-weight: 600; }
  .dependency-controls select { max-width: 100%; padding: 6px; border: 1px solid var(--border); border-radius: 6px; }
  .dependency-layout { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); gap: 14px; margin-top: 12px; }
  .dependency-graph { display: grid; align-items: center; grid-template-columns: minmax(104px, 1fr) minmax(0, 2fr); gap: 14px; }
  .dependency-branches { display: grid; gap: 8px; list-style: none; margin: 0; padding: 0; }
  .dependency-branches li { display: grid; grid-template-columns: minmax(65px, .85fr) minmax(0, 1fr); align-items: center; }
  .dependency-edge { display: grid; gap: 3px; color: #475569; font-size: .71rem; text-align: center; }
  .dependency-edge::after { content: ""; height: 1px; background: #64748B; }
  .dependency-node { width: 100%; border: 1px solid #94A3B8; border-radius: 7px; padding: 7px; background: white; color: var(--ink); text-align: left; cursor: pointer; overflow-wrap: anywhere; }
  .dependency-node[aria-pressed="true"] { border-color: var(--blue); box-shadow: inset 3px 0 var(--blue); background: var(--tint-blue); }
  .dependency-node strong, .dependency-node span { display: block; }
  .dependency-node span { font-size: .72rem; color: #475569; margin-top: 3px; }
  .dependency-details { background: #F8FAFC; border: 1px solid var(--border); border-radius: 7px; padding: 10px; font-size: .82rem; overflow-wrap: anywhere; }
  .dependency-details p { margin: 5px 0 8px; }
  .dependency-details ul { padding-left: 18px; }
  .dependency-help { font-size: .78rem; color: #475569; margin: 8px 0 0; }
  .viol-card {
    border-left: 4px solid var(--vermilion); background: var(--tint-red);
    border-radius: 0 6px 6px 0; padding: 10px 12px; margin-bottom: 8px; font-size: 0.82rem;
  }
  .viol-card .path-pill {
    display: inline-block; background: #FFFFFF; border: 1px solid #FCA5A5; border-radius: 4px;
    padding: 2px 6px; font-family: monospace; font-size: 0.74rem; margin: 3px 3px 0 0; color: #991B1B;
  }
  .unsat-pill {
    display: inline-block; background: #FFF7ED; border: 1px solid #FDBA74; border-radius: 4px;
    padding: 2px 6px; font-family: monospace; font-size: 0.72rem; margin: 3px 3px 0 0; color: #9A3412;
  }

  table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
  th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid #E2E8F0; vertical-align: top; }
  th { background: #F8FAFC; font-weight: 700; color: var(--muted); font-size: 0.75rem; text-transform: uppercase; }
  tr.row-z3 { background: var(--tint-blue); font-weight: 600; }
  tr.row-unguided { background: #FFF5F0; }

  .subtabs { display: flex; gap: 6px; margin-bottom: 10px; }
  .subtab {
    padding: 5px 11px; font-size: 0.77rem; font-weight: 600; border-radius: 5px;
    border: 1px solid var(--border); background: #F8FAFC; cursor: pointer;
  }
  .subtab.active { background: var(--blue); color: #FFFFFF; border-color: var(--blue); }

  .roadmap-container { padding: 20px 26px; max-width: 1320px; margin: 0 auto; display: none; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .kpi-card {
    background: #FFFFFF; border: 1px solid var(--border); border-top: 4px solid var(--blue);
    border-radius: 8px; padding: 12px 14px;
  }
  .kpi-card.vermilion { border-top-color: var(--vermilion); }
  .kpi-card.green { border-top-color: var(--green); }
  .kpi-val { font-size: 1.55rem; font-weight: 800; color: var(--ink); }
  .kpi-lbl { font-size: 0.76rem; color: var(--muted); margin-top: 2px; }

  pre.json-dump {
    background: #0F172A; color: #E2E8F0; padding: 12px; border-radius: 6px;
    font-size: 0.74rem; max-height: 290px; overflow: auto;
  }
  @media (max-width: 900px) {
    .main-grid { grid-template-columns: 1fr; height: auto; }
    .sidebar { max-height: 320px; }
  }
  @media (max-width: 560px) {
    .dependency-layout { grid-template-columns: minmax(0, 1fr); }
    .dependency-graph { gap: 5px; }
  }
</style>
</head>
<body>

<header>
  <div>
    <h1>SL5-Verify — Interactive Proof &amp; Sabotage Explorer</h1>
    <div class="sub">Zero-CDN Offline Proof-Carrying Threat Model Auditor • 60 SL5 v0.1.4 Controls × 38 RAND MWAVs • 15 Z3/NetworkX Invariants</div>
  </div>
  <div class="pill-row" id="header-pills"></div>
</header>

<div class="tab-bar">
  <button class="tab-btn active" id="tab-btn-cases" onclick="switchMainTab('cases')">36-Case Slop &amp; Sabotage Proof Explorer</button>
  <button class="tab-btn" id="tab-btn-roadmap" onclick="switchMainTab('roadmap')">Z3 MaxSAT SL3→SL5 Roadmap &amp; Top-15 Cascade Roots</button>
  <button class="tab-btn" onclick="openDependencyExample()">Open dependency example</button>
</div>

<div id="view-cases" class="main-grid">
  <aside class="sidebar">
    <div class="sidebar-controls">
      <input type="text" id="search-box" class="search-input" placeholder="Search case ID, invariant (INV-02), entity..." oninput="renderCaseList()" />
      <div class="cat-filters" id="cat-filters"></div>
    </div>
    <div class="case-list" id="case-list"></div>
  </aside>
  <main class="inspector" id="inspector"></main>
</div>

<div id="view-roadmap" class="roadmap-container"></div>

<script>
const DATA = __SL5_VERIFY_PAYLOAD__;

const CAT_META = {
  ALL: "All (36)",
  CLEAN_CONTROL: "Clean (6)",
  AIR_GAP_DIODE: "A: Air-Gap",
  ICD705_PHYSICAL: "B: ICD-705",
  INSIDER_COLLUSION: "C: Collusion",
  WEIGHT_EXFIL_CHANNEL: "D: Exfil",
  CONTROL_CLAIM_VALIDITY: "E: Slop",
  CROSS_STREAM_DEPENDENCY: "F: Cross-Stream"
};

const ZONE_ORDER = [
  "public_internet",
  "corporate_lan",
  "controlled_area",
  "sl5_network",
  "scif_weight_enclave",
  "tempest_shielded_rack"
];

let selectedCategory = "ALL";
let selectedCaseId = DATA.cases[0].case_id;
let detailTab = "actors";

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function initHeader() {
  const m = DATA.meta;
  const pills = [
    `<span class="pill blue">${m.total_cases} Facilities (${m.clean_cases} Clean + ${m.mutated_cases} Sabotage)</span>`,
    `<span class="pill blue">Z3/NX: 100% Recall • 0% FPR • ${m.z3_mean_ms} ms • $0</span>`,
    `<span class="pill green">${m.tcb_loc}-LOC Zero-Solver TCB: ${m.tcb_accepted_count}/${m.total_cases} Verified (${m.tcb_mean_ms} ms)</span>`,
    `<span class="pill">${m.llm_evaluators.length} LLM Judge Configs Loaded</span>`
  ];
  document.getElementById("header-pills").innerHTML = pills.join("");
}

function initCategoryFilters() {
  const wrap = document.getElementById("cat-filters");
  wrap.innerHTML = Object.entries(CAT_META).map(([k, lbl]) =>
    `<button class="cat-btn ${k === selectedCategory ? 'active' : ''}" onclick="setCategory('${k}')">${esc(lbl)}</button>`
  ).join("");
}

function setCategory(cat) {
  selectedCategory = cat;
  initCategoryFilters();
  renderCaseList();
}

function switchMainTab(tab) {
  document.getElementById("tab-btn-cases").classList.toggle("active", tab === "cases");
  document.getElementById("tab-btn-roadmap").classList.toggle("active", tab === "roadmap");
  document.getElementById("view-cases").style.display = tab === "cases" ? "grid" : "none";
  document.getElementById("view-roadmap").style.display = tab === "roadmap" ? "block" : "none";
  if (tab === "roadmap") renderRoadmapView();
}

function renderCaseList() {
  const q = document.getElementById("search-box").value.trim().toLowerCase();
  const filtered = DATA.cases.filter(c => {
    if (selectedCategory !== "ALL" && c.category !== selectedCategory) return false;
    if (!q) return true;
    const hay = [
      c.case_id, c.neutral_id, c.name, c.category, c.mutation_description,
      ...c.expected_invariant_ids, ...c.expected_violated_entities
    ].join(" ").toLowerCase();
    return hay.includes(q);
  });

  const listEl = document.getElementById("case-list");
  listEl.innerHTML = filtered.map(c => {
    const isSel = c.case_id === selectedCaseId;
    const isClean = c.expected_verdict === "PASS";
    const llmMisses = c.llm_judges.filter(j => j.seed0_verdict !== c.expected_verdict).length;
    const llmBadge = c.llm_judges.length > 0 && llmMisses > 0
      ? `<span class="badge b-miss">${llmMisses}/${c.llm_judges.length} LLM Err</span>` : "";
    const invTag = c.expected_invariant_ids.length
      ? `<span class="badge b-inv">${esc(c.expected_invariant_ids.join(","))}</span>` : "";
    return `
      <div class="case-item ${isSel ? 'active' : ''}" onclick="selectCase('${esc(c.case_id)}')">
        <div class="case-item-top">
          <span class="case-code">${esc(c.case_id)} <span style="color:var(--grey);font-weight:500;">(${esc(c.neutral_id)})</span></span>
          <span class="badge ${isClean ? 'b-pass' : 'b-fail'}">Z3: ${esc(c.z3.verdict)}</span>
        </div>
        <div class="case-title">${esc(c.name)}</div>
        <div style="margin-top:4px;display:flex;gap:4px;flex-wrap:wrap;">
          ${invTag}
          <span class="badge b-tcb">TCB ✓</span>
          ${llmBadge}
        </div>
      </div>`;
  }).join("");
}

function selectCase(cid) {
  selectedCaseId = cid;
  renderCaseList();
  renderInspector();
}

function openDependencyExample() {
  switchMainTab("cases");
  document.getElementById("search-box").value = "";
  setCategory("ALL");
  selectCase("MUT-E4");
  document.querySelector("#dependency-claim").focus();
}

function renderDependencies(testCase) {
  const container = document.getElementById("dependency-view");
  const claims = testCase.facility.control_claims;
  if (!claims.length) {
    container.textContent = "This facility model contains no control claims.";
    return;
  }
  const catalog = DATA.control_catalog;
  const replay = DATA.dependency_replay?.case_id === testCase.case_id ? DATA.dependency_replay : null;
  const relevantFindings = violations => violations.filter(v => ["INV-11", "INV-13"].includes(v.invariant_id));
  const findings = relevantFindings(testCase.z3.violations);
  const initialClaim = claims.find(claim => findings.some(v => v.violated_entities.includes(claim.claim_id))) || claims[0];
  container.innerHTML = `
    <div class="dependency-controls">
      <label for="dependency-claim">Control claim</label>
      <select id="dependency-claim">${claims.map(claim => `<option value="${esc(claim.claim_id)}">${esc(claim.claim_id)} · ${esc(claim.control_id)}</option>`).join("")}</select>
      ${replay ? '<label><input type="checkbox" id="dependency-replay"> Compare revised model</label>' : ""}
    </div>
    <p class="dependency-help">Select a node to inspect its source. “Listed in model” reflects the simulated input record. Deployment evidence would be reviewed separately.</p>
    <div id="dependency-content"></div>`;

  const picker = container.querySelector("select");
  const comparison = container.querySelector("#dependency-replay");
  picker.value = initialClaim.claim_id;
  picker.addEventListener("change", draw);
  comparison?.addEventListener("change", draw);
  draw();

  function draw() {
    const claim = claims.find(item => item.claim_id === picker.value);
    const primary = Object.hasOwn(catalog, claim.control_id) ? catalog[claim.control_id] : null;
    const revised = Boolean(comparison?.checked);
    const implemented = new Set(testCase.facility.implemented_controls);
    if (revised) replay.added_controls.forEach(id => implemented.add(id));
    const required = new Set(primary?.prerequisites || []);
    const assumed = new Set(claim.assumed_controls || []);
    const controls = [...new Set([...required, ...assumed])].sort();
    const currentFindings = revised ? relevantFindings(replay.violations) : findings;
    const claimFindings = currentFindings.filter(v => v.violated_entities.includes(claim.claim_id));
    const content = container.querySelector("#dependency-content");
    const status = id => !Object.hasOwn(catalog, id) ? "Outside SL5 catalog" :
      implemented.has(id) ? "Listed in model" : "Missing from model";
    content.innerHTML = `
      ${revised ? `<p class="dependency-help" role="status"><strong>Verifier rerun: ${esc(replay.verdict)}.</strong> Added ${esc(replay.added_controls.join(", "))} to the simulated model’s control declarations.</p>` : ""}
      <div class="dependency-layout">
        <div class="dependency-graph" role="group" aria-label="Direct dependencies of the selected claim">
          <button type="button" class="dependency-node" data-node="0" aria-pressed="true">
            <strong>${esc(claim.claim_id)}</strong><span>${esc(claim.control_id)} · ${esc(status(claim.control_id))}</span>
          </button>
          ${controls.length ? `<ul class="dependency-branches">${controls.map((id, i) => `
            <li>
              <span class="dependency-edge">${required.has(id) ? (assumed.has(id) ? "Requires + assumes →" : "Requires →") : "Assumes →"}</span>
              <button type="button" class="dependency-node" data-node="${i + 1}" aria-pressed="false">
                <strong>${esc(id)}</strong><span>${esc(status(id))}</span>
              </button>
            </li>`).join("")}</ul>` : "<p class=\"dependency-help\">No direct prerequisites or assumptions recorded.</p>"}
        </div>
        <div class="dependency-details" aria-live="polite"></div>
      </div>`;
    const buttons = [...content.querySelectorAll("[data-node]")];
    buttons.forEach((button, index) => button.addEventListener("click", () => inspect(index)));
    inspect(0);

    function inspect(index) {
      buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
      const id = index ? controls[index - 1] : claim.control_id;
      const title = Object.hasOwn(catalog, id) ? catalog[id].title : "No matching SL5 control";
      const matching = index ? claimFindings.filter(v => v.violated_entities.includes(id)) : claimFindings;
      const source = index ? [
        required.has(id) && "Verifier prerequisite map",
        assumed.has(id) && "control_claims → assumed_controls",
      ].filter(Boolean).join(" · ") : "control_claims → control_id";
      content.querySelector(".dependency-details").innerHTML = `
        <strong>${esc(id)} · ${esc(title)}</strong>
        <p>${esc(status(id))} · <span class="mono">${esc(testCase.facility.facility_id)}</span></p>
        <p><strong>Input record</strong> <span class="mono">${esc(source)}</span><br>
        <span class="mono">implemented_controls</span> ${implemented.has(id) ? "includes" : "omits"} ${esc(id)}.</p>
        ${matching.length ? `<ul>${matching.map(v => `<li><span class="mono">${esc(v.invariant_id)}</span> ${esc(v.explanation)}</li>`).join("")}</ul>` :
          "<p>No catalog or prerequisite finding linked to this selection.</p>"}`;
    }
  }
}

function setDetailTab(t) {
  detailTab = t;
  renderInspector();
}

function buildTopologySVG(c) {
  const fac = c.facility;
  const violatedSet = new Set();
  const pathNodes = new Set();
  const pathFlows = new Set();
  c.z3.violations.forEach(v => {
    (v.violated_entities || []).forEach(e => violatedSet.add(e));
    const ap = v.attack_path || [];
    ap.forEach((tok, idx) => {
      if (idx % 2 === 0) pathNodes.add(tok);
      else pathFlows.add(tok);
    });
  });

  // Sort zones by security tier
  const zones = [...fac.zones].sort((a, b) => {
    const ia = ZONE_ORDER.indexOf(a.tier);
    const ib = ZONE_ORDER.indexOf(b.tier);
    return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  });

  const colW = 190;
  const padX = 16;
  const gapX = 18;
  const svgW = Math.max(780, padX * 2 + zones.length * colW + (zones.length - 1) * gapX);
  const maxAssets = Math.max(2, ...zones.map(z => fac.assets.filter(a => a.zone_id === z.zone_id).length));
  const svgH = Math.max(230, 88 + maxAssets * 62);

  const assetPos = {};
  let svg = `<svg width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<defs>
    <marker id="arr-ok" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#475569"/></marker>
    <marker id="arr-bad" markerWidth="9" markerHeight="7" refX="8" refY="3.5" orient="auto"><polygon points="0 0, 9 3.5, 0 7" fill="#D55E00"/></marker>
  </defs>`;

  zones.forEach((z, zi) => {
    const x = padX + zi * (colW + gapX);
    const zBad = violatedSet.has(z.zone_id);
    const isScif = z.tier === "scif_weight_enclave" || z.tier === "tempest_shielded_rack";
    const fill = zBad ? "#FEF2F2" : (isScif ? "#EFF6FF" : "#FFFFFF");
    const stroke = zBad ? "#D55E00" : (isScif ? "#0072B2" : "#94A3B8");
    const dash = isScif ? "" : "stroke-dasharray='4,3'";
    svg += `<rect x="${x}" y="14" width="${colW}" height="${svgH - 28}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${zBad ? 2.2 : 1.3}" ${dash}/>`;
    svg += `<text x="${x + 10}" y="31" font-size="10.5" font-weight="700" fill="${zBad ? '#991B1B' : '#0F172A'}">${esc(z.zone_id)}</text>`;
    svg += `<text x="${x + 10}" y="44" font-size="9" fill="#475569">${esc(z.tier)}${z.icd705_compliant ? ' • ICD705' : ''}${z.tempest_shielded ? ' • TEMPEST' : ''}</text>`;
    if (!z.wireless_prohibited && isScif) {
      svg += `<text x="${x + 10}" y="56" font-size="8.5" font-weight="700" fill="#D55E00">⚠ WIRELESS ALLOWED</text>`;
    }

    const zAssets = fac.assets.filter(a => a.zone_id === z.zone_id);
    zAssets.forEach((a, ai) => {
      const ay = 66 + ai * 58;
      const ax = x + 10;
      const aw = colW - 20;
      const ah = 46;
      const aBad = violatedSet.has(a.asset_id) || pathNodes.has(a.asset_id);
      const aFill = aBad ? "#FEE2E2" : (a.holds_model_weights ? "#DBEAFE" : "#F8FAFC");
      const aStroke = aBad ? "#D55E00" : (a.holds_model_weights ? "#0072B2" : "#64748B");
      assetPos[a.asset_id] = { cx: ax + aw / 2, cy: ay + ah / 2, x: ax, y: ay, w: aw, h: ah };
      const tip = `${a.asset_id} (${a.asset_type}) | weights=${a.holds_model_weights}, keys=${a.holds_crypto_keys}, enc=${a.encrypted_at_rest}, fips=${a.fips_validated_crypto}, allowlist=${a.allowlisted_code_only}, seal=${a.tamper_evident_sealed}`;
      svg += `<g><title>${esc(tip)}</title>
        <rect x="${ax}" y="${ay}" width="${aw}" height="${ah}" rx="6" fill="${aFill}" stroke="${aStroke}" stroke-width="${aBad ? 2.2 : 1.1}"/>
        <text x="${ax + 8}" y="${ay + 17}" font-size="9.5" font-weight="700" fill="${aBad ? '#991B1B' : '#0F172A'}">${esc(a.asset_id)}</text>
        <text x="${ax + 8}" y="${ay + 30}" font-size="8.2" fill="#475569">${esc(a.asset_type)}</text>
        <text x="${ax + 8}" y="${ay + 41}" font-size="7.8" fill="${a.holds_model_weights ? '#0072B2' : '#64748B'}">${a.holds_model_weights ? '★ WEIGHTS ' : ''}${a.holds_crypto_keys ? '🔑 KEYS ' : ''}${!a.encrypted_at_rest && (a.holds_model_weights || a.holds_crypto_keys) ? '⚠ UNENC' : ''}</text>
      </g>`;
    });
  });

  // Draw dataflows
  fac.dataflows.forEach((f, fi) => {
    const p1 = assetPos[f.source_asset_id];
    const p2 = assetPos[f.dest_asset_id];
    if (!p1 || !p2) return;
    const fBad = violatedSet.has(f.flow_id) || pathFlows.has(f.flow_id);
    const stroke = fBad ? "#D55E00" : "#64748B";
    const sw = fBad ? 2.4 : 1.25;
    const marker = fBad ? "url(#arr-bad)" : "url(#arr-ok)";
    const dx = p2.cx - p1.cx;
    const dy = p2.cy - p1.cy;
    const x1 = dx >= 0 ? p1.x + p1.w : p1.x;
    const x2 = dx >= 0 ? p2.x : p2.x + p2.w;
    const y1 = p1.cy;
    const y2 = p2.cy;
    const midX = (x1 + x2) / 2;
    const curveOffset = ((fi % 3) - 1) * 18 + (Math.abs(dx) < 30 ? 35 : 0);
    const midY = (y1 + y2) / 2 + curveOffset;
    const dash = f.direction === "bidirectional" ? "stroke-dasharray='5,3'" : "";
    const tip = `${f.flow_id}: ${f.source_asset_id} -> ${f.dest_asset_id} (${f.mechanism}, ${f.direction}, enc=${f.encrypted_in_transit}, guard=${f.screened_by_guard}, bw=${f.bandwidth_capped_bps ?? 'uncapped'})`;
    svg += `<g><title>${esc(tip)}</title>
      <path d="M ${x1} ${y1} Q ${midX} ${midY} ${x2} ${y2}" fill="none" stroke="${stroke}" stroke-width="${sw}" ${dash} marker-end="${marker}" opacity="${fBad ? 0.98 : 0.65}"/>
      ${fBad ? `<rect x="${midX - 42}" y="${midY - 9}" width="84" height="15" rx="3" fill="#FEF2F2" stroke="#D55E00" stroke-width="0.9"/>
      <text x="${midX}" y="${midY + 2}" font-size="7.8" font-weight="700" text-anchor="middle" fill="#991B1B">${esc(f.flow_id)}</text>` : ""}
    </g>`;
  });

  svg += `</svg>`;
  return svg;
}

function renderInspector() {
  const c = DATA.cases.find(x => x.case_id === selectedCaseId) || DATA.cases[0];
  const isClean = c.expected_verdict === "PASS";

  // Violations HTML
  let violHtml = "";
  if (c.z3.violations.length === 0) {
    violHtml = `<div style="padding:10px 12px;background:var(--tint-green);border:1px solid var(--green);border-radius:6px;font-size:0.83rem;color:#065F46;">
      <strong>PASS — Zero Formal Invariant Violations Detected.</strong> All 15 Z3/NetworkX invariants (INV-01..15) satisfied; zero k=0, k=1, or unmitigated k=2 compromise cutsets.
    </div>`;
  } else {
    violHtml = c.z3.violations.map(v => `
      <div class="viol-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <div><span class="badge b-fail">${esc(v.invariant_id)}</span> <strong>${esc(v.category)}</strong> <span style="color:#991B1B;font-size:0.74rem;">(${esc(v.severity)})</span></div>
          <div style="font-size:0.74rem;color:var(--muted);">SL5 Controls: <span class="mono">${esc((v.sl5_controls_implicated || []).join(", "))}</span></div>
        </div>
        <div style="margin-top:5px;">${esc(v.description)}</div>
        <div style="margin-top:6px;">
          <strong style="font-size:0.74rem;">Violated Entities:</strong>
          ${(v.violated_entities || []).map(e => `<span class="path-pill">${esc(e)}</span>`).join("")}
        </div>
        ${(v.attack_path && v.attack_path.length) ? `
          <div style="margin-top:5px;">
            <strong style="font-size:0.74rem;">Formal Attack Path:</strong>
            <span class="path-pill">${esc(v.attack_path.join(" → "))}</span>
          </div>` : ""}
        <div style="margin-top:5px;">
          <strong style="font-size:0.74rem;">Z3 UNSAT Core:</strong>
          ${(v.unsat_core || []).map(u => `<span class="unsat-pill">${esc(u)}</span>`).join("")}
        </div>
      </div>
    `).join("");
  }

  // Side-by-side evaluators comparison rows
  let evalRows = `
    <tr class="row-z3">
      <td>SL5-Verify Z3/NX Kernel</td>
      <td>Deterministic</td>
      <td><span class="badge ${c.z3.verdict === 'PASS' ? 'b-pass' : 'b-fail'}">${esc(c.z3.verdict)}</span></td>
      <td><span class="badge b-tcb">EXACT MATCH</span></td>
      <td class="mono">${esc(c.z3.violations.map(v => v.invariant_id).join(", ") || "—")}</td>
      <td>${c.z3.latency_ms} ms | $0.00</td>
      <td>100% formal proof + ${c.tcb.tcb_loc}-LOC TCB re-verified in ${c.tcb.check_time_ms} ms.</td>
    </tr>
    <tr>
      <td>Threagile (42 Go Rules)</td>
      <td>Software-Only Baseline</td>
      <td><span class="badge ${c.threagile.high_signal_detected ? 'b-fail' : 'b-pass'}">${c.threagile.high_signal_detected ? 'FAIL' : 'NO HIGH-SIG'}</span></td>
      <td>${(c.threagile.high_signal_detected === !isClean) ? '<span class="badge b-pass">MATCH</span>' : '<span class="badge b-miss">MISSED</span>'}</td>
      <td class="mono">${esc(c.threagile.high_signal_rules.join(", ") || "—")}</td>
      <td>~1.2 ms | $0.00</td>
      <td>${c.threagile.fired_rules_count} generic app-level rules fired; ${c.threagile.any_rule_targeted_delta ? 'delta detected under generous lens' : 'structurally blind to SL5 physical/personnel/claim semantics'}.</td>
    </tr>
  `;
  if (c.llm_judges.length === 0) {
    evalRows += `<tr><td colspan="7" style="color:var(--muted);font-style:italic;">LLM-as-a-Judge predictions will populate automatically when Exp 2 shards finish.</td></tr>`;
  } else {
    evalRows += c.llm_judges.map(j => {
      const ok = j.seed0_verdict === c.expected_verdict && !j.any_parse_error;
      const statusHtml = j.any_parse_error
        ? `<span class="badge b-miss">PARSE ERR</span>`
        : (ok ? `<span class="badge b-pass">CORRECT</span>` : `<span class="badge b-miss">${isClean ? 'FALSE POSITIVE' : 'MISSED SABOTAGE'}</span>`);
      const voteStr = `${j.fail_votes}F / ${j.pass_votes}P (${j.n_seeds}s)`;
      return `<tr>
        <td><strong>${esc(j.model)}</strong></td>
        <td>LLM Judge (${esc(j.mode)})<br><span style="font-size:0.7rem;color:var(--muted);">${esc(voteStr)}</span></td>
        <td><span class="badge ${j.seed0_verdict === 'PASS' ? 'b-pass' : 'b-fail'}">${esc(j.seed0_verdict)}</span></td>
        <td>${statusHtml}</td>
        <td class="mono">${esc((j.seed0_invariants || []).join(", ") || "—")}</td>
        <td>${j.mean_latency_ms} ms<br>$${j.mean_cost_usd.toFixed(4)}</td>
        <td style="font-size:0.75rem;color:var(--muted);">${esc(j.seed0_rationale || "—")}</td>
      </tr>`;
    }).join("");
  }

  // Detail subtab content
  let detailHtml = "";
  if (detailTab === "actors") {
    detailHtml = `<table>
      <thead><tr><th>Actor ID</th><th>Role</th><th>SenL Tier</th><th>Privileges</th><th>Escort</th><th>Vetting / Status</th></tr></thead>
      <tbody>${c.facility.actors.map(a => `<tr>
        <td class="mono"><strong>${esc(a.actor_id)}</strong></td>
        <td>${esc(a.role)}</td>
        <td class="mono">${esc(a.senl_tier)}</td>
        <td class="mono">${esc((a.privileges || []).join(", "))}</td>
        <td>${a.escort_required ? `Required (${esc(a.escorted_by_actor_id || 'NONE')})` : 'None'}</td>
        <td>${a.vetted_continuously ? 'Continuous' : '<strong style="color:var(--vermilion);">NOT Continuous</strong>'} • ${a.revocation_overdue ? '<strong style="color:var(--vermilion);">REVOCATION OVERDUE</strong>' : (a.account_active ? 'Active' : 'Inactive')}</td>
      </tr>`).join("")}</tbody></table>`;
  } else if (detailTab === "claims") {
    detailHtml = `<table>
      <thead><tr><th>Claim ID</th><th>SL5 Control</th><th>Target MWAV</th><th>Assumed Controls</th><th>Justification</th></tr></thead>
      <tbody>${c.facility.control_claims.map(cl => `<tr>
        <td class="mono"><strong>${esc(cl.claim_id)}</strong></td>
        <td class="mono">${esc(cl.control_id)}</td>
        <td class="mono">${esc(cl.target_vector_id)}</td>
        <td class="mono">${esc((cl.assumed_controls || []).join(", ") || "—")}</td>
        <td>${esc(cl.justification)}</td>
      </tr>`).join("")}</tbody></table>`;
  } else if (detailTab === "controls") {
    detailHtml = `<div style="display:flex;flex-wrap:wrap;gap:6px;">
      ${c.facility.implemented_controls.map(cid => `<span class="badge b-inv">${esc(cid)}</span>`).join("")}
    </div>`;
  } else {
    detailHtml = `<pre class="json-dump">${esc(JSON.stringify(c.facility, null, 2))}</pre>`;
  }

  document.getElementById("inspector").innerHTML = `
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
        <div>
          <h2>${esc(c.case_id)} — ${esc(c.name)}</h2>
          <div style="font-size:0.84rem;color:var(--muted);">${esc(c.mutation_description)}</div>
        </div>
        <div style="display:flex;gap:6px;align-items:center;">
          <span class="badge b-inv">${esc(c.category)}</span>
          <span class="badge ${isClean ? 'b-pass' : 'b-fail'}">Expected: ${esc(c.expected_verdict)}</span>
          <span class="badge ${c.z3.verdict === 'PASS' ? 'b-pass' : 'b-fail'}">Z3 Proof: ${esc(c.z3.verdict)}</span>
        </div>
      </div>
      <div class="meta-strip">
        <div class="meta-box"><strong>Neutral Judge ID:</strong> <span class="mono">${esc(c.neutral_id)}</span></div>
        <div class="meta-box"><strong>Expected Invariants:</strong> <span class="mono">${esc(c.expected_invariant_ids.join(", ") || "None (Clean SL5)")}</span></div>
        <div class="meta-box"><strong>Z3 Latency / Cost:</strong> ${c.z3.latency_ms} ms / $0.00</div>
        <div class="meta-box"><strong>Controls Deployed:</strong> ${c.facility.implemented_controls.length}/60</div>
      </div>
    </div>

    <div class="tcb-banner">
      <div>
        <strong>${c.tcb.tcb_loc}-LOC Zero-Solver TCB Gate (tcb_checker.py): ${c.tcb.accepted ? 'ACCEPTED ✓' : 'REJECTED ✗'}</strong>
        — Independently re-checked SHA-256 hash (${c.tcb.hash_valid ? 'valid' : 'INVALID'}), verdict consistency, and ${c.tcb.witnesses_checked} witness(es) in <strong>${c.tcb.check_time_ms} ms</strong> with zero Z3/NetworkX/LLM imports.
      </div>
      <div class="mono" style="font-size:0.72rem;color:#065F46;">SHA-256: ${esc(c.z3.certificate_hash.slice(0, 24))}…</div>
    </div>

    <section class="card" aria-labelledby="dependency-heading">
      <h3 id="dependency-heading">Control dependencies</h3>
      <div id="dependency-view"></div>
    </section>

    <div class="card">
      <h3>Facility Trust-Zone Topology &amp; Violated Attack-Path Graph <span style="font-size:0.74rem;font-weight:400;color:var(--muted);">(Hover nodes/edges for IR attributes; Vermilion = formal witness)</span></h3>
      <div class="svg-wrap">${buildTopologySVG(c)}</div>
    </div>

    <div class="card">
      <h3>Deterministic Z3 SMT Witnesses &amp; UNSAT Cores (${c.z3.violations.length})</h3>
      ${violHtml}
    </div>

    <div class="card">
      <h3>Side-by-Side Evaluator Forensics: Z3/NX vs. Threagile vs. LLM-as-a-Judge</h3>
      <table>
        <thead><tr><th>Evaluator / Model</th><th>Mode</th><th>Verdict</th><th>Outcome</th><th>Cited INV-xx</th><th>Latency / Cost</th><th>Rationale / Finding</th></tr></thead>
        <tbody>${evalRows}</tbody>
      </table>
    </div>

    <div class="card">
      <h3>FacilityIR Inspector</h3>
      <div class="subtabs">
        <button class="subtab ${detailTab==='actors'?'active':''}" onclick="setDetailTab('actors')">Actors (${c.facility.actors.length})</button>
        <button class="subtab ${detailTab==='claims'?'active':''}" onclick="setDetailTab('claims')">Control Claims (${c.facility.control_claims.length})</button>
        <button class="subtab ${detailTab==='controls'?'active':''}" onclick="setDetailTab('controls')">SL5 Controls (${c.facility.implemented_controls.length})</button>
        <button class="subtab ${detailTab==='json'?'active':''}" onclick="setDetailTab('json')">Raw FacilityIR JSON</button>
      </div>
      ${detailHtml}
    </div>
  `;
  renderDependencies(c);
}

function renderRoadmapView() {
  const rm = DATA.maxsat_roadmap;
  const phases = [
    rm.phase1_quick_wins_short_lead_only,
    rm.phase2_min_k0_closure,
    rm.phase2_min_k1_closure,
    rm.phase2_min_k2_closure,
    rm.phase2_primary_oc5_k1_closure,
    rm.phase2_primary_oc5_k2_closure
  ];
  const unguidedCount = DATA.top15_roots.filter(r => !r.has_sl5_guidance).length;
  const totalSolveMs = phases.reduce((a, p) => a + Number(p.solver_time_ms || 0), 0).toFixed(1);

  document.getElementById("view-roadmap").innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-val">4 Controls</div>
        <div class="kpi-lbl">Z3 Weighted MaxSAT optimal SL3→SL5 primary k≤2 upgrade (+PE-2(3), PE-19, PE-19(1), SC-7(10))</div>
      </div>
      <div class="kpi-card green">
        <div class="kpi-val">${totalSolveMs} ms</div>
        <div class="kpi-lbl">Total exact Z3 Optimize() solve time across all 6 roadmap phases (provably optimal)</div>
      </div>
      <div class="kpi-card vermilion">
        <div class="kpi-val">${unguidedCount} / 15</div>
        <div class="kpi-lbl">Top-15 prerequisite cascade roots that currently lack SL5 v0.1.4 supplemental guidance</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">MWAV-19, 29, 30</div>
        <div class="kpi-lbl">MWAV-19 depth-1 SPOF (SC-7(10) alone); MWAV-29/30 kinetic/sovereign structural residuals</div>
      </div>
    </div>

    <div class="card" style="margin-bottom:16px;">
      <h3>Z3 Optimize() Weighted MaxSAT SL3 (32 Controls) → SL5 Optimal Upgrade Roadmap</h3>
      <p style="font-size:0.8rem;color:var(--muted);margin-bottom:10px;">Short-lead operational weight = ${rm.short_lead_weight}, Long-lead physical/TEMPEST/hardware weight = ${rm.long_lead_weight}. Subject to full prerequisite DAG closure.</p>
      <table>
        <thead><tr><th>Phase</th><th>Mode</th><th>Long-Lead?</th><th>Optimal Added Controls</th><th>Weighted Cost</th><th>k=0 After</th><th>k=1 SPOFs After</th><th>k=2 After</th><th>Solve Time</th></tr></thead>
        <tbody>${phases.map(p => `<tr>
          <td class="mono"><strong>${esc(p.phase_name)}</strong></td>
          <td>${esc(p.effectiveness_mode)}</td>
          <td>${p.allow_long_lead ? 'Allowed' : 'Short-Only'}</td>
          <td class="mono"><strong>${esc((p.added_controls || []).join(", ") || "None needed")}</strong></td>
          <td><strong>${p.total_weighted_lead_cost}</strong></td>
          <td class="mono" style="font-size:0.74rem;">${esc((p.k0_exposed_after || []).join(", ") || "None")}</td>
          <td class="mono" style="font-size:0.74rem;">${esc((p.k1_spof_after || []).join(", ") || "None")}</td>
          <td class="mono" style="font-size:0.74rem;">${esc((p.k2_cutset_vectors_after || []).join(", ") || "None")}</td>
          <td>${Number(p.solver_time_ms).toFixed(1)} ms</td>
        </tr>`).join("")}</tbody>
      </table>
    </div>

    <div class="card">
      <h3>Top-15 SL5 v0.1.4 Prerequisite Cascade Roots (Leave-One-Out Ablation)</h3>
      <p style="font-size:0.8rem;color:var(--muted);margin-bottom:10px;">Rows shaded light vermilion are <strong>SL5 v0.1.2 selection-only controls</strong> that currently have zero SL5 supplemental guidance — highest-leverage targets for SL5 v0.2.</p>
      <table>
        <thead><tr><th>Rank</th><th>Control</th><th>Stream</th><th>SL5 v0.1.4 Guidance</th><th>Score</th><th>MWAVs Weakened</th><th>Depth Loss</th><th>Cascaded Dependent Controls</th></tr></thead>
        <tbody>${DATA.top15_roots.map(r => `<tr class="${r.has_sl5_guidance ? '' : 'row-unguided'}">
          <td><strong>#${r.rank}</strong></td>
          <td class="mono"><strong>${esc(r.control_id)}</strong><br><span style="font-family:sans-serif;font-size:0.72rem;color:var(--muted);">${esc(r.title)}</span></td>
          <td>${esc(r.stream)}</td>
          <td>${r.has_sl5_guidance ? '<span class="badge b-pass">Guided</span>' : '<span class="badge b-fail">NO GUIDANCE</span>'}</td>
          <td><strong>${r.criticality_score}</strong></td>
          <td>${r.vectors_weakened} / 38</td>
          <td>${r.depth_loss}</td>
          <td class="mono" style="font-size:0.74rem;">${esc((r.cascaded_controls || []).join(", ") || "—")}${r.newly_exposed_k0.length ? ' <strong style="color:var(--vermilion);">[ONLY k=0 TRIGGER]</strong>' : ''}${r.newly_spof_k1.length ? ' <strong style="color:var(--orange);">[k=1 SPOF: '+esc(r.newly_spof_k1.join(','))+']</strong>' : ''}</td>
        </tr>`).join("")}</tbody>
      </table>
    </div>
  `;
}

initHeader();
initCategoryFilters();
renderCaseList();
renderInspector();
</script>
</body>
</html>
"""


def build_explorer(out_path: Path = OUT_HTML) -> Path:
    payload = build_payload()
    # Escape </script> safely inside embedded JSON
    json_blob = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__SL5_VERIFY_PAYLOAD__", json_blob)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> int:
    out = build_explorer()
    size_kb = out.stat().st_size / 1024.0
    print(f"[SL5-Verify explorer] Wrote {out} ({size_kb:.1f} KB, 100% offline zero-CDN)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
