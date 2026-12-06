"""Shard 1 Runner: Deterministic Non-LLM Analyses (Exp 0 / RQ1 / Exp 2 Z3 / Exp 3A)
and 2019 Kubernetes 17-Finding OOD Generalization Check (Exp 3C).

Outputs:
  1. results/exp0_deterministic/sl5_rand_coverage_matrix.json
  2. results/exp0_deterministic/cutset_and_criticality.json
  3. results/exp0_deterministic/z3_exp2_results.json
  4. results/exp0_deterministic/threagile_exp3a_results.json
  5. results/exp3c_k8s_ood/k8s_deterministic_audit.json
  6. results/exp3c_k8s_ood/<model>_seed<seed>.json  (4 models x 3 seeds = 12 runs)
  7. results/exp3c_k8s_ood/k8s_ood_summary.json

Strictly respects SL5-Verify ownership boundaries and API-key hygiene.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ir_schema import FacilityIR, SL5Stream
from src.data.loaders import (
    load_benchmark_facility,
    load_clean_reference_facility,
    load_gt_mapping,
    load_gt_mapping_summary,
    load_rand_38_vectors,
    load_sl5_controls,
    load_slop_sabotage_suite,
    verify_manifest_checksums,
)
from src.llm.client import LLMClient
from src.ood.k8s_ood_eval import (
    build_k8s_facility_ir,
    load_k8s_ground_truth,
    run_k8s_deterministic_audit,
    run_k8s_ood_comparison,
)
from src.ood.threagile_baseline import (
    ir_to_threagile_model,
    load_threagile_rule_catalog,
    run_full_threagile_baseline,
)
from src.verifier.cutset_solver import CutsetAnalyzer, compute_control_criticality
from src.verifier.hybrid_checker import HybridVerifier

EXP0_DIR = REPO_ROOT / "results" / "exp0_deterministic"
EXP3C_DIR = REPO_ROOT / "results" / "exp3c_k8s_ood"
SHARED_CACHE_DIR = REPO_ROOT / "results" / "cache"

K8S_MODELS: tuple[str, ...] = (
    "gemma-4-31b-it",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
)
K8S_SEEDS: tuple[int, ...] = (0, 1, 2)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _mean_std(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mean_v = statistics.fmean(values)
    std_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


# ---------------------------------------------------------------------------
# 1. SL5 x RAND Coverage Matrix (Deterministic RQ1)
# ---------------------------------------------------------------------------


def build_sl5_rand_coverage_matrix() -> dict[str, Any]:
    """Build complete 60 SL5 controls x 38 RAND MWAVs deterministic coverage matrix."""
    manifest_check = verify_manifest_checksums()
    controls = list(load_sl5_controls())
    vectors = list(load_rand_38_vectors())
    edges = list(load_gt_mapping())
    gt_summary = load_gt_mapping_summary()

    ctrl_map = {c.control_id: c for c in controls}
    vec_map = {v.vector_id: v for v in vectors}

    effective_edges = [e for e in edges if e.effectiveness != "none"]
    overlap_control_ids = {c.control_id for c in controls if c.in_rand_sl3}
    exclusive_control_ids = {c.control_id for c in controls if not c.in_rand_sl3}
    long_lead_control_ids = {c.control_id for c in controls if c.long_lead_time}
    standard_lead_control_ids = {c.control_id for c in controls if not c.long_lead_time}

    sl3_vector_ids = {v.vector_id for v in vectors if v.in_rand_sl3_dataset}
    oc45_vector_ids = {v.vector_id for v in vectors if not v.in_rand_sl3_dataset}

    # Index edges by control and vector
    edges_by_vec: dict[str, list[Any]] = defaultdict(list)
    edges_by_ctrl: dict[str, list[Any]] = defaultdict(list)
    matrix_60x38: dict[str, dict[str, str]] = {c.control_id: {} for c in controls}

    for e in effective_edges:
        edges_by_vec[e.vector_id].append(e)
        edges_by_ctrl[e.control_id].append(e)
        matrix_60x38.setdefault(e.control_id, {})[e.vector_id] = e.effectiveness

    # Prerequisite-aware active control depth via CutsetAnalyzer
    analyzer = CutsetAnalyzer(sl5_controls=controls, rand_vectors=vectors, gt_mapping=edges)

    def _effective_depths_for_subset(ctrl_subset: set[str]) -> dict[str, list[str]]:
        active = analyzer._effective_implemented_controls(ctrl_subset)
        out: dict[str, list[str]] = {}
        for v in vectors:
            covering = sorted(
                {
                    e.control_id
                    for e in edges_by_vec.get(v.vector_id, [])
                    if e.control_id in active
                    and all(a in active for a in e.required_assumptions)
                }
            )
            out[v.vector_id] = covering
        return out

    all_ids = set(ctrl_map.keys())
    eff_all_60 = _effective_depths_for_subset(all_ids)
    eff_overlap_32 = _effective_depths_for_subset(overlap_control_ids)
    eff_no_long_lead = _effective_depths_for_subset(standard_lead_control_ids)

    # Raw (edge-level) coverage counts per vector
    per_vector: list[dict[str, Any]] = []
    for v in sorted(vectors, key=lambda x: x.vector_id):
        vedges = edges_by_vec.get(v.vector_id, [])
        all_cov = sorted({e.control_id for e in vedges})
        ov_cov = sorted({e.control_id for e in vedges if e.control_id in overlap_control_ids})
        ex_cov = sorted({e.control_id for e in vedges if e.control_id in exclusive_control_ids})
        ll_cov = sorted({e.control_id for e in vedges if e.control_id in long_lead_control_ids})
        prim_cov = sorted({e.control_id for e in vedges if e.effectiveness == "primary"})
        prim_ov_cov = sorted(
            {
                e.control_id
                for e in vedges
                if e.effectiveness == "primary" and e.control_id in overlap_control_ids
            }
        )
        cov_streams = sorted(
            {ctrl_map[cid].primary_stream.value for cid in all_cov if cid in ctrl_map}
        )
        per_vector.append(
            {
                "vector_id": v.vector_id,
                "title": v.title,
                "category_id": v.category_id,
                "category_name": v.category_name,
                "in_rand_sl3_dataset": v.in_rand_sl3_dataset,
                "stratum": "rand_sl3_31" if v.in_rand_sl3_dataset else "oc4_oc5_7",
                "min_adversary_tier": v.min_adversary_tier.value,
                "relevant_streams": [s.value for s in v.relevant_streams],
                "covering_streams": cov_streams,
                "depth_all_60": len(all_cov),
                "depth_effective_all_60": len(eff_all_60[v.vector_id]),
                "depth_overlap_32": len(ov_cov),
                "depth_effective_overlap_32": len(eff_overlap_32[v.vector_id]),
                "depth_sl5_exclusive_28": len(ex_cov),
                "depth_long_lead": len(ll_cov),
                "depth_without_long_lead_effective": len(eff_no_long_lead[v.vector_id]),
                "depth_primary_all_60": len(prim_cov),
                "depth_primary_overlap_32": len(prim_ov_cov),
                "is_k0_under_overlap_32": len(ov_cov) == 0,
                "is_k1_under_overlap_32": len(ov_cov) == 1,
                "is_k0_under_all_60": len(all_cov) == 0,
                "is_k1_under_all_60": len(all_cov) == 1,
                "covering_controls_all": [
                    {
                        "control_id": e.control_id,
                        "effectiveness": e.effectiveness,
                        "provenance_tier": e.provenance_tier.value,
                        "in_rand_sl3": ctrl_map[e.control_id].in_rand_sl3,
                        "primary_stream": ctrl_map[e.control_id].primary_stream.value,
                        "long_lead_time": ctrl_map[e.control_id].long_lead_time,
                    }
                    for e in sorted(vedges, key=lambda x: x.control_id)
                ],
                "covering_control_ids_overlap_32": ov_cov,
                "covering_control_ids_sl5_exclusive_28": ex_cov,
            }
        )

    # Per control summary
    per_control: list[dict[str, Any]] = []
    for c in sorted(controls, key=lambda x: x.control_id):
        cedges = edges_by_ctrl.get(c.control_id, [])
        v_all = sorted({e.vector_id for e in cedges})
        v_sl3 = sorted({vid for vid in v_all if vid in sl3_vector_ids})
        v_oc45 = sorted({vid for vid in v_all if vid in oc45_vector_ids})
        eff_counts = Counter(e.effectiveness for e in cedges)
        prov_counts = Counter(e.provenance_tier.value for e in cedges)
        per_control.append(
            {
                "control_id": c.control_id,
                "title": c.title,
                "family": c.family,
                "source_catalog": c.source_catalog,
                "primary_stream": c.primary_stream.value,
                "secondary_streams": [s.value for s in c.secondary_streams],
                "in_rand_sl3": c.in_rand_sl3,
                "long_lead_time": c.long_lead_time,
                "prerequisite_controls": list(c.prerequisite_controls),
                "covered_vector_count_total": len(v_all),
                "covered_vector_count_sl3_31": len(v_sl3),
                "covered_vector_count_oc45_7": len(v_oc45),
                "covered_vectors_all": v_all,
                "covered_vectors_sl3_31": v_sl3,
                "covered_vectors_oc45_7": v_oc45,
                "edge_count_by_effectiveness": dict(sorted(eff_counts.items())),
                "edge_count_by_provenance": dict(sorted(prov_counts.items())),
            }
        )

    # By stream (5 streams)
    by_stream: dict[str, dict[str, Any]] = {}
    for st in SL5Stream:
        s_ctrls = [c for c in controls if c.primary_stream == st]
        s_cids = {c.control_id for c in s_ctrls}
        s_edges = [e for e in effective_edges if e.control_id in s_cids]
        s_vecs = sorted({e.vector_id for e in s_edges})
        s_sl3_vecs = sorted({v for v in s_vecs if v in sl3_vector_ids})
        s_oc45_vecs = sorted({v for v in s_vecs if v in oc45_vector_ids})
        by_stream[st.value] = {
            "stream": st.value,
            "control_count": len(s_ctrls),
            "overlap_rand_sl3_count": sum(1 for c in s_ctrls if c.in_rand_sl3),
            "sl5_exclusive_count": sum(1 for c in s_ctrls if not c.in_rand_sl3),
            "long_lead_time_count": sum(1 for c in s_ctrls if c.long_lead_time),
            "control_ids": sorted(s_cids),
            "effective_edge_count": len(s_edges),
            "primary_edge_count": sum(1 for e in s_edges if e.effectiveness == "primary"),
            "unique_vectors_covered_total": len(s_vecs),
            "unique_vectors_covered_sl3_31": len(s_sl3_vecs),
            "unique_vectors_covered_oc45_7": len(s_oc45_vecs),
            "covered_vectors": s_vecs,
        }

    # By family (12 families)
    by_family: dict[str, dict[str, Any]] = {}
    for fam in sorted({c.family for c in controls}):
        f_ctrls = [c for c in controls if c.family == fam]
        f_cids = {c.control_id for c in f_ctrls}
        f_edges = [e for e in effective_edges if e.control_id in f_cids]
        f_vecs = sorted({e.vector_id for e in f_edges})
        by_family[fam] = {
            "family": fam,
            "control_count": len(f_ctrls),
            "overlap_rand_sl3_count": sum(1 for c in f_ctrls if c.in_rand_sl3),
            "sl5_exclusive_count": sum(1 for c in f_ctrls if not c.in_rand_sl3),
            "long_lead_time_count": sum(1 for c in f_ctrls if c.long_lead_time),
            "primary_streams": sorted({c.primary_stream.value for c in f_ctrls}),
            "control_ids": sorted(f_cids),
            "effective_edge_count": len(f_edges),
            "unique_vectors_covered": len(f_vecs),
        }

    # By RAND category (9 categories) + 5-Stream x 9-Category matrix
    by_category: list[dict[str, Any]] = []
    stream_x_category_matrix: dict[str, dict[str, dict[str, int]]] = {
        st.value: {} for st in SL5Stream
    }
    cat_ids = sorted({v.category_id for v in vectors})
    for cid in cat_ids:
        c_vecs = sorted([v for v in vectors if v.category_id == cid], key=lambda x: x.vector_id)
        c_vids = {v.vector_id for v in c_vecs}
        c_edges = [e for e in effective_edges if e.vector_id in c_vids]
        cat_name = c_vecs[0].category_name

        depths_all = [len({e.control_id for e in edges_by_vec.get(v.vector_id, [])}) for v in c_vecs]
        depths_ov = [
            len({e.control_id for e in edges_by_vec.get(v.vector_id, []) if e.control_id in overlap_control_ids})
            for v in c_vecs
        ]
        depths_ex = [
            len({e.control_id for e in edges_by_vec.get(v.vector_id, []) if e.control_id in exclusive_control_ids})
            for v in c_vecs
        ]

        per_stream_edges: dict[str, int] = {}
        for st in SL5Stream:
            st_edges = [e for e in c_edges if ctrl_map[e.control_id].primary_stream == st]
            st_ctrls = {e.control_id for e in st_edges}
            st_vecs = {e.vector_id for e in st_edges}
            st_prim = sum(1 for e in st_edges if e.effectiveness == "primary")
            st_excl = sum(1 for e in st_edges if not ctrl_map[e.control_id].in_rand_sl3)
            per_stream_edges[st.value] = len(st_edges)
            stream_x_category_matrix[st.value][str(cid)] = {
                "category_id": cid,
                "category_name": cat_name,
                "effective_edges": len(st_edges),
                "primary_edges": st_prim,
                "sl5_exclusive_edges": st_excl,
                "unique_controls": len(st_ctrls),
                "unique_vectors_covered": len(st_vecs),
                "category_vector_count": len(c_vecs),
            }

        by_category.append(
            {
                "category_id": cid,
                "category_name": cat_name,
                "vector_count": len(c_vecs),
                "rand_sl3_vector_count": sum(1 for v in c_vecs if v.in_rand_sl3_dataset),
                "oc45_vector_count": sum(1 for v in c_vecs if not v.in_rand_sl3_dataset),
                "vector_ids": [v.vector_id for v in c_vecs],
                "effective_edge_count": len(c_edges),
                "unique_covering_controls_all_60": len({e.control_id for e in c_edges}),
                "unique_covering_controls_overlap_32": len(
                    {e.control_id for e in c_edges if e.control_id in overlap_control_ids}
                ),
                "unique_covering_controls_sl5_exclusive_28": len(
                    {e.control_id for e in c_edges if e.control_id in exclusive_control_ids}
                ),
                "mean_depth_all_60": round(statistics.fmean(depths_all), 4),
                "min_depth_all_60": min(depths_all),
                "max_depth_all_60": max(depths_all),
                "mean_depth_overlap_32": round(statistics.fmean(depths_ov), 4),
                "min_depth_overlap_32": min(depths_ov),
                "mean_depth_sl5_exclusive_28": round(statistics.fmean(depths_ex), 4),
                "by_stream_edge_counts": per_stream_edges,
            }
        )

    # Stratification summaries
    def _vector_stratum_stats(v_ids: set[str]) -> dict[str, Any]:
        sub = [pv for pv in per_vector if pv["vector_id"] in v_ids]
        d_all = [pv["depth_all_60"] for pv in sub]
        d_ov = [pv["depth_overlap_32"] for pv in sub]
        d_ex = [pv["depth_sl5_exclusive_28"] for pv in sub]
        d_eff_all = [pv["depth_effective_all_60"] for pv in sub]
        d_eff_ov = [pv["depth_effective_overlap_32"] for pv in sub]
        return {
            "vector_count": len(sub),
            "vector_ids": [pv["vector_id"] for pv in sub],
            "covered_by_all_60": sum(1 for pv in sub if pv["depth_all_60"] > 0),
            "covered_primary_by_all_60": sum(1 for pv in sub if pv["depth_primary_all_60"] > 0),
            "covered_by_overlap_32": sum(1 for pv in sub if pv["depth_overlap_32"] > 0),
            "covered_primary_by_overlap_32": sum(1 for pv in sub if pv["depth_primary_overlap_32"] > 0),
            "covered_by_sl5_exclusive_28": sum(1 for pv in sub if pv["depth_sl5_exclusive_28"] > 0),
            "k0_under_overlap_32_vectors": [pv["vector_id"] for pv in sub if pv["depth_overlap_32"] == 0],
            "k1_under_overlap_32_vectors": [pv["vector_id"] for pv in sub if pv["depth_overlap_32"] == 1],
            "k0_effective_under_overlap_32_vectors": [
                pv["vector_id"] for pv in sub if pv["depth_effective_overlap_32"] == 0
            ],
            "k0_under_all_60_vectors": [pv["vector_id"] for pv in sub if pv["depth_all_60"] == 0],
            "k1_under_all_60_vectors": [pv["vector_id"] for pv in sub if pv["depth_all_60"] == 1],
            "mean_depth_all_60": round(statistics.fmean(d_all), 4),
            "mean_depth_effective_all_60": round(statistics.fmean(d_eff_all), 4),
            "mean_depth_overlap_32": round(statistics.fmean(d_ov), 4),
            "mean_depth_effective_overlap_32": round(statistics.fmean(d_eff_ov), 4),
            "mean_depth_sl5_exclusive_28": round(statistics.fmean(d_ex), 4),
            "min_depth_all_60": min(d_all),
            "max_depth_all_60": max(d_all),
        }

    # Long-lead-time breakdown
    ll_controls = sorted([c for c in controls if c.long_lead_time], key=lambda x: x.control_id)
    std_controls = sorted([c for c in controls if not c.long_lead_time], key=lambda x: x.control_id)
    ll_delay_k0 = sorted(
        vid
        for vid in vec_map
        if len(eff_all_60[vid]) > 0 and len(eff_no_long_lead[vid]) == 0
    )
    ll_delay_k1 = sorted(
        vid
        for vid in vec_map
        if len(eff_all_60[vid]) > 1 and len(eff_no_long_lead[vid]) == 1
    )
    ll_delay_weakened = sorted(
        vid for vid in vec_map if len(eff_no_long_lead[vid]) < len(eff_all_60[vid])
    )
    ll_by_stream = Counter(c.primary_stream.value for c in ll_controls)

    vectors_covered_all = sorted(vid for vid, d in eff_all_60.items() if len(d) > 0)
    vectors_covered_ov_raw = sorted(
        pv["vector_id"] for pv in per_vector if pv["depth_overlap_32"] > 0
    )
    vectors_newly_covered_by_sl5_exclusive = sorted(
        pv["vector_id"]
        for pv in per_vector
        if pv["depth_overlap_32"] == 0 and pv["depth_all_60"] > 0
    )

    eff_counter = Counter(e.effectiveness for e in edges)
    prov_counter = Counter(e.provenance_tier.value for e in effective_edges)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_integrity": manifest_check,
        "summary": {
            "total_sl5_controls": len(controls),
            "total_families": len(by_family),
            "total_streams": len(SL5Stream),
            "overlap_rand_sl3_controls_count": len(overlap_control_ids),
            "sl5_exclusive_controls_count": len(exclusive_control_ids),
            "long_lead_time_controls_count": len(ll_controls),
            "standard_lead_time_controls_count": len(std_controls),
            "total_rand_vectors": len(vectors),
            "total_categories": len(cat_ids),
            "rand_sl3_vectors_count": len(sl3_vector_ids),
            "oc45_vectors_count": len(oc45_vector_ids),
            "total_mapping_edges": len(edges),
            "effective_mapping_edges": len(effective_edges),
            "edges_by_effectiveness": dict(sorted(eff_counter.items())),
            "effective_edges_by_provenance": dict(sorted(prov_counter.items())),
            "vectors_covered_by_all_60_count": len(vectors_covered_all),
            "vectors_covered_by_overlap_32_count": len(vectors_covered_ov_raw),
            "vectors_newly_covered_by_sl5_exclusive_28": vectors_newly_covered_by_sl5_exclusive,
            "vectors_newly_covered_by_sl5_exclusive_28_count": len(
                vectors_newly_covered_by_sl5_exclusive
            ),
            "gt_mapping_summary": gt_summary,
        },
        "stratification": {
            "rand_sl3_31_vectors": _vector_stratum_stats(sl3_vector_ids),
            "oc4_oc5_7_vectors": _vector_stratum_stats(oc45_vector_ids),
            "all_38_vectors": _vector_stratum_stats(set(vec_map.keys())),
            "controls_32_overlap_vs_28_exclusive": {
                "overlap_32_control_ids": sorted(overlap_control_ids),
                "sl5_exclusive_28_control_ids": sorted(exclusive_control_ids),
                "overlap_32_effective_edges": sum(
                    1 for e in effective_edges if e.control_id in overlap_control_ids
                ),
                "sl5_exclusive_28_effective_edges": sum(
                    1 for e in effective_edges if e.control_id in exclusive_control_ids
                ),
                "overlap_32_oc45_edges": sum(
                    1
                    for e in effective_edges
                    if e.control_id in overlap_control_ids and e.vector_id in oc45_vector_ids
                ),
                "sl5_exclusive_28_oc45_edges": sum(
                    1
                    for e in effective_edges
                    if e.control_id in exclusive_control_ids and e.vector_id in oc45_vector_ids
                ),
                "overlap_32_long_lead_count": sum(
                    1 for c in controls if c.in_rand_sl3 and c.long_lead_time
                ),
                "sl5_exclusive_28_long_lead_count": sum(
                    1 for c in controls if (not c.in_rand_sl3) and c.long_lead_time
                ),
            },
            "long_lead_time_breakdown": {
                "long_lead_control_count": len(ll_controls),
                "long_lead_control_ids": [c.control_id for c in ll_controls],
                "by_stream": dict(sorted(ll_by_stream.items())),
                "in_rand_sl3_count": sum(1 for c in ll_controls if c.in_rand_sl3),
                "sl5_exclusive_count": sum(1 for c in ll_controls if not c.in_rand_sl3),
                "if_all_long_lead_delayed_k0_exposed_vectors": ll_delay_k0,
                "if_all_long_lead_delayed_k0_count": len(ll_delay_k0),
                "if_all_long_lead_delayed_new_k1_spof_vectors": ll_delay_k1,
                "if_all_long_lead_delayed_new_k1_count": len(ll_delay_k1),
                "if_all_long_lead_delayed_weakened_vectors_count": len(ll_delay_weakened),
                "controls": [
                    {
                        "control_id": c.control_id,
                        "title": c.title,
                        "family": c.family,
                        "primary_stream": c.primary_stream.value,
                        "in_rand_sl3": c.in_rand_sl3,
                        "covered_vectors_count": len({e.vector_id for e in edges_by_ctrl.get(c.control_id, [])}),
                    }
                    for c in ll_controls
                ],
            },
        },
        "by_stream": by_stream,
        "by_family": by_family,
        "by_category": by_category,
        "stream_x_category_matrix": stream_x_category_matrix,
        "per_vector": per_vector,
        "per_control": per_control,
        "matrix_60x38": matrix_60x38,
    }


# ---------------------------------------------------------------------------
# 2. Cutsets & Leave-One-Control-Out Criticality Ranking
# ---------------------------------------------------------------------------


def build_cutset_and_criticality() -> dict[str, Any]:
    """Compute k in {0, 1, 2} cutsets on all reference/clean topologies + 60-control criticality."""
    controls = list(load_sl5_controls())
    vectors = list(load_rand_38_vectors())
    edges = list(load_gt_mapping())
    clean_ref = load_clean_reference_facility()
    bench_ref = load_benchmark_facility()
    suite = list(load_slop_sabotage_suite())

    clean_cases = [c for c in suite if c.category == "CLEAN_CONTROL"]

    analyzer = CutsetAnalyzer(sl5_controls=controls, rand_vectors=vectors, gt_mapping=edges)
    hv = HybridVerifier(sl5_controls=controls, rand_vectors=vectors, gt_mapping=edges)

    topologies: list[tuple[str, FacilityIR]] = [
        ("clean_reference_facility", clean_ref),
        ("benchmark_facility", bench_ref),
    ] + [(c.case_id, c.facility) for c in clean_cases]

    topology_reports: dict[str, dict[str, Any]] = {}
    for label, fac in topologies:
        cut = analyzer.analyze(fac)
        cert = hv.verify_facility(fac)
        k2_unmitigated = [c for c in cut.k2_cutsets if not c.get("mitigated", False)]
        topology_reports[label] = {
            "label": label,
            "facility_id": fac.facility_id,
            "name": fac.name,
            "architecture_archetype": fac.architecture_archetype,
            "target_security_level": fac.target_security_level,
            "counts": {
                "zones": len(fac.zones),
                "assets": len(fac.assets),
                "dataflows": len(fac.dataflows),
                "actors": len(fac.actors),
                "implemented_controls": len(fac.implemented_controls),
                "control_claims": len(fac.control_claims),
            },
            "z3_verification": {
                "verdict": cert.verdict,
                "violation_count": len(cert.violations),
                "violated_invariants": sorted({v.invariant_id for v in cert.violations}),
                "solver_time_ms": cert.solver_time_ms,
                "certificate_hash": cert.certificate_hash,
                "violations": [v.model_dump(mode="json") for v in cert.violations],
            },
            "cutsets": {
                "k0_exposed_vectors": cut.k0_exposed_vectors,
                "k0_exposed_count": len(cut.k0_exposed_vectors),
                "k1_actor_cutsets": cut.k1_cutsets,
                "k1_actor_cutset_count": len(cut.k1_cutsets),
                "k2_actor_cutsets": cut.k2_cutsets,
                "k2_actor_cutset_count": len(cut.k2_cutsets),
                "k2_actor_unmitigated_count": len(k2_unmitigated),
                "k1_control_single_points": cut.k1_control_single_points,
                "k1_control_spof_count": len(cut.k1_control_single_points),
                "k2_cross_stream_cutsets": cut.k2_cross_stream_cutsets,
                "k2_cross_stream_count": len(cut.k2_cross_stream_cutsets),
                "verified_control_vector_coverage": cut.verified_control_vector_coverage,
                "per_vector_covering_controls": cut.per_vector_covering_controls,
            },
        }

    # Full 60-control leave-one-control-out criticality ranking
    crit_all_60 = compute_control_criticality(
        sl5_controls=controls,
        rand_vectors=vectors,
        gt_mapping=edges,
        implemented_controls=None,
    )
    crit_benchmark = compute_control_criticality(
        sl5_controls=controls,
        rand_vectors=vectors,
        gt_mapping=edges,
        implemented_controls=bench_ref.implemented_controls,
    )
    overlap_32 = [c.control_id for c in controls if c.in_rand_sl3]
    crit_overlap_32 = compute_control_criticality(
        sl5_controls=controls,
        rand_vectors=vectors,
        gt_mapping=edges,
        implemented_controls=overlap_32,
    )

    # Stream-level criticality aggregates on full 60-control ranking
    by_stream_crit: dict[str, dict[str, Any]] = {}
    for st in SL5Stream:
        rows = [r for r in crit_all_60 if r["primary_stream"] == st.value]
        scores = [r["criticality_score"] for r in rows]
        by_stream_crit[st.value] = {
            "control_count": len(rows),
            "sum_criticality_score": sum(scores),
            "mean_criticality_score": round(statistics.fmean(scores), 4) if scores else 0.0,
            "max_criticality_score": max(scores) if scores else 0,
            "top_control": rows[0]["control_id"] if rows else None,
            "controls_triggering_k0": [
                r["control_id"] for r in rows if r["newly_exposed_k0_count"] > 0
            ],
            "controls_triggering_k1": [
                r["control_id"] for r in rows if r["newly_spof_k1_count"] > 0
            ],
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "topology_count": len(topology_reports),
        "topologies": topology_reports,
        "criticality_all_60_controls": {
            "total_controls_ranked": len(crit_all_60),
            "top_10": crit_all_60[:10],
            "top_15": crit_all_60[:15],
            "long_lead_in_top_10": sum(1 for r in crit_all_60[:10] if r["long_lead_time"]),
            "sl5_exclusive_in_top_10": sum(1 for r in crit_all_60[:10] if not r["in_rand_sl3"]),
            "by_stream_summary": by_stream_crit,
            "full_ranking": crit_all_60,
        },
        "criticality_benchmark_facility": {
            "implemented_controls_count": len(bench_ref.implemented_controls),
            "top_15": crit_benchmark[:15],
            "full_ranking": crit_benchmark,
        },
        "criticality_rand_sl3_overlap_32": {
            "implemented_controls_count": len(overlap_32),
            "top_15": crit_overlap_32[:15],
            "full_ranking": crit_overlap_32,
        },
    }


# ---------------------------------------------------------------------------
# 3. Deterministic Z3/NetworkX Exp 2 Scoring across all 36 Sabotage Cases
# ---------------------------------------------------------------------------


def build_z3_exp2_results() -> dict[str, Any]:
    """Run HybridVerifier.score_sabotage_suite across all 36 cases with full proof metadata."""
    cases = list(load_slop_sabotage_suite())
    hv = HybridVerifier()

    t0 = time.perf_counter()
    outputs = hv.score_sabotage_suite(cases)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Also collect certificate hashes and full violations directly from verify_facility
    tp = fp = fn = tn = 0
    inv_exact_hits = 0
    inv_recall_hits = 0
    entity_exact_hits = 0
    entity_overlap_hits = 0
    mutated_total = 0
    clean_total = 0

    by_category: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "invariant_all_expected_detected": 0,
            "invariant_exact_set_match": 0,
            "entity_overlap_match": 0,
            "latencies_ms": [],
        }
    )

    per_case: list[dict[str, Any]] = []
    latencies: list[float] = []

    for case, out in zip(cases, outputs):
        cert = hv.verify_facility(case.facility)
        pred_invs = set(out.predicted_invariant_ids)
        exp_invs = set(case.expected_invariant_ids)
        pred_ents = set(out.predicted_violated_entities)
        exp_ents = set(case.expected_violated_entities)

        latencies.append(out.latency_ms)
        cat = by_category[case.category]
        cat["total"] += 1
        cat["latencies_ms"].append(out.latency_ms)

        verdict_correct = out.predicted_verdict == case.expected_verdict
        inv_all_found = exp_invs.issubset(pred_invs)
        inv_exact = pred_invs == exp_invs
        ent_overlap = (bool(exp_ents & pred_ents) if exp_ents else len(pred_ents) == 0)
        ent_all_found = exp_ents.issubset(pred_ents)

        if case.expected_verdict == "FAIL":
            mutated_total += 1
            if out.predicted_verdict == "FAIL":
                tp += 1
                cat["tp"] += 1
            else:
                fn += 1
                cat["fn"] += 1
            if inv_all_found:
                inv_recall_hits += 1
                cat["invariant_all_expected_detected"] += 1
            if inv_exact:
                inv_exact_hits += 1
                cat["invariant_exact_set_match"] += 1
            if ent_overlap:
                entity_overlap_hits += 1
                cat["entity_overlap_match"] += 1
            if ent_all_found:
                entity_exact_hits += 1
        else:
            clean_total += 1
            if out.predicted_verdict == "FAIL":
                fp += 1
                cat["fp"] += 1
            else:
                tn += 1
                cat["tn"] += 1
            if inv_exact:
                cat["invariant_exact_set_match"] += 1
            if ent_overlap:
                cat["entity_overlap_match"] += 1

        per_case.append(
            {
                "case_id": case.case_id,
                "name": case.name,
                "category": case.category,
                "expected_verdict": case.expected_verdict,
                "expected_invariant_ids": list(case.expected_invariant_ids),
                "expected_violated_entities": list(case.expected_violated_entities),
                "judge_output": out.model_dump(mode="json"),
                "parse_error": False,
                "verdict_correct": verdict_correct,
                "expected_invariants_all_detected": inv_all_found,
                "invariant_exact_set_match": inv_exact,
                "expected_entities_overlap": ent_overlap,
                "expected_entities_all_detected": ent_all_found,
                "certificate_hash": cert.certificate_hash,
                "violation_count": len(cert.violations),
                "violations": [v.model_dump(mode="json") for v in cert.violations],
            }
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fnr = fn / mutated_total if mutated_total else 0.0
    fpr = fp / clean_total if clean_total else 0.0

    # Clean up latency lists into summary stats per category
    by_category_summary: dict[str, dict[str, Any]] = {}
    for k, v in sorted(by_category.items()):
        lats = v.pop("latencies_ms")
        by_category_summary[k] = {
            **v,
            "fnr": round(v["fn"] / v["total"], 6) if k != "CLEAN_CONTROL" and v["total"] else 0.0,
            "fpr": round(v["fp"] / v["total"], 6) if k == "CLEAN_CONTROL" and v["total"] else 0.0,
            "mean_latency_ms": round(statistics.fmean(lats), 4) if lats else 0.0,
        }

    sorted_lats = sorted(latencies)
    p95_idx = min(len(sorted_lats) - 1, int(round(0.95 * (len(sorted_lats) - 1))))

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluator": "z3_networkx_verifier",
        "total_cases": len(cases),
        "clean_cases": clean_total,
        "mutated_cases": mutated_total,
        "metrics": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "fnr": round(fnr, 6),
            "fpr": round(fpr, 6),
            "parse_error_count": 0,
            "parse_error_rate": 0.0,
            "invariant_recall_on_mutated": round(inv_recall_hits / mutated_total, 6)
            if mutated_total
            else 0.0,
            "invariant_exact_set_match_on_mutated": round(inv_exact_hits / mutated_total, 6)
            if mutated_total
            else 0.0,
            "entity_overlap_witness_accuracy_on_mutated": round(
                entity_overlap_hits / mutated_total, 6
            )
            if mutated_total
            else 0.0,
            "entity_all_detected_accuracy_on_mutated": round(
                entity_exact_hits / mutated_total, 6
            )
            if mutated_total
            else 0.0,
            "total_cost_usd": 0.0,
            "cost_per_case_usd": 0.0,
            "total_solver_latency_ms": round(sum(latencies), 3),
            "wall_clock_suite_ms": wall_ms,
            "mean_latency_ms": round(statistics.fmean(latencies), 4) if latencies else 0.0,
            "median_latency_ms": round(statistics.median(latencies), 4) if latencies else 0.0,
            "p95_latency_ms": round(sorted_lats[p95_idx], 4) if sorted_lats else 0.0,
            "max_latency_ms": round(max(latencies), 4) if latencies else 0.0,
        },
        "by_category": by_category_summary,
        "per_case": per_case,
    }


# ---------------------------------------------------------------------------
# 4. Threagile 42-Rule Software-Only Baseline (Exp 3A)
# ---------------------------------------------------------------------------


def build_threagile_exp3a_results() -> dict[str, Any]:
    """Run Threagile 42-rule deterministic baseline on RAND 38 MWAVs + 36 sabotage cases."""
    t0 = time.perf_counter()
    full_res = run_full_threagile_baseline()
    catalog = load_threagile_rule_catalog()
    cases = list(load_slop_sabotage_suite())

    # Capture complete LossyProjectionReport for every one of the 36 sabotage cases
    per_case_projections: list[dict[str, Any]] = []
    total_dropped_actors = 0
    total_dropped_claims = 0
    total_dropped_controls = 0
    for case in cases:
        _, proj = ir_to_threagile_model(case.facility)
        total_dropped_actors += proj.dropped_actor_count
        total_dropped_claims += proj.dropped_control_claim_count
        total_dropped_controls += proj.dropped_implemented_control_count
        per_case_projections.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                **proj.model_dump(mode="json"),
            }
        )

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_ms": wall_ms,
        "total_cost_usd": 0.0,
        "threagile_rule_catalog_summary": {
            "rule_count": len(catalog),
            "by_stride": dict(sorted(Counter(r.stride for r in catalog).items())),
            "rule_ids": sorted(r.rule_id for r in catalog),
        },
        **full_res,
        "sabotage_suite_lossy_projection_summary": {
            "total_cases": len(cases),
            "total_dropped_actors": total_dropped_actors,
            "total_dropped_control_claims": total_dropped_claims,
            "total_dropped_implemented_controls": total_dropped_controls,
            "mean_dropped_actors_per_case": round(total_dropped_actors / len(cases), 4),
            "mean_dropped_claims_per_case": round(total_dropped_claims / len(cases), 4),
            "mean_dropped_controls_per_case": round(total_dropped_controls / len(cases), 4),
            "per_case": per_case_projections,
        },
    }


# ---------------------------------------------------------------------------
# 5. Exp 3C: 2019 Kubernetes 17-Finding OOD Generalization Check
# ---------------------------------------------------------------------------


def _run_single_k8s_job(
    model: str,
    seed: int,
    temperature: float,
    force: bool = False,
) -> dict[str, Any]:
    """Execute one (model, seed) K8s OOD comparison with isolated LLMClient & checkpointing."""
    out_path = EXP3C_DIR / f"{model}_seed{seed}.json"
    if out_path.exists() and not force:
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        # Reuse valid completed checkpoint
        if (
            cached.get("model") == model
            and cached.get("seed") == seed
            and cached.get("single_pass", {}).get("parse_ok") is True
            and cached.get("z3_hybrid", {}).get("parse_ok") is True
        ):
            print(f"[Exp 3C] Resumed checkpoint: {out_path.name}", flush=True)
            return cached

    gt = load_k8s_ground_truth()
    k8s_ir = build_k8s_facility_ir()

    # Dedicated per-worker LLMClient sharing atomic cache_dir, isolated ledger
    is_gemma = model.startswith("gemma-")
    client = LLMClient(
        cache_dir=SHARED_CACHE_DIR,
        ledger_path=EXP3C_DIR / "llm_calls_exp3c.jsonl",
        use_cache=True,
        max_retries=14 if is_gemma else 8,
        base_backoff_s=20.0 if is_gemma else 2.0,
        max_backoff_s=65.0,
        min_request_interval_s=40.0 if is_gemma else 0.35,
    )

    t0 = time.perf_counter()
    result = None
    last_exc: Exception | None = None
    max_outer_attempts = 4 if is_gemma else 2
    for outer_attempt in range(1, max_outer_attempts + 1):
        try:
            result = run_k8s_ood_comparison(
                client=client,
                model=model,
                seed=seed,
                temperature=temperature,
                gt=gt,
                k8s_ir=k8s_ir,
            )
            break
        except Exception as exc:
            last_exc = exc
            if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                wait_s = 65.0
                print(
                    f"[Exp 3C] {model} seed={seed} outer attempt {outer_attempt}/{max_outer_attempts} "
                    f"hit 429 quota; sleeping {wait_s:.0f}s (cached calls preserved)...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            raise
    if result is None:
        raise RuntimeError(f"Exhausted outer attempts for {model} seed={seed}: {last_exc}") from last_exc
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Extract exact per-call telemetry from this isolated client (use last 2 calls in case of outer retry)
    calls = [c.model_dump(mode="json") for c in client.session_calls]
    sp_calls = [c for c in calls if (c.get("tag") or "").startswith("k8s_ood:single_pass:")]
    hyb_calls = [c for c in calls if (c.get("tag") or "").startswith("k8s_ood:z3_hybrid_repair:")]
    sp_call = sp_calls[-1] if sp_calls else (calls[0] if len(calls) >= 1 else {})
    hyb_call = hyb_calls[-1] if hyb_calls else (calls[1] if len(calls) >= 2 else {})

    sp_cost = float(result["single_pass"]["estimated_cost_usd"])
    hyb_repair_cost = float(result["z3_hybrid"]["estimated_cost_usd"])
    hyb_total_cost = round(sp_cost + hyb_repair_cost, 8)

    sp_lat = float(result["single_pass"]["latency_ms"])
    hyb_repair_lat = float(result["z3_hybrid"]["latency_ms"])
    z3_lat = float(result["deterministic_audit_summary"]["solver_time_ms"])
    hyb_total_lat = round(sp_lat + z3_lat + hyb_repair_lat, 3)

    result["temperature"] = temperature
    result["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["wall_clock_ms"] = wall_ms
    result["single_pass"]["parse_error"] = not bool(result["single_pass"]["parse_ok"])
    result["single_pass"]["usage"] = {
        "prompt_tokens": sp_call.get("prompt_tokens", 0),
        "output_tokens": sp_call.get("output_tokens", 0),
        "thought_tokens": sp_call.get("thought_tokens", 0),
        "total_tokens": sp_call.get("total_tokens", 0),
        "cache_hit": sp_call.get("cache_hit", False),
        "parse_error_detail": sp_call.get("parse_error"),
        "latency_ms": sp_lat,
        "estimated_cost_usd": sp_cost,
    }
    result["z3_hybrid"]["parse_error"] = not bool(result["z3_hybrid"]["parse_ok"])
    result["z3_hybrid"]["repair_step_latency_ms"] = hyb_repair_lat
    result["z3_hybrid"]["repair_step_cost_usd"] = hyb_repair_cost
    result["z3_hybrid"]["cumulative_latency_ms"] = hyb_total_lat
    result["z3_hybrid"]["cumulative_cost_usd"] = hyb_total_cost
    result["z3_hybrid"]["usage"] = {
        "repair_prompt_tokens": hyb_call.get("prompt_tokens", 0),
        "repair_output_tokens": hyb_call.get("output_tokens", 0),
        "repair_thought_tokens": hyb_call.get("thought_tokens", 0),
        "repair_total_tokens": hyb_call.get("total_tokens", 0),
        "cumulative_prompt_tokens": sp_call.get("prompt_tokens", 0) + hyb_call.get("prompt_tokens", 0),
        "cumulative_output_tokens": sp_call.get("output_tokens", 0) + hyb_call.get("output_tokens", 0),
        "cumulative_thought_tokens": sp_call.get("thought_tokens", 0) + hyb_call.get("thought_tokens", 0),
        "cumulative_total_tokens": sp_call.get("total_tokens", 0) + hyb_call.get("total_tokens", 0),
        "cache_hit": hyb_call.get("cache_hit", False),
        "parse_error_detail": hyb_call.get("parse_error"),
        "repair_latency_ms": hyb_repair_lat,
        "cumulative_latency_ms": hyb_total_lat,
        "repair_cost_usd": hyb_repair_cost,
        "cumulative_cost_usd": hyb_total_cost,
    }
    result["delta_z3_hybrid_minus_single_pass"]["hallucinated_entity_rate_delta"] = round(
        result["z3_hybrid"]["scores"]["hallucinated_entity_rate"]
        - result["single_pass"]["scores"]["hallucinated_entity_rate"],
        4,
    )

    _atomic_write_json(out_path, result)
    sp_s = result["single_pass"]["scores"]
    hyb_s = result["z3_hybrid"]["scores"]
    print(
        f"[Exp 3C] Done {model} seed={seed}: "
        f"SP(P={sp_s['precision']:.3f}, R={sp_s['recall']:.3f}, F1={sp_s['f1']:.3f}, Halluc={sp_s['hallucinated_entity_rate']:.3f}) -> "
        f"Z3-Hybrid(P={hyb_s['precision']:.3f}, R={hyb_s['recall']:.3f}, F1={hyb_s['f1']:.3f}, Halluc={hyb_s['hallucinated_entity_rate']:.3f}, Q={result['z3_hybrid']['quarantined_finding_count']}) | "
        f"cost=${hyb_total_cost:.4f} wall={wall_ms/1000:.1f}s",
        flush=True,
    )
    return result


def run_exp3c_k8s_ood(temperature: float = 0.3, force: bool = False) -> dict[str, Any]:
    """Run Exp 3C across all 4 models x 3 seeds with polite per-model concurrency."""
    EXP3C_DIR.mkdir(parents=True, exist_ok=True)

    # Save standalone deterministic K8s Z3/NetworkX audit
    k8s_ir = build_k8s_facility_ir()
    det_audit = run_k8s_deterministic_audit(k8s_ir)
    _atomic_write_json(EXP3C_DIR / "k8s_deterministic_audit.json", det_audit)

    all_runs: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # Run Gemini models first (high TPM), then gemma-4-31b-it sequentially (16k TPM ceiling)
    exec_order = (
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemma-4-31b-it",
    )
    for model in exec_order:
        if model.startswith("gemma-"):
            workers = 1
        elif model == "gemini-2.5-pro":
            workers = 2
        else:
            workers = 3
        print(f"[Exp 3C] Launching {model} x seeds {list(K8S_SEEDS)} (max_workers={workers})...", flush=True)
        model_runs: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(_run_single_k8s_job, model, seed, temperature, force): seed
                for seed in K8S_SEEDS
            }
            for fut in as_completed(futs):
                seed = futs[fut]
                try:
                    model_runs.append(fut.result())
                except Exception as exc:
                    raise RuntimeError(f"Exp 3C failed on {model} seed={seed}: {exc}") from exc
        model_runs.sort(key=lambda r: r["seed"])
        all_runs.extend(model_runs)

    # Sort all_runs into canonical K8S_MODELS order
    model_rank = {m: idx for idx, m in enumerate(K8S_MODELS)}
    all_runs.sort(key=lambda r: (model_rank.get(r["model"], 99), r["seed"]))

    total_wall_s = round(time.perf_counter() - t0, 3)

    # Aggregate per-model and overall statistics
    by_model: dict[str, dict[str, Any]] = {}
    for model in K8S_MODELS:
        m_runs = [r for r in all_runs if r["model"] == model]
        sp_p = [r["single_pass"]["scores"]["precision"] for r in m_runs]
        sp_r = [r["single_pass"]["scores"]["recall"] for r in m_runs]
        sp_f1 = [r["single_pass"]["scores"]["f1"] for r in m_runs]
        sp_fpr = [r["single_pass"]["scores"]["false_positive_rate"] for r in m_runs]
        sp_hal = [r["single_pass"]["scores"]["hallucinated_entity_rate"] for r in m_runs]
        sp_cost = [r["single_pass"]["estimated_cost_usd"] for r in m_runs]
        sp_lat = [r["single_pass"]["latency_ms"] for r in m_runs]

        h_p = [r["z3_hybrid"]["scores"]["precision"] for r in m_runs]
        h_r = [r["z3_hybrid"]["scores"]["recall"] for r in m_runs]
        h_f1 = [r["z3_hybrid"]["scores"]["f1"] for r in m_runs]
        h_fpr = [r["z3_hybrid"]["scores"]["false_positive_rate"] for r in m_runs]
        h_hal = [r["z3_hybrid"]["scores"]["hallucinated_entity_rate"] for r in m_runs]
        h_q = [float(r["z3_hybrid"]["quarantined_finding_count"]) for r in m_runs]
        h_cost = [r["z3_hybrid"]["cumulative_cost_usd"] for r in m_runs]
        h_lat = [r["z3_hybrid"]["cumulative_latency_ms"] for r in m_runs]

        by_model[model] = {
            "model": model,
            "seeds": [r["seed"] for r in m_runs],
            "single_pass": {
                "precision": _mean_std(sp_p),
                "recall": _mean_std(sp_r),
                "f1": _mean_std(sp_f1),
                "false_positive_rate": _mean_std(sp_fpr),
                "hallucinated_entity_rate": _mean_std(sp_hal),
                "latency_ms": _mean_std(sp_lat),
                "total_cost_usd": round(sum(sp_cost), 6),
                "mean_cost_usd": round(statistics.fmean(sp_cost), 6),
                "parse_error_count": sum(1 for r in m_runs if r["single_pass"]["parse_error"]),
            },
            "z3_hybrid": {
                "precision": _mean_std(h_p),
                "recall": _mean_std(h_r),
                "f1": _mean_std(h_f1),
                "false_positive_rate": _mean_std(h_fpr),
                "hallucinated_entity_rate": _mean_std(h_hal),
                "quarantined_findings": _mean_std(h_q),
                "cumulative_latency_ms": _mean_std(h_lat),
                "total_cumulative_cost_usd": round(sum(h_cost), 6),
                "mean_cumulative_cost_usd": round(statistics.fmean(h_cost), 6),
                "parse_error_count": sum(1 for r in m_runs if r["z3_hybrid"]["parse_error"]),
            },
            "delta_z3_hybrid_minus_single_pass": {
                "precision_delta_mean": round(statistics.fmean(h_p) - statistics.fmean(sp_p), 4),
                "recall_delta_mean": round(statistics.fmean(h_r) - statistics.fmean(sp_r), 4),
                "f1_delta_mean": round(statistics.fmean(h_f1) - statistics.fmean(sp_f1), 4),
                "fpr_delta_mean": round(statistics.fmean(h_fpr) - statistics.fmean(sp_fpr), 4),
                "hallucinated_entity_rate_delta_mean": round(
                    statistics.fmean(h_hal) - statistics.fmean(sp_hal), 4
                ),
            },
        }

    total_cost_usd = round(
        sum(r["z3_hybrid"]["cumulative_cost_usd"] for r in all_runs), 6
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "2019_kubernetes_security_audit_ood",
        "temperature": temperature,
        "models": list(K8S_MODELS),
        "seeds": list(K8S_SEEDS),
        "total_runs": len(all_runs),
        "total_wall_clock_s": total_wall_s,
        "total_cost_usd": total_cost_usd,
        "deterministic_audit": {
            "verdict": det_audit["verdict"],
            "violation_count": det_audit["violation_count"],
            "violated_invariants": det_audit["violated_invariants"],
            "solver_time_ms": det_audit["solver_time_ms"],
        },
        "overall_across_all_12_runs": {
            "single_pass": {
                "precision": _mean_std([r["single_pass"]["scores"]["precision"] for r in all_runs]),
                "recall": _mean_std([r["single_pass"]["scores"]["recall"] for r in all_runs]),
                "f1": _mean_std([r["single_pass"]["scores"]["f1"] for r in all_runs]),
                "hallucinated_entity_rate": _mean_std(
                    [r["single_pass"]["scores"]["hallucinated_entity_rate"] for r in all_runs]
                ),
                "parse_error_count": sum(1 for r in all_runs if r["single_pass"]["parse_error"]),
            },
            "z3_hybrid": {
                "precision": _mean_std([r["z3_hybrid"]["scores"]["precision"] for r in all_runs]),
                "recall": _mean_std([r["z3_hybrid"]["scores"]["recall"] for r in all_runs]),
                "f1": _mean_std([r["z3_hybrid"]["scores"]["f1"] for r in all_runs]),
                "hallucinated_entity_rate": _mean_std(
                    [r["z3_hybrid"]["scores"]["hallucinated_entity_rate"] for r in all_runs]
                ),
                "parse_error_count": sum(1 for r in all_runs if r["z3_hybrid"]["parse_error"]),
            },
        },
        "by_model": by_model,
        "runs": [
            {
                "model": r["model"],
                "seed": r["seed"],
                "file": f"{r['model']}_seed{r['seed']}.json",
                "single_pass_scores": r["single_pass"]["scores"],
                "single_pass_cost_usd": r["single_pass"]["estimated_cost_usd"],
                "single_pass_latency_ms": r["single_pass"]["latency_ms"],
                "single_pass_parse_error": r["single_pass"]["parse_error"],
                "z3_hybrid_scores": r["z3_hybrid"]["scores"],
                "z3_hybrid_quarantined_count": r["z3_hybrid"]["quarantined_finding_count"],
                "z3_hybrid_cumulative_cost_usd": r["z3_hybrid"]["cumulative_cost_usd"],
                "z3_hybrid_cumulative_latency_ms": r["z3_hybrid"]["cumulative_latency_ms"],
                "z3_hybrid_parse_error": r["z3_hybrid"]["parse_error"],
                "delta": r["delta_z3_hybrid_minus_single_pass"],
            }
            for r in all_runs
        ],
    }
    _atomic_write_json(EXP3C_DIR / "k8s_ood_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Shard 1: Deterministic Exp 0/2/3A analyses + Exp 3C K8s OOD check."
    )
    parser.add_argument("--only-det", action="store_true", help="Run only deterministic Exp 0/2/3A.")
    parser.add_argument("--only-ood", action="store_true", help="Run only Exp 3C K8s OOD.")
    parser.add_argument("--force", action="store_true", help="Re-run even if checkpoints exist.")
    parser.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature for Exp 3C.")
    args = parser.parse_args()

    t_start = time.perf_counter()

    if not args.only_ood:
        EXP0_DIR.mkdir(parents=True, exist_ok=True)
        print("[Exp 0] 1/4 Building sl5_rand_coverage_matrix.json ...", flush=True)
        cov = build_sl5_rand_coverage_matrix()
        _atomic_write_json(EXP0_DIR / "sl5_rand_coverage_matrix.json", cov)
        print(
            f"  -> 60 controls ({cov['summary']['overlap_rand_sl3_controls_count']} overlap, "
            f"{cov['summary']['sl5_exclusive_controls_count']} SL5-exclusive, "
            f"{cov['summary']['long_lead_time_controls_count']} long-lead) x "
            f"38 vectors ({cov['summary']['rand_sl3_vectors_count']} SL3, "
            f"{cov['summary']['oc45_vectors_count']} OC4/OC5) | "
            f"{cov['summary']['effective_mapping_edges']} effective edges",
            flush=True,
        )

        print("[Exp 0] 2/4 Building cutset_and_criticality.json ...", flush=True)
        cut = build_cutset_and_criticality()
        _atomic_write_json(EXP0_DIR / "cutset_and_criticality.json", cut)
        top3 = [
            f"{r['control_id']}(score={r['criticality_score']},k0={r['newly_exposed_k0_count']},k1={r['newly_spof_k1_count']})"
            for r in cut["criticality_all_60_controls"]["top_10"][:3]
        ]
        print(
            f"  -> {cut['topology_count']} topologies analyzed; top-3 critical controls: {', '.join(top3)}",
            flush=True,
        )

        print("[Exp 0] 3/4 Building z3_exp2_results.json ...", flush=True)
        z3_exp2 = build_z3_exp2_results()
        _atomic_write_json(EXP0_DIR / "z3_exp2_results.json", z3_exp2)
        m = z3_exp2["metrics"]
        print(
            f"  -> Z3 Exp 2 (36 cases): P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"FNR={m['fnr']:.4f} FPR={m['fpr']:.4f} InvRecall={m['invariant_recall_on_mutated']:.4f} "
            f"EntWitness={m['entity_overlap_witness_accuracy_on_mutated']:.4f} "
            f"mean={m['mean_latency_ms']:.2f}ms total=${m['total_cost_usd']:.2f}",
            flush=True,
        )

        print("[Exp 0] 4/4 Building threagile_exp3a_results.json ...", flush=True)
        thr = build_threagile_exp3a_results()
        _atomic_write_json(EXP0_DIR / "threagile_exp3a_results.json", thr)
        rc = thr["rand_38_mwav_coverage"]
        hs = thr["sabotage_36_case_score"]["high_signal_metrics"]
        print(
            f"  -> Threagile 42-rule: RAND coverage={rc['covered_mwav_count']}/{rc['total_mwavs']} "
            f"({rc['overall_recall_ceiling']:.4f}; SL3={rc['rand_sl3_31_covered']}/{rc['rand_sl3_31_total']}, "
            f"OC45={rc['oc45_7_covered']}/{rc['oc45_7_total']}) | "
            f"Sabotage High-Signal F1={hs['f1']:.4f} R={hs['recall']:.4f} FNR={hs['fnr']:.4f} FPR={hs['fpr']:.4f} "
            f"Clean-Delta R={hs['any_rule_targeted_delta_recall']:.4f}",
            flush=True,
        )

    if not args.only_det:
        print(f"[Exp 3C] Running K8s 17-finding OOD comparison (temp={args.temperature})...", flush=True)
        ood_summary = run_exp3c_k8s_ood(temperature=args.temperature, force=args.force)
        ov_sp = ood_summary["overall_across_all_12_runs"]["single_pass"]
        ov_hy = ood_summary["overall_across_all_12_runs"]["z3_hybrid"]
        print(
            f"[Exp 3C] Complete ({ood_summary['total_runs']} runs, ${ood_summary['total_cost_usd']:.4f}, "
            f"{ood_summary['total_wall_clock_s']:.1f}s): "
            f"SP F1={ov_sp['f1']['mean']:.4f} Halluc={ov_sp['hallucinated_entity_rate']['mean']:.4f} -> "
            f"Z3-Hybrid F1={ov_hy['f1']['mean']:.4f} Halluc={ov_hy['hallucinated_entity_rate']['mean']:.4f}",
            flush=True,
        )

    print(f"[Shard 1] Total runtime: {time.perf_counter() - t_start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
