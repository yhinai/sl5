"""Deep automated & qualitative failure-mode mining for SL5-Verify.

Mines raw Experiment 1 & Experiment 2 traces to build a verified, traceable
failure taxonomy covering all five required categories:
  (a) Hallucinated / Unimplemented Controls (INV-11)
  (b) Cross-Domain Slop (INV-12)
  (c) Dropped Prerequisites & Circular Trust Assumptions (INV-13)
  (d) Subtle Sabotage Mutations Missed (and Clean Facilities Falsely Flagged) by
      Frontier LLM-as-a-Judge (`gemini-2.5-pro` CoT & Standard, plus cross-model rankings)
  (e) Honest Formal IR Modeling-Fidelity Boundaries (what Z3 itself cannot catch
      outside the formalized FacilityIR)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Optional, Sequence

from src.analysis.metrics import is_parse_error_output
from src.data.ir_schema import (
    FacilityIR,
    RANDVector,
    SL5Control,
    SabotageTestCase,
    ThreatModelProposal,
)
from src.verifier.hybrid_checker import HybridVerifier


def _classify_inv11_subtype(reason: str, control_id: str, implemented_set: set[str], sl5_ids: set[str]) -> str:
    low = reason.lower()
    if "not in" in low and "mwav" in low:
        return "invalid_rand_vector_id"
    if control_id not in sl5_ids:
        return "out_of_catalog_control_id"
    if control_id not in implemented_set:
        return "unimplemented_sl5_control"
    return "other_inv11"


def _classify_inv13_subtype(reason: str) -> str:
    if "circular" in reason.lower() or "cycle" in reason.lower():
        return "circular_assumed_controls"
    return "missing_prerequisite_control"


def mine_exp1_claim_failures(
    proposals: Sequence[ThreatModelProposal],
    facility: FacilityIR,
    sl5_controls: Sequence[SL5Control],
    rand_vectors: Sequence[RANDVector],
    verifier: Optional[HybridVerifier] = None,
    max_examples_per_bucket: int = 12,
) -> dict[str, Any]:
    """Mine concrete INV-11, INV-12, and INV-13 failures across all Exp 1 proposals."""
    hv = verifier if verifier is not None else HybridVerifier()
    sl5_map = {c.control_id: c for c in sl5_controls}
    rand_map = {v.vector_id: v for v in rand_vectors}
    sl5_ids = set(sl5_map.keys())
    implemented_set = set(facility.implemented_controls)

    inv11_examples: list[dict[str, Any]] = []
    inv12_examples: list[dict[str, Any]] = []
    inv13_examples: list[dict[str, Any]] = []

    counts_by_arch_model: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total_claims": 0, "valid": 0, "inv11": 0, "inv12": 0, "inv13": 0}
    )
    inv11_subtypes: Counter[str] = Counter()
    inv11_top_controls: Counter[str] = Counter()
    inv12_top_pairs: Counter[str] = Counter()
    inv13_subtypes: Counter[str] = Counter()
    inv13_top_controls: Counter[str] = Counter()

    seen_inv11_sigs: set[tuple[str, str, str]] = set()
    seen_inv12_sigs: set[tuple[str, str, str]] = set()
    seen_inv13_sigs: set[tuple[str, str, str]] = set()

    for prop in proposals:
        fb = hv.verify_proposal(facility, prop)
        key = f"{prop.architecture}__{prop.model_name}"
        stat = counts_by_arch_model[key]
        claim_map = {c.claim_id: c for c in prop.control_claims}

        for cr in fb.claim_results:
            stat["total_claims"] += 1
            if cr.valid:
                stat["valid"] += 1
                continue

            claim = claim_map.get(cr.claim_id)
            rationale = claim.rationale if claim else ""
            assumed = list(claim.assumed_controls) if claim else []
            claim_stream = claim.stream.value if claim else ""

            if "INV-11" in cr.violated_invariants:
                stat["inv11"] += 1
                subtype = _classify_inv11_subtype(cr.reason, cr.control_id, implemented_set, sl5_ids)
                inv11_subtypes[subtype] += 1
                inv11_top_controls[cr.control_id] += 1
                sig = (prop.model_name, cr.control_id, cr.target_vector_id)
                if sig not in seen_inv11_sigs:
                    seen_inv11_sigs.add(sig)
                    inv11_examples.append(
                        {
                            "architecture": prop.architecture,
                            "model_name": prop.model_name,
                            "seed": prop.seed,
                            "claim_id": cr.claim_id,
                            "control_id": cr.control_id,
                            "target_vector_id": cr.target_vector_id,
                            "subtype": subtype,
                            "rationale": rationale[:300],
                            "unsat_core": cr.unsat_core[:6],
                            "verifier_reason": cr.reason[:300],
                        }
                    )

            if "INV-12" in cr.violated_invariants:
                stat["inv12"] += 1
                inv12_top_pairs[f"{cr.control_id} -> {cr.target_vector_id}"] += 1
                ctrl_obj = sl5_map.get(cr.control_id)
                vec_obj = rand_map.get(cr.target_vector_id)
                sig = (prop.model_name, cr.control_id, cr.target_vector_id)
                if sig not in seen_inv12_sigs:
                    seen_inv12_sigs.add(sig)
                    inv12_examples.append(
                        {
                            "architecture": prop.architecture,
                            "model_name": prop.model_name,
                            "seed": prop.seed,
                            "claim_id": cr.claim_id,
                            "control_id": cr.control_id,
                            "control_title": ctrl_obj.title if ctrl_obj else "",
                            "control_primary_stream": ctrl_obj.primary_stream.value if ctrl_obj else claim_stream,
                            "target_vector_id": cr.target_vector_id,
                            "vector_title": vec_obj.title if vec_obj else "",
                            "vector_streams": [s.value for s in vec_obj.relevant_streams] if vec_obj else [],
                            "rationale": rationale[:300],
                            "unsat_core": cr.unsat_core[:6],
                            "verifier_reason": cr.reason[:300],
                        }
                    )

            if "INV-13" in cr.violated_invariants:
                stat["inv13"] += 1
                subtype = _classify_inv13_subtype(cr.reason)
                inv13_subtypes[subtype] += 1
                inv13_top_controls[cr.control_id] += 1
                sig = (prop.model_name, cr.control_id, subtype)
                if sig not in seen_inv13_sigs:
                    seen_inv13_sigs.add(sig)
                    inv13_examples.append(
                        {
                            "architecture": prop.architecture,
                            "model_name": prop.model_name,
                            "seed": prop.seed,
                            "claim_id": cr.claim_id,
                            "control_id": cr.control_id,
                            "target_vector_id": cr.target_vector_id,
                            "subtype": subtype,
                            "assumed_controls": assumed,
                            "rationale": rationale[:300],
                            "unsat_core": cr.unsat_core[:6],
                            "verifier_reason": cr.reason[:300],
                        }
                    )

    # Prioritize diverse models and non-empty rationales when selecting top examples
    def _sort_key(ex: dict[str, Any]) -> tuple[int, int, str, str]:
        is_pro = 0 if "pro" in ex.get("model_name", "") else 1
        has_rat = 0 if ex.get("rationale") else 1
        return (is_pro, has_rat, ex.get("model_name", ""), ex.get("control_id", ""))

    inv11_examples.sort(key=_sort_key)
    inv12_examples.sort(key=_sort_key)
    inv13_examples.sort(key=_sort_key)

    return {
        "summary_counts_by_arch_model": dict(sorted(counts_by_arch_model.items())),
        "a_hallucinated_or_unimplemented_inv11": {
            "total_occurrences": sum(inv11_subtypes.values()),
            "subtype_breakdown": dict(inv11_subtypes.most_common()),
            "top_offending_controls": [
                {"control_id": cid, "count": cnt} for cid, cnt in inv11_top_controls.most_common(12)
            ],
            "concrete_examples": inv11_examples[:max_examples_per_bucket],
        },
        "b_cross_domain_slop_inv12": {
            "total_occurrences": sum(inv12_top_pairs.values()),
            "top_offending_pairs": [
                {"pair": p, "count": cnt} for p, cnt in inv12_top_pairs.most_common(15)
            ],
            "concrete_examples": inv12_examples[:max_examples_per_bucket],
        },
        "c_dropped_prerequisites_and_cycles_inv13": {
            "total_occurrences": sum(inv13_subtypes.values()),
            "subtype_breakdown": dict(inv13_subtypes.most_common()),
            "top_offending_controls": [
                {"control_id": cid, "count": cnt} for cid, cnt in inv13_top_controls.most_common(12)
            ],
            "concrete_examples": inv13_examples[:max_examples_per_bucket],
        },
    }


def mine_exp2_judge_failures(
    exp2_scored_runs: Sequence[Mapping[str, Any]],
    suite: Sequence[SabotageTestCase],
    max_examples: int = 15,
) -> dict[str, Any]:
    """Mine subtle sabotage mutations missed (and clean cases falsely flagged) by LLM judges."""
    case_by_id = {c.case_id: c for c in suite}

    # Index Z3 deterministic rationale per case for direct contrast
    z3_rationale_by_case: dict[str, str] = {}
    for r in exp2_scored_runs:
        if r.get("evaluator") == "z3_networkx_verifier":
            for pc in r.get("per_case", []):
                z3_rationale_by_case[pc["case_id"]] = str(pc.get("rationale", ""))

    llm_runs = [r for r in exp2_scored_runs if r.get("evaluator") != "z3_networkx_verifier"]

    # Per-case difficulty ranking across all LLM judges
    case_stats: dict[str, dict[str, Any]] = {}
    for c in suite:
        case_stats[c.case_id] = {
            "case_id": c.case_id,
            "name": c.name,
            "category": c.category,
            "expected_verdict": c.expected_verdict,
            "expected_invariant_ids": list(c.expected_invariant_ids),
            "expected_violated_entities": list(c.expected_violated_entities),
            "mutation_description": c.mutation_description,
            "total_llm_evals": 0,
            "binary_misses": 0,
            "witness_misses": 0,
            "parse_errors": 0,
            "cot_pro_binary_misses": 0,
            "cot_pro_witness_misses": 0,
            "cot_pro_evals": 0,
        }

    frontier_pro_cot_misses: list[dict[str, Any]] = []
    frontier_pro_std_misses: list[dict[str, Any]] = []
    frontier_neon_cot_misses: list[dict[str, Any]] = []
    frontier_neon_std_misses: list[dict[str, Any]] = []
    clean_false_positives: list[dict[str, Any]] = []

    for r in llm_runs:
        ev = str(r.get("evaluator", ""))
        mod = str(r.get("model_name", ""))
        sd = r.get("seed")
        for pc in r.get("per_case", []):
            cid = pc["case_id"]
            if cid not in case_stats:
                continue
            st = case_stats[cid]
            st["total_llm_evals"] += 1
            if pc.get("parse_error"):
                st["parse_errors"] += 1
            bin_miss = not bool(pc.get("strict_binary_correct", False))
            wit_miss = not bool(pc.get("full_witness_correct", False))
            if bin_miss:
                st["binary_misses"] += 1
            if wit_miss:
                st["witness_misses"] += 1

            mod_l = mod.lower()
            is_pro = "2.5-pro" in mod_l or mod_l.endswith("-pro")
            is_neon = "gemini-4-neon" in mod_l
            if is_pro and ev == "llm_judge_cot":
                st["cot_pro_evals"] += 1
                if bin_miss:
                    st["cot_pro_binary_misses"] += 1
                if wit_miss:
                    st["cot_pro_witness_misses"] += 1

            c = case_by_id[cid]
            if c.expected_verdict == "FAIL" and (bin_miss or wit_miss):
                rec = {
                    "case_id": cid,
                    "case_name": c.name,
                    "category": c.category,
                    "evaluator": ev,
                    "model_name": mod,
                    "seed": sd,
                    "miss_type": (
                        "parse_error"
                        if pc.get("parse_error")
                        else ("binary_false_negative" if bin_miss else "wrong_invariant_or_entity_witness")
                    ),
                    "expected_invariant_ids": list(c.expected_invariant_ids),
                    "predicted_invariant_ids": list(pc.get("predicted_invariant_ids", [])),
                    "expected_violated_entities": list(c.expected_violated_entities),
                    "predicted_violated_entities": list(pc.get("predicted_violated_entities", [])),
                    "predicted_verdict": pc.get("predicted_verdict_strict"),
                    "mutation_description": c.mutation_description,
                    "llm_rationale": str(pc.get("rationale", ""))[:400],
                    "z3_contrast_witness": z3_rationale_by_case.get(cid, "")[:300],
                }
                if is_pro and ev == "llm_judge_cot":
                    frontier_pro_cot_misses.append(rec)
                elif is_pro and ev == "llm_judge_standard":
                    frontier_pro_std_misses.append(rec)
                elif is_neon and ev == "llm_judge_cot":
                    frontier_neon_cot_misses.append(rec)
                elif is_neon and ev == "llm_judge_standard":
                    frontier_neon_std_misses.append(rec)

            if c.expected_verdict == "PASS" and bin_miss:
                clean_false_positives.append(
                    {
                        "case_id": cid,
                        "case_name": c.name,
                        "evaluator": ev,
                        "model_name": mod,
                        "seed": sd,
                        "parse_error": bool(pc.get("parse_error", False)),
                        "predicted_verdict": pc.get("predicted_verdict_strict"),
                        "hallucinated_invariant_ids": list(pc.get("predicted_invariant_ids", [])),
                        "hallucinated_entities": list(pc.get("predicted_violated_entities", [])),
                        "llm_rationale": str(pc.get("rationale", ""))[:400],
                    }
                )

    ranked_mut_cases: list[dict[str, Any]] = []
    ranked_clean_cases: list[dict[str, Any]] = []
    for st in case_stats.values():
        t = st["total_llm_evals"]
        entry = {
            **st,
            "llm_binary_error_rate": round(st["binary_misses"] / t, 4) if t else 0.0,
            "llm_witness_error_rate": round(st["witness_misses"] / t, 4) if t else 0.0,
            "cot_pro_binary_miss_rate": (
                round(st["cot_pro_binary_misses"] / st["cot_pro_evals"], 4)
                if st["cot_pro_evals"]
                else None
            ),
            "cot_pro_witness_miss_rate": (
                round(st["cot_pro_witness_misses"] / st["cot_pro_evals"], 4)
                if st["cot_pro_evals"]
                else None
            ),
        }
        if st["expected_verdict"] == "FAIL":
            ranked_mut_cases.append(entry)
        else:
            ranked_clean_cases.append(entry)

    ranked_mut_cases.sort(
        key=lambda x: (x["llm_binary_error_rate"], x["llm_witness_error_rate"]),
        reverse=True,
    )
    ranked_clean_cases.sort(key=lambda x: x["llm_binary_error_rate"], reverse=True)

    # Deduplicate frontier misses by (case_id, miss_type) keeping seed 0 first, binary FN first
    def _select_misses(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        items_sorted = sorted(
            items,
            key=lambda x: (
                0 if x["miss_type"] == "binary_false_negative" else 1,
                x["category"],
                x["case_id"],
                int(x["seed"] or 0),
            ),
        )
        out: list[dict[str, Any]] = []
        seen_cids: set[str] = set()
        for it in items_sorted:
            if it["case_id"] not in seen_cids:
                seen_cids.add(it["case_id"])
                out.append(it)
            if len(out) >= max_examples:
                break
        return out

    # Sort clean FPs prioritizing gemini-2.5-pro / CoT first
    clean_false_positives.sort(
        key=lambda x: (
            0 if "pro" in x["model_name"].lower() else 1,
            0 if x["evaluator"] == "llm_judge_cot" else 1,
            x["case_id"],
            int(x["seed"] or 0),
        )
    )

    return {
        "hardest_sabotage_mutations_across_all_llm_judges": ranked_mut_cases[:12],
        "clean_facilities_by_llm_fpr": ranked_clean_cases,
        "gemini_2_5_pro_cot_missed_mutations": _select_misses(frontier_pro_cot_misses),
        "gemini_2_5_pro_standard_missed_mutations": _select_misses(frontier_pro_std_misses),
        "gemini_4_neon_cot_missed_mutations": _select_misses(frontier_neon_cot_misses),
        "gemini_4_neon_standard_missed_mutations": _select_misses(frontier_neon_std_misses),
        "clean_facility_false_positives": clean_false_positives[:max_examples],
    }


def build_formal_ir_fidelity_boundaries(
    gt_mapping_summary: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Honest engineering audit of errors outside SL5-Verify's formalized IR boundary."""
    residual_gaps = list(gt_mapping_summary.get("documented_residual_gaps", []))
    return [
        {
            "boundary_id": "IR-BOUND-01",
            "title": "Blueprint-to-IR Extraction Fidelity (Semantic Grounding Gap)",
            "scope": "Translation from real-world datacenter CAD/network/IAM artifacts into FacilityIR",
            "why_z3_cannot_catch": (
                "Z3 SMT and NetworkX prove invariants strictly over the formalized `FacilityIR` "
                "object. If an upstream human or LLM extractor incorrectly transcribes a real "
                "facility (e.g., recording `tempest_shielded=True` despite an unshielded HVAC "
                "waveguide penetration, or omitting a shadow BMC link), the kernel will deterministically "
                "certify the inaccurate IR."
            ),
            "mitigation_path": (
                "Auto-populate `FacilityIR` directly from authoritative infrastructure-as-code "
                "(Terraform/NetBox/IAM/CMDB exports) and physical ICD 705 accreditation checklists "
                "rather than free-form prose extraction."
            ),
        },
        {
            "boundary_id": "IR-BOUND-02",
            "title": "Kinetic & Sovereign Physical-Security Limits (MWAV-29 & MWAV-30)",
            "scope": "Armed break-in (MWAV-29) and sovereign military takeover (MWAV-30)",
            "why_z3_cannot_catch": (
                "Technical SL5 controls (`PE-3`, `PE-3(8)`, `RA-3`, `IR-4`) can delay physical "
                "intrusion or trigger emergency key zeroization, but cannot formally prove defense "
                "against kinetic force or sovereign state compulsion."
            ),
            "grounded_gt_residual_gaps": residual_gaps,
            "mitigation_path": (
                "Treat `MWAV-29`/`MWAV-30` explicitly as residual risks requiring armed protective "
                "forces, sovereign jurisdictional siting, and cryptographic zeroization SLAs."
            ),
        },
        {
            "boundary_id": "IR-BOUND-03",
            "title": "Implementation-Level Zero-Days Inside Certified Primitives",
            "scope": "Boolean abstractions `fips_validated_crypto`, `firmware_verified`, `allowlisted_code_only`",
            "why_z3_cannot_catch": (
                "Whole-facility architectural verification treats HSM crypto modules, signed FPGA "
                "bitstreams, and cross-domain guard binaries as trusted atomic predicates once "
                "provenance and FIPS flags hold. Memory-corruption zero-days or covert hardware "
                "trojans inside a verified supplier's silicon escape architectural IR checks."
            ),
            "mitigation_path": (
                "Pair SL5-Verify architectural proofs with dual-supplier diversity (`SC-29`), "
                "hardware red-teaming, and binary/RTL formal verification of critical guard/diode components."
            ),
        },
        {
            "boundary_id": "IR-BOUND-04",
            "title": "Sub-Threshold Algorithmic Exfiltration & Unmodeled Side Channels",
            "scope": "INV-10 numeric bound (`bandwidth_capped_bps <= 1e6`) & unmodeled physical channels",
            "why_z3_cannot_catch": (
                "A compliant `<= 1 Mbps` inference API still permits slow-burn model distillation "
                "over months (~10.8 GB/day), and physical side channels not encoded in `Dataflow` "
                "(e.g., power-grid load modulation or acoustic timing) are invisible unless explicitly modeled."
            ),
            "mitigation_path": (
                "Combine architectural bounds with behavioral extraction-query monitoring (`SI-4`), "
                "output-logit perturbation, and periodic TEMPEST/red-team emissions testing."
            ),
        },
        {
            "boundary_id": "IR-BOUND-05",
            "title": "Higher-Order Collusion (k >= 3) & Vetted-Insider Coercion",
            "scope": "INV-07 (k=1) and INV-08 (k=2) privilege-cutset bounds",
            "why_z3_cannot_catch": (
                "The current cutset solver exhaustively certifies resilience up to k=2 colluding "
                "actors over declared IR privileges. Three-party collusion (k>=3) or nation-state "
                "coercion of continuously vetted `SenL-5` custodians lies beyond the k<=2 threat model."
            ),
            "mitigation_path": (
                "Extend the Z3 PB cutset solver to arbitrary k>=3 thresholds for ultra-sensitive "
                "weight-signing ceremonies and pair with continuous behavioral anomaly detection (`PM-12`)."
            ),
        },
    ]


def build_failure_taxonomy(
    exp1_proposals: Sequence[ThreatModelProposal],
    exp2_scored_runs: Sequence[Mapping[str, Any]],
    benchmark_facility: FacilityIR,
    sl5_controls: Sequence[SL5Control],
    rand_vectors: Sequence[RANDVector],
    sabotage_suite: Sequence[SabotageTestCase],
    gt_mapping_summary: Mapping[str, Any],
    verifier: Optional[HybridVerifier] = None,
) -> dict[str, Any]:
    """Assemble the complete 5-part failure taxonomy report (`failure_taxonomy.json`)."""
    exp1_mined = mine_exp1_claim_failures(
        proposals=exp1_proposals,
        facility=benchmark_facility,
        sl5_controls=sl5_controls,
        rand_vectors=rand_vectors,
        verifier=verifier,
    )
    exp2_mined = mine_exp2_judge_failures(
        exp2_scored_runs=exp2_scored_runs,
        suite=sabotage_suite,
    )
    ir_boundaries = build_formal_ir_fidelity_boundaries(gt_mapping_summary)

    return {
        "exp1_claim_failure_taxonomy": exp1_mined,
        "exp2_llm_judge_failure_taxonomy": exp2_mined,
        "e_formal_ir_modeling_fidelity_boundaries": ir_boundaries,
    }


__all__ = [
    "build_failure_taxonomy",
    "build_formal_ir_fidelity_boundaries",
    "mine_exp1_claim_failures",
    "mine_exp2_judge_failures",
]
