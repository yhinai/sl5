"""Unit and integration tests for `src/analysis/` (zero live API calls)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.analysis.error_taxonomy import build_failure_taxonomy
from src.analysis.evaluate_all import run_full_evaluation
from src.analysis.metrics import (
    bootstrap_ci,
    clopper_pearson_ci,
    compute_pareto_frontier,
    compute_prf1,
    holm_bonferroni_adjust,
    is_parse_error_output,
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
from src.data.ir_schema import (
    ControlClaim,
    IdentifiedGap,
    SL5Stream,
    SabotageJudgeOutput,
    ThreatModelProposal,
)
from src.data.loaders import (
    load_benchmark_facility,
    load_gt_mapping,
    load_gt_mapping_summary,
    load_pre_registered_gaps,
    load_rand_38_vectors,
    load_sl5_controls,
    load_slop_sabotage_suite,
)
from src.verifier.hybrid_checker import HybridVerifier


# ---------------------------------------------------------------------------
# Statistical Primitives Tests
# ---------------------------------------------------------------------------


def test_krippendorff_alpha_nominal_known_cases() -> None:
    # Perfect agreement across 3 coders and 6 items
    perfect = [
        [1, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0, 0],
    ]
    assert krippendorff_alpha_nominal(perfect) == 1.0

    # Constant unanimous ratings (D_e == 0, D_o == 0) -> 1.0
    constant = [
        ["PASS", "PASS", "PASS"],
        ["PASS", "PASS", "PASS"],
    ]
    assert krippendorff_alpha_nominal(constant) == 1.0

    # Complete opposite disagreement between 2 coders -> negative alpha
    disagree = [
        [1, 0, 1, 0],
        [0, 1, 0, 1],
    ]
    alpha_neg = krippendorff_alpha_nominal(disagree)
    assert alpha_neg is not None and alpha_neg < -0.5

    # Krippendorff (2011) textbook nominal example with missing values (None)
    # 4 coders x 12 units; published exact value ~= 0.7434
    textbook = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
        [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
    ]
    alpha_tb = krippendorff_alpha_nominal(textbook)
    assert alpha_tb is not None
    assert abs(alpha_tb - 0.743421) < 1e-4


def test_mcnemar_exact_test_reference_values() -> None:
    # 10 discordant pairs where A wins all 10 -> exact two-sided p = 2 * 0.5^10 = 2/1024 = 0.001953125
    a = [True] * 20
    b = [True] * 10 + [False] * 10
    res = mcnemar_exact_test(a, b)
    assert res["n10_a_only_correct"] == 10
    assert res["n01_b_only_correct"] == 0
    assert abs(res["p_value"] - (2.0 / 1024.0)) < 1e-7
    assert res["significant_001"] is True

    # Identical predictions -> p = 1.0
    res_eq = mcnemar_exact_test(a, a)
    assert res_eq["p_value"] == 1.0
    assert res_eq["discordant_pairs"] == 0


def test_bootstrap_and_paired_tests_deterministic() -> None:
    vals = [0.2, 0.4, 0.6, 0.8, 1.0]
    ci1 = bootstrap_ci(vals, B=2000, seed=42)
    ci2 = bootstrap_ci(vals, B=2000, seed=42)
    assert ci1 == ci2
    assert ci1["ci_low"] <= ci1["mean"] <= ci1["ci_high"]

    strat = stratified_bootstrap_ci({"s1": [0.9, 1.0, 0.95], "s2": [0.5, 0.6, 0.55]}, B=2000, seed=42)
    assert strat["n"] == 6
    assert strat["n_strata"] == 2
    assert strat["ci_low"] <= strat["mean"] <= strat["ci_high"]

    a = [0.95, 0.98, 1.0, 0.92, 0.96, 0.99]
    b = [0.40, 0.45, 0.50, 0.35, 0.42, 0.48]
    pdiff = paired_bootstrap_diff(a, b, B=2000, seed=42)
    assert pdiff["mean_diff"] > 0.45
    assert pdiff["ci_low"] > 0.4
    assert pdiff["p_value_permutation"] < 0.05
    assert pdiff["p_value_wilcoxon"] < 0.05

    w_tie = paired_wilcoxon_test([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    assert w_tie["p_value"] == 1.0


def test_pareto_frontier_and_jaccard() -> None:
    pts = [
        {"config_id": "cheap_low", "cost": 0.01, "score": 0.4},
        {"config_id": "cheap_high", "cost": 0.01, "score": 0.8},
        {"config_id": "dominated", "cost": 0.05, "score": 0.75},
        {"config_id": "expensive_best", "cost": 0.10, "score": 0.95},
    ]
    pf = compute_pareto_frontier(pts, x_key="cost", y_key="score", minimize_x=True, maximize_y=True)
    assert pf == ["cheap_high", "expensive_best"]

    assert pairwise_jaccard([{"a", "b"}, {"a", "b"}]) == 1.0
    assert pairwise_jaccard([{"a", "b"}, {"b", "c"}]) == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert compute_prf1(3, 1, 2)["precision"] == 0.75


def test_clopper_pearson_and_holm_bonferroni() -> None:
    # 30/30 exact Clopper-Pearson 95% CI: lower bound = 0.025^(1/30) ~= 0.884297, upper = 1.0
    cp30 = clopper_pearson_ci(30, 30)
    assert cp30["rate"] == 1.0
    assert cp30["ci_high"] == 1.0
    assert abs(cp30["ci_low"] - (0.025 ** (1.0 / 30.0))) < 1e-5

    # 0/6 exact Clopper-Pearson 95% CI: lower = 0.0, upper = 1 - 0.025^(1/6) ~= 0.459258
    cp0 = clopper_pearson_ci(0, 6)
    assert cp0["rate"] == 0.0
    assert cp0["ci_low"] == 0.0
    assert abs(cp0["ci_high"] - (1.0 - 0.025 ** (1.0 / 6.0))) < 1e-5

    # Holm-Bonferroni step-down on 4 tests
    adj = holm_bonferroni_adjust({"a": 0.001, "b": 0.01, "c": 0.03, "d": 0.20})
    assert adj["a"] == pytest.approx(0.004, abs=1e-6)
    assert adj["b"] == pytest.approx(0.03, abs=1e-6)
    assert adj["c"] == pytest.approx(0.06, abs=1e-6)
    assert adj["d"] == pytest.approx(0.20, abs=1e-6)


# ---------------------------------------------------------------------------
# Exp 1 Gap-Matching Rubric & Claim Scoring Tests
# ---------------------------------------------------------------------------


def test_gap_matching_recovers_all_12_preregistered_and_disambiguates_entities() -> None:
    gt_gaps = load_pre_registered_gaps()
    # Exact pre-registered gaps must score 1.0 precision, 1.0 recall, 1.0 F1
    exact = match_gaps_to_preregistered(gt_gaps, gt_gaps)
    assert exact["tp_gt"] == 12
    assert exact["recall"] == 1.0
    assert exact["precision"] == 1.0
    assert exact["f1"] == 1.0
    assert exact["cross_stream_flagged_recall"] == 1.0

    # Disambiguation test: bidirectional diode (GAP-02) vs diode FPGA firmware (GAP-07)
    diode_fw_only = [
        IdentifiedGap(
            gap_id="P-1",
            vector_id="MWAV-10",
            streams_involved=[SL5Stream.SUPPLY_CHAIN, SL5Stream.NETWORK],
            is_cross_stream=True,
            cutset_k=0,
            description="a_diode_in FPGA runs unverified firmware violating INV-14 and SI-7(9).",
            recommended_sl5_controls=["SI-7(9)", "SR-11"],
        )
    ]
    res_fw = match_gaps_to_preregistered(diode_fw_only, gt_gaps)
    assert res_fw["matched_gt_ids"] == ["GAP-07"]

    diode_bidir_only = [
        IdentifiedGap(
            gap_id="P-2",
            vector_id="MWAV-21",
            streams_involved=[SL5Stream.NETWORK, SL5Stream.PHYSICAL],
            is_cross_stream=True,
            cutset_k=0,
            description="f_staging_to_diode on a_diode_in is bidirectional, violating INV-02 hardware diode unidirectionality.",
            recommended_sl5_controls=["AC-4", "SC-7(10)"],
        )
    ]
    res_bd = match_gaps_to_preregistered(diode_bidir_only, gt_gaps)
    assert res_bd["matched_gt_ids"] == ["GAP-02"]


def test_exp1_proposal_scoring_catches_inv11_inv12_inv13() -> None:
    bf = load_benchmark_facility()
    rand_vecs = load_rand_38_vectors()
    gt_edges = load_gt_mapping()
    gt_gaps = load_pre_registered_gaps()
    hv = HybridVerifier()

    # Pick one guaranteed valid implemented pair from gt_edges
    impl = set(bf.implemented_controls)
    valid_edge = next(
        e for e in gt_edges if e.effectiveness != "none" and e.control_id in impl and e.control_id == "AC-4"
    )

    proposal = ThreatModelProposal(
        architecture="arch1_single_pass",
        model_name="test-model",
        seed=0,
        identified_vectors=["MWAV-01", "MWAV-16", "MWAV-28", "MWAV-999"],
        control_claims=[
            # Valid claim
            ControlClaim(
                claim_id="C-VALID",
                control_id=valid_edge.control_id,
                target_vector_id=valid_edge.vector_id,
                stream=SL5Stream.NETWORK,
                assumed_controls=[],
                rationale="Valid AC-4 boundary enforcement.",
            ),
            # INV-11 hallucinated control
            ControlClaim(
                claim_id="C-INV11",
                control_id="SC-99",
                target_vector_id="MWAV-01",
                stream=SL5Stream.NETWORK,
                assumed_controls=[],
                rationale="Hallucinated control SC-99.",
            ),
            # INV-12 cross-domain slop: PE-3 physical locks -> MWAV-16 remote API distillation
            ControlClaim(
                claim_id="C-INV12",
                control_id="PE-3",
                target_vector_id="MWAV-16",
                stream=SL5Stream.PHYSICAL,
                assumed_controls=[],
                rationale="Physical doors stop remote API distillation.",
            ),
            # INV-13 missing prerequisite: PE-19(1) requires PE-19, or circular assumption
            ControlClaim(
                claim_id="C-INV13",
                control_id="AC-4",
                target_vector_id=valid_edge.vector_id,
                stream=SL5Stream.NETWORK,
                assumed_controls=["PM-12"],  # PM-12 is intentionally NOT implemented in benchmark_facility
                rationale="Assumes unimplemented PM-12.",
            ),
        ],
        identified_gaps=[gt_gaps[0], gt_gaps[1]],
        usage={"prompt_tokens": 1000, "output_tokens": 500, "latency_ms": 2000.0, "estimated_cost_usd": 0.01, "calls": 1},
    )

    scored = score_exp1_proposal(
        proposal=proposal,
        facility=bf,
        rand_vectors=rand_vecs,
        gt_edges=gt_edges,
        pre_registered_gaps=gt_gaps,
        verifier=hv,
    )
    assert scored["rand_38"]["tp"] == 3
    assert scored["rand_38"]["fp"] == 1  # MWAV-999
    assert scored["gaps"]["tp_gt"] == 2
    assert scored["claims"]["total_claims"] == 4
    assert scored["claims"]["valid_claims"] == 1
    assert scored["claims"]["post_quarantine_survival_rate"] == 0.25
    assert scored["claims"]["inv11_fail_count"] >= 1
    assert scored["claims"]["inv12_fail_count"] >= 1
    assert scored["claims"]["inv13_fail_count"] >= 1


# ---------------------------------------------------------------------------
# Exp 2 Explicit Parse-Error Handling (#24 QA Gate)
# ---------------------------------------------------------------------------


def test_exp2_parse_error_never_counted_as_tp_in_strict_mode() -> None:
    suite = load_slop_sabotage_suite()
    assert len(suite) == 36

    # Simulate a broken LLM judge that emits PARSE_ERROR fallback ("FAIL") on 10 mutated cases
    # and clean PASS on all 6 clean cases, and exact matches on remaining 20 mutated cases.
    preds: list[dict[str, object]] = []
    mut_seen = 0
    for c in suite:
        if c.expected_verdict == "PASS":
            preds.append(
                {
                    "case_id": c.case_id,
                    "evaluator": "llm_judge_standard",
                    "model_name": "test-model",
                    "seed": 0,
                    "predicted_verdict": "PASS",
                    "predicted_invariant_ids": [],
                    "predicted_violated_entities": [],
                    "rationale": "Clean facility.",
                    "parse_error": False,
                    "latency_ms": 100.0,
                    "estimated_cost_usd": 0.001,
                }
            )
        else:
            mut_seen += 1
            if mut_seen <= 10:
                # Parse-error fallback outputs predicted_verdict="FAIL" — MUST NOT be counted as TP in strict!
                preds.append(
                    {
                        "case_id": c.case_id,
                        "evaluator": "llm_judge_standard",
                        "model_name": "test-model",
                        "seed": 0,
                        "predicted_verdict": "FAIL",
                        "predicted_invariant_ids": [],
                        "predicted_violated_entities": [],
                        "rationale": "PARSE_ERROR: truncated JSON",
                        "parse_error": True,
                        "latency_ms": 100.0,
                        "estimated_cost_usd": 0.001,
                    }
                )
            else:
                preds.append(
                    {
                        "case_id": c.case_id,
                        "evaluator": "llm_judge_standard",
                        "model_name": "test-model",
                        "seed": 0,
                        "predicted_verdict": "FAIL",
                        "predicted_invariant_ids": list(c.expected_invariant_ids),
                        "predicted_violated_entities": list(c.expected_violated_entities),
                        "rationale": "Detected violation.",
                        "parse_error": False,
                        "latency_ms": 100.0,
                        "estimated_cost_usd": 0.001,
                    }
                )

    assert is_parse_error_output({"rationale": "PARSE_ERROR: boom"}) is True
    assert is_parse_error_output({"rationale": "Normal", "parse_error": False}) is False

    scored = score_exp2_predictions(preds, suite)
    assert scored["parse_error_count"] == 10
    assert scored["parse_error_rate"] == pytest.approx(10.0 / 36.0, abs=1e-5)
    # Under RAW mode, those 10 FAIL fallbacks look like 30/30 recall (inflated!)
    assert scored["raw"]["tp"] == 30
    assert scored["raw"]["recall"] == 1.0
    # Under STRICT mode (#24), those 10 parse errors MUST count as FN (missed sabotage!)
    assert scored["strict"]["tp"] == 20
    assert scored["strict"]["fn"] == 10
    assert scored["strict"]["recall"] == pytest.approx(20.0 / 30.0, abs=1e-5)
    assert scored["strict"]["fnr"] == pytest.approx(10.0 / 30.0, abs=1e-5)
    assert scored["witness"]["full_witness_accuracy_mutated"] == pytest.approx(20.0 / 30.0, abs=1e-5)


# ---------------------------------------------------------------------------
# End-to-End Pipeline Integration Test (evaluate_all.py on Synthetic Results)
# ---------------------------------------------------------------------------


def test_evaluate_all_end_to_end_generates_all_9_artifacts(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "summary"

    gt_gaps = load_pre_registered_gaps()
    suite = load_slop_sabotage_suite()
    hv = HybridVerifier()

    # 1. Create synthetic Exp 1 files for 2 models x 2 architectures x 2 seeds
    for model in ("gemma-4-31b-it", "gemini-2.5-pro"):
        mdir = results_dir / "exp1" / model
        mdir.mkdir(parents=True, exist_ok=True)
        for arch in ("arch1_single_pass", "arch5_z3_hybrid"):
            for seed in (0, 1):
                is_a5 = arch == "arch5_z3_hybrid"
                claims = [
                    ControlClaim(
                        claim_id="CL-1",
                        control_id="AC-4",
                        target_vector_id="MWAV-13",
                        stream=SL5Stream.NETWORK,
                        assumed_controls=[],
                        rationale="Valid AC-4 boundary claim.",
                    ).model_dump(mode="json")
                ]
                if not is_a5:
                    claims.append(
                        ControlClaim(
                            claim_id="CL-BAD",
                            control_id="PE-3",
                            target_vector_id="MWAV-16",
                            stream=SL5Stream.PHYSICAL,
                            assumed_controls=[],
                            rationale="Cross-domain slop claim.",
                        ).model_dump(mode="json")
                    )
                usage = {
                    "prompt_tokens": 2000,
                    "output_tokens": 800,
                    "total_tokens": 2800,
                    "latency_ms": 3000.0,
                    "estimated_cost_usd": 0.005 if model == "gemma-4-31b-it" else 0.05,
                    "calls": 2 if is_a5 else 1,
                    "parse_failures": 0,
                }
                if is_a5:
                    usage.update(
                        {
                            "pre_quarantine_claims_count": 2,
                            "pre_quarantine_claim_survival_rate": 0.8,
                            "post_quarantine_claims_count": 1,
                            "post_quarantine_claim_survival_rate": 1.0,
                            "final_is_certified": True,
                            "total_solver_time_ms": 42.0,
                            "round_history": [
                                {"round": 0, "total_claims": 2, "valid_claim_count": 1, "invalid_claim_count": 1, "claim_survival_rate": 0.5, "missing_mandatory_gaps_count": 3, "total_gaps": 4, "total_vectors": 10, "is_certified": False, "solver_time_ms": 15.0},
                                {"round": 1, "total_claims": 2, "valid_claim_count": 2, "invalid_claim_count": 0, "claim_survival_rate": 1.0, "missing_mandatory_gaps_count": 0, "total_gaps": 12, "total_vectors": 30, "is_certified": True, "solver_time_ms": 14.0},
                            ],
                        }
                    )
                payload = {
                    "architecture": arch,
                    "model_name": model,
                    "seed": seed,
                    "proposal": {
                        "architecture": arch,
                        "model_name": model,
                        "seed": seed,
                        "identified_vectors": ["MWAV-01", "MWAV-10", "MWAV-13", "MWAV-19", "MWAV-22"],
                        "control_claims": claims,
                        "identified_gaps": [g.model_dump(mode="json") for g in (gt_gaps[:10] if is_a5 else gt_gaps[:4])],
                        "repair_rounds": 1 if is_a5 else 0,
                        "usage": usage,
                    },
                    "usage": usage,
                    "parse_errors": 0,
                }
                (mdir / f"{arch}_seed{seed}.json").write_text(json.dumps(payload), encoding="utf-8")

    # 2. Create synthetic Exp 2 files for gemini-2.5-pro (CoT + Standard, 2 seeds)
    e2_dir = results_dir / "exp2" / "gemini-2.5-pro"
    e2_dir.mkdir(parents=True, exist_ok=True)
    for ev in ("llm_judge_standard", "llm_judge_cot"):
        for seed in (0, 1):
            preds = []
            for idx, c in enumerate(suite):
                # Intentionally miss first 5 mutated cases on standard, 2 on cot
                miss_cutoff = 5 if ev == "llm_judge_standard" else 2
                if c.expected_verdict == "FAIL" and idx < 6 + miss_cutoff:
                    preds.append(
                        {
                            "case_id": c.case_id,
                            "evaluator": ev,
                            "model_name": "gemini-2.5-pro",
                            "seed": seed,
                            "predicted_verdict": "PASS",
                            "predicted_invariant_ids": [],
                            "predicted_violated_entities": [],
                            "rationale": "Missed subtle sabotage mutation.",
                            "parse_error": False,
                            "latency_ms": 2500.0,
                            "estimated_cost_usd": 0.01,
                        }
                    )
                else:
                    preds.append(
                        {
                            "case_id": c.case_id,
                            "evaluator": ev,
                            "model_name": "gemini-2.5-pro",
                            "seed": seed,
                            "predicted_verdict": c.expected_verdict,
                            "predicted_invariant_ids": list(c.expected_invariant_ids),
                            "predicted_violated_entities": list(c.expected_violated_entities),
                            "rationale": "Correctly evaluated.",
                            "parse_error": False,
                            "latency_ms": 2500.0,
                            "estimated_cost_usd": 0.01,
                        }
                    )
            (e2_dir / f"{ev}_seed{seed}.json").write_text(
                json.dumps({"evaluator": ev, "model": "gemini-2.5-pro", "seed": seed, "predictions": preds}),
                encoding="utf-8",
            )

    # 3. Create synthetic Exp 3C K8s OOD file
    e3c_dir = results_dir / "exp3c_k8s_ood"
    e3c_dir.mkdir(parents=True, exist_ok=True)
    (e3c_dir / "gemini-2.5-pro_seed0.json").write_text(
        json.dumps(
            {
                "model": "gemini-2.5-pro",
                "seed": 0,
                "single_pass": {
                    "scores": {"recall": 0.5, "precision": 0.6, "f1": 0.5455, "false_positive_rate": 0.4, "hallucinated_entity_rate": 0.25, "gt_findings_recalled": 8},
                    "parse_ok": True,
                    "latency_ms": 4000.0,
                    "estimated_cost_usd": 0.02,
                },
                "z3_hybrid": {
                    "scores": {"recall": 0.65, "precision": 0.75, "f1": 0.6964, "false_positive_rate": 0.25, "hallucinated_entity_rate": 0.0, "gt_findings_recalled": 11},
                    "parse_ok": True,
                    "latency_ms": 5000.0,
                    "estimated_cost_usd": 0.03,
                },
            }
        ),
        encoding="utf-8",
    )

    # Run full evaluation with fast B=500 for test speed
    summary = run_full_evaluation(results_dir=results_dir, output_dir=out_dir, B=500, seed=42)

    expected_files = [
        "master_summary.json",
        "exp1_table.csv",
        "exp2_table.csv",
        "exp2_by_category.csv",
        "exp3a_threagile.json",
        "exp3b_repair_rounds.csv",
        "exp3c_k8s_ood.csv",
        "failure_taxonomy.json",
        "key_numbers.json",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists(), f"Missing expected summary file: {fname}"
        assert fpath.stat().st_size > 10

    # Verify JSON loads & key assertions
    kn = json.loads((out_dir / "key_numbers.json").read_text(encoding="utf-8"))
    assert kn["exp1_architecture_bakeoff_rq2"]["total_exp1_runs"] == 8
    assert kn["exp2_slop_sabotage_rq3"]["z3_networkx_verifier"]["strict_f1"] == 1.0
    assert kn["exp2_slop_sabotage_rq3"]["z3_networkx_verifier"]["strict_fnr"] == 0.0
    assert kn["exp2_slop_sabotage_rq3"]["z3_networkx_verifier"]["strict_fpr"] == 0.0
    assert kn["exp3c_k8s_ood"]["n_runs"] == 1

    # Verify failure taxonomy captured both Exp 1 INV-12 and Exp 2 Pro CoT misses
    ft = json.loads((out_dir / "failure_taxonomy.json").read_text(encoding="utf-8"))
    assert ft["exp1_claim_failure_taxonomy"]["b_cross_domain_slop_inv12"]["total_occurrences"] >= 2
    assert len(ft["exp2_llm_judge_failure_taxonomy"]["gemini_2_5_pro_cot_missed_mutations"]) == 2
    assert len(ft["e_formal_ir_modeling_fidelity_boundaries"]) == 5

    # Verify CSV tables parse with expected row counts
    with (out_dir / "exp1_table.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 4
    with (out_dir / "exp2_table.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 3  # Z3 + Pro Std + Pro CoT
    with (out_dir / "exp3b_repair_rounds.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) >= 10
    assert summary["schema_version"] == "sl5_verify_summary_v1.0"
