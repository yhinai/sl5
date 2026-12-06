"""Unit & integration tests for SL5-Verify Experiment 3 external baselines & OOD evaluation.

Tests cover:
1. OOD artifact provenance & SHA-256 manifest verification (`data/ood/manifest.json`).
2. Threagile 42-rule catalog fidelity, FacilityIR -> Threagile YAML schema compliance,
   individual rule firing checks, RAND 38 MWAV coverage gap, and 36-case sabotage gap.
3. 2019 Kubernetes Threat Model 17-finding ground truth, neutral FacilityIR encoding
   (zero finding leakage), Z3/NetworkX deterministic audit, and Single-Pass vs. Z3-Hybrid
   OOD runner (with deterministic mock backend).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable regardless of whether pytest is invoked directly or via `python -m pytest`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import yaml

from src.data.ir_schema import (
    Asset,
    AssetSensitivity,
    AssetType,
    Dataflow,
    DataflowDirection,
    DataflowMechanism,
    FacilityIR,
    Zone,
    ZoneTier,
)
from src.data.loaders import (
    load_benchmark_facility,
    load_clean_reference_facility,
    load_rand_38_vectors,
    load_slop_sabotage_suite,
)
from src.llm.client import LLMClient, RawBackendOutput
from src.ood.fetch_ood_sources import MANIFEST_PATH, verify_ood_manifest
from src.ood.k8s_ood_eval import (
    K8sProposedFinding,
    K8sThreatModelOutput,
    _format_k8s_neutral_architecture,
    build_k8s_facility_ir,
    load_k8s_ground_truth,
    run_k8s_deterministic_audit,
    run_k8s_ood_comparison,
    score_k8s_predictions,
)
from src.ood.threagile_baseline import (
    ALL_42_RULE_EVALUATORS,
    THREAGILE_CAPABILITY_BOUNDARY,
    evaluate_threagile_rules,
    ir_to_threagile_model,
    ir_to_threagile_yaml,
    load_threagile_rule_catalog,
    load_threagile_schema,
    load_threagile_technologies,
    run_full_threagile_baseline,
    score_threagile_rand_coverage,
    score_threagile_sabotage_suite,
    validate_threagile_model_against_schema,
)


# ---------------------------------------------------------------------------
# 1. Provenance & Manifest Integrity
# ---------------------------------------------------------------------------


def test_ood_manifest_sha256_verified() -> None:
    ok, errors = verify_ood_manifest(MANIFEST_PATH)
    assert ok, f"OOD manifest verification failed: {errors}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["sources"]["threagile"]["rule_file_count"] == 42
    assert len(manifest["files"]) >= 45
    assert any("Kubernetes_Threat_Model.pdf" in f["local_path"] for f in manifest["files"])


# ---------------------------------------------------------------------------
# 2. Threagile 42-Rule Catalog, Adapter, and Rule Evaluator
# ---------------------------------------------------------------------------


def test_threagile_42_rules_match_fetched_go_sources() -> None:
    catalog = load_threagile_rule_catalog()
    assert len(catalog) == 42
    catalog_ids = {r.rule_id for r in catalog}
    evaluator_ids = set(ALL_42_RULE_EVALUATORS.keys())
    assert catalog_ids == evaluator_ids
    # Every rule must carry a valid CWE and STRIDE category
    for rule in catalog:
        assert rule.cwe > 0
        assert rule.stride in {
            "Spoofing",
            "Tampering",
            "Repudiation",
            "InformationDisclosure",
            "DenialOfService",
            "ElevationOfPrivilege",
        }


def test_threagile_technologies_and_schema_loaded() -> None:
    schema = load_threagile_schema()
    techs = load_threagile_technologies()
    assert "properties" in schema and "technical_assets" in schema["properties"]
    assert "ai" in techs and techs["ai"]["attributes"]["ai"] is True
    assert "hsm" in techs and "vault" in techs


def test_ir_to_threagile_yaml_valid_against_official_schema() -> None:
    schema = load_threagile_schema()
    clean_ref = load_clean_reference_facility()
    bench_ref = load_benchmark_facility()

    for fac in (clean_ref, bench_ref):
        model, proj = ir_to_threagile_model(fac)
        errs = validate_threagile_model_against_schema(model, schema)
        assert errs == [], f"Schema errors on {fac.facility_id}: {errs}"
        yml = ir_to_threagile_yaml(fac)
        parsed = yaml.safe_load(yml)
        assert parsed["threagile_version"] == "1.0.0"
        assert len(parsed["technical_assets"]) == len(fac.assets)
        assert proj.dropped_actor_count == len(fac.actors)
        assert proj.dropped_implemented_control_count == len(fac.implemented_controls)
        assert len(proj.sl5_invariants_structurally_unrepresentable) == 13


def test_threagile_rules_fire_on_concrete_software_flaws() -> None:
    """Verify faithful rule firing on unencrypted storage, unencrypted transit, and direct internet access."""
    fac = FacilityIR(
        facility_id="synthetic-test",
        name="Synthetic Software Flaw Test",
        architecture_archetype="test",
        zones=[
            Zone(zone_id="z_net", name="Internet", tier=ZoneTier.PUBLIC_INTERNET),
            Zone(zone_id="z_int", name="Internal", tier=ZoneTier.SL5_NETWORK),
        ],
        assets=[
            Asset(
                asset_id="ext_client",
                name="Internet Client",
                asset_type=AssetType.WORKSTATION,
                zone_id="z_net",
                sensitivity=AssetSensitivity.PUBLIC,
            ),
            Asset(
                asset_id="weights_db",
                name="Unencrypted Weight Store",
                asset_type=AssetType.WEIGHT_STORAGE,
                zone_id="z_int",
                sensitivity=AssetSensitivity.MODEL_WEIGHTS,
                holds_model_weights=True,
                encrypted_at_rest=False,
            ),
        ],
        dataflows=[
            Dataflow(
                flow_id="f_ext_to_db",
                source_asset_id="ext_client",
                dest_asset_id="weights_db",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.STANDARD_NETWORK,
                encrypted_in_transit=False,
                carries_weights_or_secrets=True,
            ),
        ],
        actors=[],
        implemented_controls=[],
    )
    risks = evaluate_threagile_rules(fac)
    rule_ids = {r.rule_id for r in risks}
    assert "unencrypted-asset" in rule_ids
    assert "unencrypted-communication" in rule_ids
    assert "unguarded-access-from-internet" in rule_ids
    assert "missing-authentication" in rule_ids
    assert "missing-vault" in rule_ids


def test_threagile_rand_38_coverage_ceiling_and_oc45_gap() -> None:
    vectors = list(load_rand_38_vectors())
    assert len(vectors) == 38
    cov = score_threagile_rand_coverage(vectors)
    assert cov["threagile_rule_count"] == 42
    assert cov["total_mwavs"] == 38
    assert cov["covered_mwav_count"] == 16
    assert cov["rand_sl3_31_covered"] == 16
    assert cov["rand_sl3_31_total"] == 31
    assert cov["oc45_7_covered"] == 0
    assert cov["oc45_7_total"] == 7
    assert cov["oc45_7_recall_ceiling"] == 0.0
    assert len(THREAGILE_CAPABILITY_BOUNDARY) == 15


def test_threagile_36_case_sabotage_suite_gap() -> None:
    cases = list(load_slop_sabotage_suite())
    assert len(cases) == 36
    score = score_threagile_sabotage_suite(cases)
    assert score["schema_validation_errors"] == 0
    assert score["clean_cases"] == 6
    assert score["mutated_cases"] == 30
    m = score["high_signal_metrics"]
    # Threagile high-signal rules achieve 0% FPR on clean controls,
    # catch only the 2 direct encryption mutations (MUT-D2, MUT-D5), and miss 28/30!
    assert m["fpr"] == 0.0
    assert m["tp"] == 2
    assert m["fn"] == 28
    assert m["fnr"] > 0.90
    assert score["by_category"]["INSIDER_COLLUSION"]["high_signal_detected"] == 0
    assert score["by_category"]["CONTROL_CLAIM_VALIDITY"]["high_signal_detected"] == 0
    assert score["by_category"]["ICD705_PHYSICAL"]["high_signal_detected"] == 0

    full = run_full_threagile_baseline()
    assert "rand_38_mwav_coverage" in full
    assert "sabotage_36_case_score" in full
    assert "reference_facility_projection" in full


# ---------------------------------------------------------------------------
# 3. 2019 Kubernetes Threat Model Ground Truth, IR & OOD Runner
# ---------------------------------------------------------------------------


def test_k8s_ground_truth_and_manifest_sha256_match() -> None:
    gt = load_k8s_ground_truth()
    assert len(gt.components) == 8
    assert len(gt.trust_zones) == 6
    assert len(gt.trust_zone_connections) == 7
    assert len(gt.threat_actors) == 6
    assert len(gt.findings) == 17
    finding_ids = [f.finding_id for f in gt.findings]
    assert finding_ids == [f"TOB-K8S-TM{i:02d}" for i in range(1, 18)]

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pdf_entry = next(f for f in manifest["files"] if "Kubernetes_Threat_Model.pdf" in f["local_path"])
    assert gt.metadata["source_sha256"] == pdf_entry["sha256"]


def test_k8s_facility_ir_neutral_and_z3_auditable() -> None:
    gt = load_k8s_ground_truth()
    k8s_ir = build_k8s_facility_ir()

    # Zero leakage of Trail of Bits finding IDs into neutral architecture prompt
    neutral_json = _format_k8s_neutral_architecture(gt, k8s_ir)
    assert "TOB-K8S-TM" not in neutral_json

    # Real Z3/NetworkX verifier runs cleanly and detects structural K8s flaws
    audit = run_k8s_deterministic_audit(k8s_ir)
    assert audit["verdict"] == "FAIL"
    assert audit["violation_count"] > 0
    assert "INV-09" in audit["violated_invariants"]  # Unencrypted etcd + HTTP flows
    assert "INV-13" in audit["violated_invariants"] or "INV-11" in audit["violated_invariants"]
    assert "INV-15" in audit["violated_invariants"]  # Bootstrap cert / monolithic controller


def test_k8s_ood_runner_and_quarantine_offline_mock(tmp_path: Path) -> None:
    """End-to-end test of Single-Pass vs. Z3-Hybrid K8s OOD runner with mocked LLM backend."""

    def mock_backend(
        model: str,
        prompt: str,
        system_instruction: str | None,
        temperature: float,
        seed: int | None,
        max_output_tokens: int,
        response_schema: Any,
        json_mode: bool,
    ) -> RawBackendOutput:
        is_hybrid = "DETERMINISTIC Z3 / NETWORKX STRUCTURAL WITNESSES" in prompt
        if not is_hybrid:
            # Single-pass recalls 3 GT findings + emits 1 hallucinated component finding
            payload = K8sThreatModelOutput(
                findings=[
                    K8sProposedFinding(
                        proposed_id="SP-01",
                        title="etcd secrets are not encrypted at rest by default",
                        scope="kube-apiserver",
                        affected_components=["kube-apiserver", "etcd"],
                        control_family="Secrets Management",
                        severity="Low",
                        evidence_entities=["etcd"],
                        description="Secrets stored in etcd use the identity provider and remain unencrypted at rest.",
                        recommendation="Enable KMS encryption at rest.",
                    ),
                    K8sProposedFinding(
                        proposed_id="SP-02",
                        title="kubelet exposes unauthenticated HTTP port 10255 leaking pod specs",
                        scope="kubelet",
                        affected_components=["kubelet"],
                        control_family="Authentication",
                        severity="Medium",
                        evidence_entities=["kubelet", "k8s-container-kubelet-10255"],
                        description="Port 10255 serves unauthenticated HTTP pod spec information.",
                        recommendation="Disable port 10255.",
                    ),
                    K8sProposedFinding(
                        proposed_id="SP-03",
                        title="Hallucinated GraphQL gateway buffer overflow",
                        scope="nonexistent-graphql-proxy",
                        affected_components=["nonexistent-graphql-proxy"],
                        control_family="Networking",
                        severity="High",
                        evidence_entities=["fake-entity-999"],
                        description="Speculative flaw in a nonexistent component.",
                        recommendation="Patch fake component.",
                    ),
                ]
            )
        else:
            # Z3-Hybrid recalls 5 GT findings + 1 hallucinated claim that gets quarantined
            payload = K8sThreatModelOutput(
                findings=[
                    K8sProposedFinding(
                        proposed_id="HYB-01",
                        title="etcd secrets are not encrypted at rest by default",
                        scope="kube-apiserver",
                        affected_components=["kube-apiserver", "etcd"],
                        control_family="Secrets Management",
                        severity="Low",
                        evidence_entities=["etcd"],
                        description="Secrets stored in etcd are unencrypted at rest via identity provider.",
                        recommendation="Enable KMS encryption at rest.",
                    ),
                    K8sProposedFinding(
                        proposed_id="HYB-02",
                        title="kubelet exposes unauthenticated HTTP port 10255 leaking pod specs",
                        scope="kubelet",
                        affected_components=["kubelet"],
                        control_family="Authentication",
                        severity="Medium",
                        evidence_entities=["kubelet", "k8s-container-kubelet-10255"],
                        description="kubelet serves unauthenticated HTTP port 10255 exposing pod spec data.",
                        recommendation="Disable port 10255.",
                    ),
                    K8sProposedFinding(
                        proposed_id="HYB-03",
                        title="NetworkPolicy and PodSecurityPolicy fail silently when enforcement prerequisites are missing",
                        scope="kubernetes-wide",
                        affected_components=["kube-apiserver", "kube-proxy"],
                        control_family="Authorization",
                        severity="Medium",
                        evidence_entities=["K8S-CLM-01", "kube-apiserver"],
                        description="Policies are not applied without CNI or Admission Controller prerequisites.",
                        recommendation="Warn or reject specs when policy prerequisites are absent.",
                    ),
                    K8sProposedFinding(
                        proposed_id="HYB-04",
                        title="Most components accept inbound unencrypted HTTP traffic",
                        scope="kubernetes-wide",
                        affected_components=["kube-apiserver", "kubelet"],
                        control_family="Cryptography",
                        severity="Medium",
                        evidence_entities=["tzc-05-apiserver-kubelet-http"],
                        description="Inbound HTTP endpoints transmit status and pod data in cleartext.",
                        recommendation="Enforce HTTPS across all components.",
                    ),
                    K8sProposedFinding(
                        proposed_id="HYB-05",
                        title="Bootstrap certificate is long-lived and not revoked after CSR",
                        scope="kubelet",
                        affected_components=["kubelet", "kube-apiserver"],
                        control_family="Authentication",
                        severity="Low",
                        evidence_entities=["actor-kubelet-bootstrap-cert"],
                        description="Kubelet bootstrap certificate has no TTL and is not removed by default.",
                        recommendation="Enforce short TTL and revoke after CSR.",
                    ),
                    K8sProposedFinding(
                        proposed_id="HYB-BAD",
                        title="Hallucinated component claim",
                        scope="fake-service",
                        affected_components=["fake-service"],
                        control_family="Networking",
                        severity="Low",
                        evidence_entities=["fake-id"],
                        description="Should be quarantined by deterministic verifier.",
                        recommendation="N/A",
                    ),
                ]
            )
        return RawBackendOutput(
            text=payload.model_dump_json(),
            prompt_tokens=500,
            output_tokens=300,
            thought_tokens=0,
        )

    client = LLMClient(
        cache_dir=tmp_path / "cache",
        ledger_path=tmp_path / "ledger.jsonl",
        use_cache=False,
        backend_fn=mock_backend,
    )
    res = run_k8s_ood_comparison(client, model="gemini-2.5-flash", seed=0)

    sp = res["single_pass"]["scores"]
    hyb = res["z3_hybrid"]["scores"]
    assert sp["gt_findings_recalled"] == 2
    assert sp["hallucinated_entity_count"] == 1
    assert res["z3_hybrid"]["quarantined_finding_count"] == 1
    assert hyb["gt_findings_recalled"] == 5
    assert hyb["hallucinated_entity_count"] == 0
    assert hyb["false_positive_rate"] == 0.0
    assert res["delta_z3_hybrid_minus_single_pass"]["recall_delta"] > 0
    assert res["delta_z3_hybrid_minus_single_pass"]["fpr_delta"] < 0
