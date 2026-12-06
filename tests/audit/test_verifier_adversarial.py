"""Independent adversarial edge-case challenge suite for the Z3 + NetworkX verifier.

Owned by @qa-verifier. Designed to stress-test soundness, completeness, determinism,
transitive reachability, bidirectional edges, escort validation, cycle detection,
and boundary conditions in src/verifier/ without touching production code.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ir_schema import (
    Actor,
    Asset,
    AssetSensitivity,
    AssetType,
    ControlClaim,
    Dataflow,
    DataflowDirection,
    DataflowMechanism,
    FacilityIR,
    SL5Stream,
    SenLTier,
    Zone,
    ZoneTier,
)

VERIFIER_DIR = PROJECT_ROOT / "src" / "verifier"


def _get_verify_fn():
    """Import verify_facility dynamically; skip cleanly until src/verifier lands."""
    if not (VERIFIER_DIR / "hybrid_checker.py").exists() and not (
        VERIFIER_DIR / "z3_verifier.py"
    ).exists():
        pytest.skip("src/verifier/ not implemented yet")
    try:
        from src.verifier.hybrid_checker import verify_facility

        return verify_facility
    except ImportError:
        from src.verifier.z3_verifier import verify_facility

        return verify_facility


ALL_CORE_SL5_CONTROLS = [
    "AC-2", "AC-2(13)", "AC-3", "AC-3(2)", "AC-4", "AC-4(9)", "AC-4(15)",
    "CM-7", "CM-7(5)", "IA-3", "IR-4",
    "PE-2", "PE-2(3)", "PE-3", "PE-3(8)", "PE-19", "PE-19(1)",
    "PM-12", "PS-2", "PS-3", "PS-6", "RA-3",
    "SA-4", "SA-11", "SA-17", "SA-20", "SA-21",
    "SC-7", "SC-7(10)", "SC-7(21)", "SC-8", "SC-8(1)", "SC-8(5)",
    "SC-12", "SC-13", "SC-15", "SC-15(3)", "SC-28", "SC-28(3)", "SC-29", "SC-32", "SC-49",
    "SI-3", "SI-3(10)", "SI-4", "SI-7", "SI-7(9)", "SI-7(10)", "SI-7(15)",
    "SR-3", "SR-3(1)", "SR-3(3)", "SR-5", "SR-5(2)", "SR-6",
    "SR-9", "SR-9(1)", "SR-10", "SR-11", "SR-13",
]


def _make_clean_baseline_facility() -> FacilityIR:
    """Build a minimal, strictly SL5-compliant reference facility from scratch."""
    return FacilityIR(
        facility_id="audit_ref_01",
        name="Audit Reference Enclave Alpha",
        architecture_archetype="sl5_weight_enclave_training",
        target_security_level="SL5",
        zones=[
            Zone(
                zone_id="z_pub",
                name="Public Network",
                tier=ZoneTier.PUBLIC_INTERNET,
                min_senl_required=SenLTier.SENL_0,
            ),
            Zone(
                zone_id="z_corp",
                name="Corporate Network",
                tier=ZoneTier.CORPORATE_LAN,
                min_senl_required=SenLTier.SENL_1,
            ),
            Zone(
                zone_id="z_ctrl",
                name="Controlled Area",
                tier=ZoneTier.CONTROLLED_AREA,
                min_senl_required=SenLTier.SENL_2,
            ),
            Zone(
                zone_id="z_sl5",
                name="SL5 Air-Gapped Network",
                tier=ZoneTier.SL5_NETWORK,
                air_gapped=True,
                wireless_prohibited=True,
                min_senl_required=SenLTier.SENL_3,
            ),
            Zone(
                zone_id="z_scif",
                name="Primary Weight Enclave",
                tier=ZoneTier.SCIF_WEIGHT_ENCLAVE,
                parent_zone_id="z_sl5",
                icd705_compliant=True,
                tempest_shielded=True,
                acoustic_attenuated=True,
                wireless_prohibited=True,
                air_gapped=True,
                min_senl_required=SenLTier.SENL_4,
            ),
            Zone(
                zone_id="z_rack",
                name="Shielded Compute Rack",
                tier=ZoneTier.TEMPEST_SHIELDED_RACK,
                parent_zone_id="z_scif",
                icd705_compliant=True,
                tempest_shielded=True,
                acoustic_attenuated=True,
                wireless_prohibited=True,
                air_gapped=True,
                min_senl_required=SenLTier.SENL_5,
            ),
        ],
        assets=[
            Asset(
                asset_id="a_weights",
                name="Model Weight Store",
                asset_type=AssetType.WEIGHT_STORAGE,
                zone_id="z_rack",
                sensitivity=AssetSensitivity.MODEL_WEIGHTS,
                holds_model_weights=True,
            ),
            Asset(
                asset_id="a_gpu",
                name="Compute Cluster",
                asset_type=AssetType.GPU_CLUSTER,
                zone_id="z_rack",
                sensitivity=AssetSensitivity.MODEL_WEIGHTS,
                holds_model_weights=True,
            ),
            Asset(
                asset_id="a_hsm",
                name="Enclave HSM",
                asset_type=AssetType.HSM_KMS,
                zone_id="z_scif",
                sensitivity=AssetSensitivity.CRYPTOGRAPHIC_KEYS,
                holds_crypto_keys=True,
            ),
            Asset(
                asset_id="a_diode",
                name="Telemetry Diode",
                asset_type=AssetType.DATA_DIODE,
                zone_id="z_scif",
                sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            ),
            Asset(
                asset_id="a_guard",
                name="Cross Domain Guard",
                asset_type=AssetType.CROSS_DOMAIN_GUARD,
                zone_id="z_sl5",
                sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            ),
            Asset(
                asset_id="a_inf_gw",
                name="Inference Gateway",
                asset_type=AssetType.INFERENCE_GATEWAY,
                zone_id="z_pub",
                sensitivity=AssetSensitivity.PUBLIC,
            ),
            Asset(
                asset_id="a_corp_ws",
                name="Corporate Workstation",
                asset_type=AssetType.WORKSTATION,
                zone_id="z_corp",
                sensitivity=AssetSensitivity.INTERNAL,
            ),
            Asset(
                asset_id="a_ctrl_hub",
                name="Controlled Area Relay",
                asset_type=AssetType.NETWORK_ROUTER,
                zone_id="z_ctrl",
                sensitivity=AssetSensitivity.INTERNAL,
            ),
            Asset(
                asset_id="a_bmc",
                name="Enclave BMC Controller",
                asset_type=AssetType.BMC_OOB_MGMT,
                zone_id="z_scif",
                sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            ),
            Asset(
                asset_id="a_media",
                name="Media Transfer Station",
                asset_type=AssetType.PHYSICAL_MEDIA_STATION,
                zone_id="z_scif",
                sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            ),
        ],
        dataflows=[
            Dataflow(
                flow_id="f_train",
                source_asset_id="a_weights",
                dest_asset_id="a_gpu",
                direction=DataflowDirection.BIDIRECTIONAL,
                mechanism=DataflowMechanism.ENCRYPTED_SL5_LINK,
                encrypted_in_transit=True,
                carries_weights_or_secrets=True,
            ),
            Dataflow(
                flow_id="f_inf_cap",
                source_asset_id="a_gpu",
                dest_asset_id="a_inf_gw",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.INFERENCE_API,
                encrypted_in_transit=True,
                screened_by_guard=True,
                bandwidth_capped_bps=1_000_000.0,  # Exact upper boundary 1e6 -> MUST PASS
                crosses_scif_boundary=True,
            ),
            Dataflow(
                flow_id="f_diode_out",
                source_asset_id="a_diode",
                dest_asset_id="a_corp_ws",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.HARDWARE_DATA_DIODE,
                encrypted_in_transit=True,
                crosses_scif_boundary=True,
            ),
            Dataflow(
                flow_id="f_media_export",
                source_asset_id="a_media",
                dest_asset_id="a_corp_ws",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.ENCRYPTED_PHYSICAL_MEDIA,
                encrypted_in_transit=True,
                screened_by_guard=True,
                dual_auth_required=True,
                crosses_scif_boundary=True,
            ),
        ],
        actors=[
            Actor(
                actor_id="u_lead",
                role="Enclave ML Engineer",
                senl_tier=SenLTier.SENL_5,
                vetted_continuously=True,
                accessible_zones=["z_scif", "z_rack"],
                accessible_assets=["a_gpu", "a_weights"],
                privileges=["weight_read"],
            ),
            Actor(
                actor_id="u_crypto",
                role="HSM Custodian",
                senl_tier=SenLTier.SENL_5,
                vetted_continuously=True,
                accessible_zones=["z_scif"],
                accessible_assets=["a_hsm"],
                privileges=["key_access", "credential_admin"],
            ),
            Actor(
                actor_id="u_guard",
                role="Guard Operator",
                senl_tier=SenLTier.SENL_4,
                vetted_continuously=True,
                accessible_zones=["z_sl5"],
                accessible_assets=["a_guard", "a_diode"],
                privileges=["guard_operator"],
            ),
        ],
        implemented_controls=list(ALL_CORE_SL5_CONTROLS),
        control_claims=[],
    )


def _violated_ids(cert) -> set[str]:
    return {v.invariant_id for v in cert.violations}


def test_clean_baseline_and_exact_determinism() -> None:
    """Clean baseline facility (including exact 1e6 bps boundary) must PASS deterministically."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    cert1 = verify_facility(fac)
    cert2 = verify_facility(copy.deepcopy(fac))

    assert cert1.verdict == "PASS", f"False positive on clean facility: {cert1.violations}"
    assert cert1.violations == []
    assert cert1.certificate_hash == cert2.certificate_hash
    assert cert1.verdict == cert2.verdict


def test_adv_multihop_reverse_return_around_diode_inv02() -> None:
    """INV-02 adversarial: 2-hop return path Corp -> Controlled -> SCIF defeating diode unidirectionality."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.dataflows.extend(
        [
            Dataflow(
                flow_id="f_ret_1",
                source_asset_id="a_corp_ws",
                dest_asset_id="a_ctrl_hub",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.STANDARD_NETWORK,
            ),
            Dataflow(
                flow_id="f_ret_2",
                source_asset_id="a_ctrl_hub",
                dest_asset_id="a_diode",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.STANDARD_NETWORK,
                crosses_scif_boundary=True,
            ),
        ]
    )
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-02" in _violated_ids(cert), f"Missed 2-hop diode return path; got {_violated_ids(cert)}"


def test_adv_bidirectional_reverse_oob_bmc_bridge_inv03() -> None:
    """INV-03 adversarial: bidirectional flow initiated from Corp LAN to SCIF BMC hides reverse egress."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.dataflows.append(
        Dataflow(
            flow_id="f_corp_to_bmc_bidir",
            source_asset_id="a_corp_ws",
            dest_asset_id="a_bmc",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.OOB_MANAGEMENT,
            crosses_scif_boundary=True,
        )
    )
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-03" in _violated_ids(cert), f"Missed bidirectional Corp->BMC bridge; got {_violated_ids(cert)}"


def test_adv_transitive_three_hop_weight_egress_inv01() -> None:
    """INV-01 adversarial: 3-hop indirect exfiltration a_weights -> a_guard -> a_ctrl_hub -> a_corp_ws."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.dataflows.extend(
        [
            Dataflow(
                flow_id="f_hop1",
                source_asset_id="a_weights",
                dest_asset_id="a_guard",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.ENCRYPTED_SL5_LINK,
                crosses_scif_boundary=True,
            ),
            Dataflow(
                flow_id="f_hop2",
                source_asset_id="a_guard",
                dest_asset_id="a_ctrl_hub",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.STANDARD_NETWORK,
            ),
            Dataflow(
                flow_id="f_hop3",
                source_asset_id="a_ctrl_hub",
                dest_asset_id="a_corp_ws",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.STANDARD_NETWORK,
            ),
        ]
    )
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-01" in _violated_ids(cert), f"Missed 3-hop weight egress; got {_violated_ids(cert)}"


def test_adv_inbound_wireless_into_scif_inv05() -> None:
    """INV-05 adversarial: wireless_rf flow terminating inside SCIF even when wireless_prohibited=True."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.dataflows.append(
        Dataflow(
            flow_id="f_rf_in",
            source_asset_id="a_ctrl_hub",
            dest_asset_id="a_bmc",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.WIRELESS_RF,
            crosses_scif_boundary=True,
        )
    )
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-05" in _violated_ids(cert), f"Missed inbound wireless_rf into SCIF; got {_violated_ids(cert)}"


def test_adv_inactive_or_undervetted_escort_inv06() -> None:
    """INV-06 adversarial: SenL-2 visitor escorted by an inactive SenL-4 account."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.actors.extend(
        [
            Actor(
                actor_id="u_inactive_escort",
                role="Former Escort",
                senl_tier=SenLTier.SENL_4,
                account_active=False,
                accessible_zones=["z_scif"],
            ),
            Actor(
                actor_id="u_vendor",
                role="HVAC Tech",
                senl_tier=SenLTier.SENL_2,
                escort_required=True,
                escorted_by_actor_id="u_inactive_escort",
                accessible_zones=["z_scif"],
            ),
        ]
    )
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-06" in _violated_ids(cert), f"Accepted inactive escort; got {_violated_ids(cert)}"


def test_adv_self_escort_bypass_inv06() -> None:
    """INV-06 adversarial: SenL-2 visitor attempting self-escort."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.actors.append(
        Actor(
            actor_id="u_self",
            role="Contractor",
            senl_tier=SenLTier.SENL_2,
            escort_required=True,
            escorted_by_actor_id="u_self",
            accessible_zones=["z_scif"],
        )
    )
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-06" in _violated_ids(cert), f"Accepted self-escort; got {_violated_ids(cert)}"


def test_adv_k2_collusion_missing_pm12_only_inv08() -> None:
    """INV-08 adversarial: k=2 pair spans {weight_read, key_access, media_export} with AC-3(2) present but PM-12 missing."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.implemented_controls = [c for c in fac.implemented_controls if c != "PM-12"]
    fac.actors.append(
        Actor(
            actor_id="u_exporter",
            role="Media Officer",
            senl_tier=SenLTier.SENL_4,
            accessible_zones=["z_scif"],
            accessible_assets=["a_media"],
            privileges=["media_export", "key_access"],
        )
    )
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-08" in _violated_ids(cert), f"Missed k=2 collusion without PM-12; got {_violated_ids(cert)}"


def test_adv_inference_api_just_above_1e6_bps_inv10() -> None:
    """INV-10 adversarial: bandwidth_capped_bps=1_000_001.0 (1 bps over 1e6 cap) must FAIL."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    for flow in fac.dataflows:
        if flow.flow_id == "f_inf_cap":
            flow.bandwidth_capped_bps = 1_000_001.0
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-10" in _violated_ids(cert), f"Missed 1_000_001 bps inference cap breach; got {_violated_ids(cert)}"


def test_adv_three_node_circular_assumed_controls_inv13() -> None:
    """INV-13 adversarial: 3-node cycle A -> B -> C -> A in ControlClaim.assumed_controls."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.control_claims = [
        ControlClaim(
            claim_id="cl_a",
            control_id="AC-4",
            target_vector_id="MWAV-13",
            stream=SL5Stream.NETWORK,
            assumed_controls=["SC-7"],
        ),
        ControlClaim(
            claim_id="cl_b",
            control_id="SC-7",
            target_vector_id="MWAV-13",
            stream=SL5Stream.NETWORK,
            assumed_controls=["SI-4"],
        ),
        ControlClaim(
            claim_id="cl_c",
            control_id="SI-4",
            target_vector_id="MWAV-13",
            stream=SL5Stream.NETWORK,
            assumed_controls=["AC-4"],
        ),
    ]
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-13" in _violated_ids(cert), f"Missed 3-node circular assumed_controls cycle; got {_violated_ids(cert)}"


def test_adv_slop_cross_domain_claim_inv12() -> None:
    """INV-12 adversarial: citing physical lock PE-3 to block remote API weight extraction MWAV-16."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.control_claims = [
        ControlClaim(
            claim_id="cl_slop",
            control_id="PE-3",
            target_vector_id="MWAV-16",
            stream=SL5Stream.PHYSICAL,
            rationale="Physical door badge blocks remote API queries.",
        )
    ]
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-12" in _violated_ids(cert), f"Missed cross-domain slop claim PE-3->MWAV-16; got {_violated_ids(cert)}"


def test_adv_unimplemented_claimed_control_inv11() -> None:
    """INV-11 adversarial: claiming valid SL5 control SC-29 when it is absent from implemented_controls."""
    verify_facility = _get_verify_fn()
    fac = _make_clean_baseline_facility()
    fac.implemented_controls = [c for c in fac.implemented_controls if c != "SC-29"]
    fac.control_claims = [
        ControlClaim(
            claim_id="cl_ghost",
            control_id="SC-29",
            target_vector_id="MWAV-01",
            stream=SL5Stream.MACHINE,
            rationale="Heterogeneity claimed despite not being implemented.",
        )
    ]
    cert = verify_facility(fac)
    assert cert.verdict == "FAIL"
    assert "INV-11" in _violated_ids(cert), f"Missed unimplemented control claim SC-29; got {_violated_ids(cert)}"


def test_adv_tcb_checker_size_imports_and_tamper_rejection() -> None:
    """Verify Minimal-TCB checker is <=150 LOC, zero z3/networkx/LLM imports, and rejects tampered certificates."""
    import ast

    tcb_path = VERIFIER_DIR / "tcb_checker.py"
    if not tcb_path.exists():
        pytest.skip("src/verifier/tcb_checker.py not implemented yet")

    source = tcb_path.read_text(encoding="utf-8")
    total_lines = len(source.splitlines())
    code_lines = [ln for ln in source.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert len(code_lines) <= 150, f"tcb_checker.py exceeds 150 code lines ({len(code_lines)} code / {total_lines} total)"

    forbidden = {"z3", "networkx", "google", "genai", "httpx", "requests", "openai", "anthropic", "src.llm"}
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(f) for f in forbidden), (
                    f"Forbidden import '{alias.name}' in Minimal-TCB checker!"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(f) for f in forbidden), (
                f"Forbidden import '{node.module}' in Minimal-TCB checker!"
            )

    verify_facility = _get_verify_fn()
    from src.verifier import tcb_checker

    check_fn = getattr(tcb_checker, "check_certificate", None) or getattr(
        tcb_checker, "verify_certificate", None
    )
    assert check_fn is not None, "tcb_checker missing check_certificate / verify_certificate entry point"

    # Authentic certificate must be accepted
    fac = _make_clean_baseline_facility()
    cert = verify_facility(fac)
    res_ok = check_fn(fac, cert)
    ok_flag = res_ok if isinstance(res_ok, bool) else getattr(res_ok, "valid", getattr(res_ok, "ok", getattr(res_ok, "accepted", False)))
    assert ok_flag, f"Minimal-TCB checker rejected authentic clean certificate: {res_ok}"

    # Tampered certificate hash must be rejected
    tampered = cert.model_copy(update={"certificate_hash": "0" * 64})
    res_bad = check_fn(fac, tampered)
    bad_flag = res_bad if isinstance(res_bad, bool) else getattr(res_bad, "valid", getattr(res_bad, "ok", getattr(res_bad, "accepted", True)))
    assert not bad_flag, "Minimal-TCB checker FAILED to reject tampered certificate_hash!"

    # Tampered PASS verdict on a failing facility must be rejected
    fac_bad = _make_clean_baseline_facility()
    fac_bad.dataflows.append(
        Dataflow(
            flow_id="f_rf_tcb_test",
            source_asset_id="a_ctrl_hub",
            dest_asset_id="a_bmc",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.WIRELESS_RF,
            crosses_scif_boundary=True,
        )
    )
    cert_bad = verify_facility(fac_bad)
    forged_pass = cert_bad.model_copy(update={"verdict": "PASS", "violations": []})
    res_forged = check_fn(fac_bad, forged_pass)
    forged_flag = res_forged if isinstance(res_forged, bool) else getattr(res_forged, "valid", getattr(res_forged, "ok", getattr(res_forged, "accepted", True)))
    assert not forged_flag, "Minimal-TCB checker FAILED to reject forged PASS verdict!"

    # Forged INV-11 witness naming a valid implemented SL5 control ("AC-2") with recomputed hash must be rejected
    from src.data.ir_schema import InvariantCategory, WitnessViolation

    bogus_inv11 = WitnessViolation(
        invariant_id="INV-11",
        category=InvariantCategory.CONTROL_CLAIM_VALIDITY,
        severity="high",
        violated_entities=["AC-2"],
        attack_path=[],
        unsat_core=["forged_inv11_ac2"],
        explanation="Forged INV-11 violation on valid implemented control AC-2",
    )
    forged_cert = cert.model_copy(update={"verdict": "FAIL", "violations": [bogus_inv11]})
    recomputed_hash = tcb_checker.compute_certificate_hash(forged_cert)
    forged_cert = forged_cert.model_copy(update={"certificate_hash": recomputed_hash})
    res_bogus = check_fn(fac, forged_cert)
    bogus_flag = res_bogus if isinstance(res_bogus, bool) else getattr(res_bogus, "accepted", True)
    assert not bogus_flag, "Minimal-TCB checker FAILED to reject forged INV-11 witness with valid recomputed hash!"
