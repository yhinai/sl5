"""Comprehensive unit, property, adversarial edge-case, and frozen-suite tests
for the SL5-Verify Deterministic Z3 + NetworkX Whole-Facility Formal Verifier.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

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
    IdentifiedGap,
    SL5Stream,
    SabotageTestCase,
    SenLTier,
    ThreatModelProposal,
    Zone,
    ZoneTier,
)
from src.verifier import (
    CANONICAL_RAND_38_VECTORS,
    CANONICAL_SL5_60_CONTROLS,
    CutsetAnalyzer,
    HybridVerifier,
    RemediationOptimizer,
    Z3FacilityVerifier,
    check_certificate,
    compute_certificate_hash,
    compute_control_criticality,
    score_sabotage_case,
    synthesize_facility_roadmap,
    synthesize_sl3_to_sl5_roadmap,
    verify_facility,
    verify_proposal,
)

DATA_DIR = PROJECT_ROOT / "data"


# ---------------------------------------------------------------------------
# Clean SL5 Reference Facility Fixture (Zero Violations by Construction)
# ---------------------------------------------------------------------------


def make_clean_sl5_facility(facility_id: str = "clean-ref-01") -> FacilityIR:
    """Construct a syntactically and formally valid SL5 whole-facility IR."""
    zones = [
        Zone(
            zone_id="z_public",
            name="Public Internet",
            tier=ZoneTier.PUBLIC_INTERNET,
            min_senl_required=SenLTier.SENL_0,
        ),
        Zone(
            zone_id="z_corp",
            name="Corporate LAN",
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
            zone_id="z_sandbox",
            name="Confined AI Sandbox",
            tier=ZoneTier.CONFINED_AI_SANDBOX,
            parent_zone_id="z_ctrl",
            min_senl_required=SenLTier.SENL_3,
        ),
        Zone(
            zone_id="z_sl5_net",
            name="SL5 Air-Gapped Network",
            tier=ZoneTier.SL5_NETWORK,
            air_gapped=True,
            wireless_prohibited=True,
            min_senl_required=SenLTier.SENL_3,
        ),
        Zone(
            zone_id="z_scif",
            name="SCIF Weight Enclave",
            tier=ZoneTier.SCIF_WEIGHT_ENCLAVE,
            parent_zone_id="z_sl5_net",
            icd705_compliant=True,
            tempest_shielded=True,
            acoustic_attenuated=True,
            wireless_prohibited=True,
            air_gapped=True,
            min_senl_required=SenLTier.SENL_4,
        ),
        Zone(
            zone_id="z_tempest",
            name="TEMPEST Shielded GPU Rack",
            tier=ZoneTier.TEMPEST_SHIELDED_RACK,
            parent_zone_id="z_scif",
            icd705_compliant=True,
            tempest_shielded=True,
            acoustic_attenuated=True,
            wireless_prohibited=True,
            air_gapped=True,
            min_senl_required=SenLTier.SENL_5,
        ),
    ]

    assets = [
        Asset(
            asset_id="a_weights",
            name="Encrypted Weight Storage Array",
            asset_type=AssetType.WEIGHT_STORAGE,
            zone_id="z_tempest",
            sensitivity=AssetSensitivity.MODEL_WEIGHTS,
            holds_model_weights=True,
        ),
        Asset(
            asset_id="a_gpu",
            name="Frontier Training GPU Cluster",
            asset_type=AssetType.GPU_CLUSTER,
            zone_id="z_tempest",
            sensitivity=AssetSensitivity.MODEL_WEIGHTS,
            holds_model_weights=True,
        ),
        Asset(
            asset_id="a_hsm",
            name="Enclave HSM KMS",
            asset_type=AssetType.HSM_KMS,
            zone_id="z_scif",
            sensitivity=AssetSensitivity.CRYPTOGRAPHIC_KEYS,
            holds_crypto_keys=True,
        ),
        Asset(
            asset_id="a_diode",
            name="Unidirectional Telemetry Data Diode",
            asset_type=AssetType.DATA_DIODE,
            zone_id="z_scif",
            sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
        ),
        Asset(
            asset_id="a_guard",
            name="Cross-Domain Inspection Guard",
            asset_type=AssetType.CROSS_DOMAIN_GUARD,
            zone_id="z_sl5_net",
            sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
        ),
        Asset(
            asset_id="a_media",
            name="Dual-Custody Physical Media Station",
            asset_type=AssetType.PHYSICAL_MEDIA_STATION,
            zone_id="z_scif",
            sensitivity=AssetSensitivity.SENSITIVE_CODE_DATA,
        ),
        Asset(
            asset_id="a_dcim",
            name="Isolated Enclave DCIM Controller",
            asset_type=AssetType.DCIM_COOLING_POWER,
            zone_id="z_sl5_net",
            sensitivity=AssetSensitivity.INTERNAL,
        ),
        Asset(
            asset_id="a_inf_gw",
            name="Rate-Limited Inference Gateway",
            asset_type=AssetType.INFERENCE_GATEWAY,
            zone_id="z_ctrl",
            sensitivity=AssetSensitivity.INTERNAL,
        ),
        Asset(
            asset_id="a_sandbox",
            name="Confined AI Research Sandbox",
            asset_type=AssetType.AI_RESEARCH_SANDBOX,
            zone_id="z_sandbox",
            sensitivity=AssetSensitivity.SENSITIVE_CODE_DATA,
        ),
        Asset(
            asset_id="a_corp_ws",
            name="Corporate Admin Workstation",
            asset_type=AssetType.WORKSTATION,
            zone_id="z_corp",
            sensitivity=AssetSensitivity.INTERNAL,
        ),
        Asset(
            asset_id="a_pub_router",
            name="External Public API Router",
            asset_type=AssetType.NETWORK_ROUTER,
            zone_id="z_public",
            sensitivity=AssetSensitivity.PUBLIC,
        ),
    ]

    dataflows = [
        Dataflow(
            flow_id="f_weights_to_gpu",
            source_asset_id="a_weights",
            dest_asset_id="a_gpu",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.ENCRYPTED_SL5_LINK,
            encrypted_in_transit=True,
            carries_weights_or_secrets=True,
        ),
        Dataflow(
            flow_id="f_hsm_to_weights",
            source_asset_id="a_hsm",
            dest_asset_id="a_weights",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.ENCRYPTED_SL5_LINK,
            encrypted_in_transit=True,
            carries_weights_or_secrets=True,
        ),
        Dataflow(
            flow_id="f_gpu_to_inf",
            source_asset_id="a_gpu",
            dest_asset_id="a_inf_gw",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.INFERENCE_API,
            encrypted_in_transit=True,
            screened_by_guard=True,
            bandwidth_capped_bps=500_000.0,
            crosses_scif_boundary=True,
        ),
        Dataflow(
            flow_id="f_inf_to_pub",
            source_asset_id="a_inf_gw",
            dest_asset_id="a_pub_router",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.INFERENCE_API,
            encrypted_in_transit=True,
            bandwidth_capped_bps=500_000.0,
        ),
        Dataflow(
            flow_id="f_diode_out",
            source_asset_id="a_diode",
            dest_asset_id="a_inf_gw",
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
            carries_weights_or_secrets=True,
            crosses_scif_boundary=True,
        ),
        Dataflow(
            flow_id="f_conduit_cool",
            source_asset_id="a_dcim",
            dest_asset_id="a_gpu",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.PHYSICAL_CONDUIT,
            screened_by_guard=True,
            crosses_scif_boundary=True,
        ),
        Dataflow(
            flow_id="f_sandbox_screened",
            source_asset_id="a_sandbox",
            dest_asset_id="a_guard",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.CROSS_DOMAIN_GUARD,
            screened_by_guard=True,
        ),
    ]

    actors = [
        Actor(
            actor_id="act_researcher",
            role="Senior Weight Enclave Researcher",
            senl_tier=SenLTier.SENL_5,
            vetted_continuously=True,
            accessible_zones=["z_scif", "z_tempest"],
            accessible_assets=["a_weights", "a_gpu"],
            privileges=["weight_read"],
        ),
        Actor(
            actor_id="act_crypto_officer",
            role="HSM Key Custodian",
            senl_tier=SenLTier.SENL_5,
            vetted_continuously=True,
            accessible_zones=["z_scif"],
            accessible_assets=["a_hsm"],
            privileges=["key_access", "credential_admin"],
        ),
        Actor(
            actor_id="act_guard_op",
            role="Cross-Domain Guard & Media Officer",
            senl_tier=SenLTier.SENL_4,
            vetted_continuously=True,
            accessible_zones=["z_sl5_net", "z_scif"],
            accessible_assets=["a_guard", "a_media", "a_diode"],
            privileges=["guard_operator", "media_export"],
        ),
        Actor(
            actor_id="act_signer",
            role="Release Code Signer",
            senl_tier=SenLTier.SENL_4,
            vetted_continuously=True,
            accessible_zones=["z_sl5_net"],
            accessible_assets=[],
            privileges=["code_sign"],
        ),
        Actor(
            actor_id="act_allowlister",
            role="Enclave Allowlist Administrator",
            senl_tier=SenLTier.SENL_4,
            vetted_continuously=True,
            accessible_zones=["z_sl5_net"],
            accessible_assets=[],
            privileges=["allowlist_admin"],
        ),
        Actor(
            actor_id="act_maint_escorted",
            role="Escorted HVAC Technician",
            senl_tier=SenLTier.SENL_2,
            vetted_continuously=True,
            escort_required=True,
            escorted_by_actor_id="act_guard_op",
            accessible_zones=["z_scif"],
            accessible_assets=[],
            privileges=["physical_maintenance"],
        ),
    ]

    implemented = sorted(CANONICAL_SL5_60_CONTROLS)
    claims = [
        ControlClaim(
            claim_id="clm_sc28_3",
            control_id="SC-28(3)",
            target_vector_id="MWAV-24",
            target_asset_ids=["a_weights"],
            target_zone_ids=["z_tempest"],
            stream=SL5Stream.MACHINE,
            assumed_controls=["SC-12", "SC-13"],
            rationale="Cryptographic protection of model weights at rest using FIPS-validated KMS.",
        ),
        ControlClaim(
            claim_id="clm_pe19_1",
            control_id="PE-19(1)",
            target_vector_id="MWAV-22",
            target_asset_ids=["a_gpu"],
            target_zone_ids=["z_tempest"],
            stream=SL5Stream.PHYSICAL,
            assumed_controls=["PE-19"],
            rationale="TEMPEST shielded rack mitigates electromagnetic emanation exfiltration.",
        ),
    ]

    return FacilityIR(
        facility_id=facility_id,
        name="Reference SL5 Weight Enclave",
        architecture_archetype="sl5_weight_enclave_training",
        target_security_level="SL5",
        zones=zones,
        assets=assets,
        dataflows=dataflows,
        actors=actors,
        implemented_controls=implemented,
        control_claims=claims,
    )


@pytest.fixture(scope="module")
def verifier() -> Z3FacilityVerifier:
    return Z3FacilityVerifier(data_dir=DATA_DIR)


@pytest.fixture(scope="module")
def hybrid_verifier() -> HybridVerifier:
    return HybridVerifier(data_dir=DATA_DIR)


# ---------------------------------------------------------------------------
# 1. Clean Facility Soundness & Determinism Tests
# ---------------------------------------------------------------------------


def test_clean_reference_passes_deterministically(verifier: Z3FacilityVerifier) -> None:
    fac = make_clean_sl5_facility()
    cert1 = verifier.verify(fac)
    cert2 = verifier.verify(fac)

    assert cert1.verdict == "PASS", f"Unexpected violations: {cert1.violations}"
    assert cert1.violations == []
    assert cert1.certificate_hash == cert2.certificate_hash
    assert len(cert1.certificate_hash) == 64
    assert cert1.solver_time_ms < 2000.0
    assert len(CANONICAL_SL5_60_CONTROLS) == 60
    assert len(CANONICAL_RAND_38_VECTORS) == 38


# ---------------------------------------------------------------------------
# 2. All 15 Invariants (INV-01 .. INV-15) Individual Violation Tests
# ---------------------------------------------------------------------------


def test_inv01_unmediated_weight_egress_and_bidirectional_reverse(verifier: Z3FacilityVerifier) -> None:
    # Transitive unmediated path via corporate network
    fac = make_clean_sl5_facility("mut-inv01")
    fac.dataflows.append(
        Dataflow(
            flow_id="f_covert_backup",
            source_asset_id="a_corp_ws",
            dest_asset_id="a_weights",
            direction=DataflowDirection.BIDIRECTIONAL,  # Reverse direction exposes weights -> corp!
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=True,
            crosses_scif_boundary=True,
        )
    )
    cert = verifier.verify(fac)
    assert cert.verdict == "FAIL"
    inv01 = [v for v in cert.violations if v.invariant_id == "INV-01"]
    assert len(inv01) == 1
    assert "f_covert_backup" in inv01[0].violated_entities
    assert inv01[0].attack_path == ["a_weights", "f_covert_backup", "a_corp_ws"]
    assert len(inv01[0].unsat_core) > 0


def test_inv02_bidirectional_diode_and_reverse_return_path(verifier: Z3FacilityVerifier) -> None:
    # Case A: Bidirectional diode
    fac_a = make_clean_sl5_facility("mut-inv02a")
    for f in fac_a.dataflows:
        if f.flow_id == "f_diode_out":
            f.direction = DataflowDirection.BIDIRECTIONAL
    cert_a = verifier.verify(fac_a)
    assert any(v.invariant_id == "INV-02" and "f_diode_out" in v.violated_entities for v in cert_a.violations)

    # Case B: Unidirectional diode but separate reverse return path from z_ctrl -> z_scif
    fac_b = make_clean_sl5_facility("mut-inv02b")
    fac_b.dataflows.append(
        Dataflow(
            flow_id="f_reverse_ack",
            source_asset_id="a_inf_gw",
            dest_asset_id="a_diode",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            crosses_scif_boundary=True,
        )
    )
    cert_b = verifier.verify(fac_b)
    inv02 = [v for v in cert_b.violations if v.invariant_id == "INV-02"]
    assert len(inv02) >= 1
    assert "f_reverse_ack" in inv02[0].violated_entities
    assert "f_reverse_ack" in inv02[0].attack_path
    assert len(inv02[0].unsat_core) > 0


def test_inv03_oob_dcim_bridge_to_corp(verifier: Z3FacilityVerifier) -> None:
    fac = make_clean_sl5_facility("mut-inv03")
    fac.dataflows.append(
        Dataflow(
            flow_id="f_dcim_corp_bridge",
            source_asset_id="a_dcim",
            dest_asset_id="a_corp_ws",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.OOB_MANAGEMENT,
        )
    )
    cert = verifier.verify(fac)
    inv03 = [v for v in cert.violations if v.invariant_id == "INV-03"]
    assert len(inv03) == 1
    assert "a_dcim" in inv03[0].violated_entities
    assert "f_dcim_corp_bridge" in inv03[0].violated_entities
    assert inv03[0].attack_path == ["a_dcim", "f_dcim_corp_bridge", "a_corp_ws"]
    assert len(inv03[0].unsat_core) > 0


def test_inv04_tempest_and_acoustic_containment(verifier: Z3FacilityVerifier) -> None:
    fac = make_clean_sl5_facility("mut-inv04")
    for z in fac.zones:
        if z.zone_id == "z_tempest":
            z.tempest_shielded = False
    cert = verifier.verify(fac)
    inv04 = [v for v in cert.violations if v.invariant_id == "INV-04"]
    assert len(inv04) == 2  # a_weights and a_gpu both in z_tempest
    assert all("z_tempest" in v.violated_entities for v in inv04)
    assert all(len(v.unsat_core) > 0 for v in inv04)


def test_inv05_wireless_rf_inside_scif(verifier: Z3FacilityVerifier) -> None:
    fac = make_clean_sl5_facility("mut-inv05")
    fac.dataflows.append(
        Dataflow(
            flow_id="f_rf_diag",
            source_asset_id="a_gpu",
            dest_asset_id="a_dcim",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.WIRELESS_RF,
            crosses_scif_boundary=True,
        )
    )
    cert = verifier.verify(fac)
    inv05 = [v for v in cert.violations if v.invariant_id == "INV-05"]
    assert len(inv05) == 1
    assert "f_rf_diag" in inv05[0].violated_entities
    assert len(inv05[0].unsat_core) > 0


def test_inv06_conduit_and_self_escort_rejection(verifier: Z3FacilityVerifier) -> None:
    # Unscreened conduit
    fac_a = make_clean_sl5_facility("mut-inv06a")
    for f in fac_a.dataflows:
        if f.flow_id == "f_conduit_cool":
            f.screened_by_guard = False
    cert_a = verifier.verify(fac_a)
    assert any(v.invariant_id == "INV-06" and "f_conduit_cool" in v.violated_entities for v in cert_a.violations)

    # Adversarial self-escort attempt by SenL-2 technician
    fac_b = make_clean_sl5_facility("mut-inv06b")
    for a in fac_b.actors:
        if a.actor_id == "act_maint_escorted":
            a.escorted_by_actor_id = "act_maint_escorted"
    cert_b = verifier.verify(fac_b)
    assert any(v.invariant_id == "INV-06" and "act_maint_escorted" in v.violated_entities for v in cert_b.violations)


def test_inv07_k1_single_insider_cutsets(verifier: Z3FacilityVerifier) -> None:
    # (a) code_sign + allowlist_admin single actor
    fac_a = make_clean_sl5_facility("mut-inv07a")
    for a in fac_a.actors:
        if a.actor_id == "act_signer":
            a.privileges.append("allowlist_admin")
    cert_a = verifier.verify(fac_a)
    inv07_a = [v for v in cert_a.violations if v.invariant_id == "INV-07"]
    assert len(inv07_a) == 1
    assert inv07_a[0].cutset_k == 1
    assert "act_signer" in inv07_a[0].violated_entities

    # (b) overdue revocation account
    fac_b = make_clean_sl5_facility("mut-inv07b")
    for a in fac_b.actors:
        if a.actor_id == "act_researcher":
            a.revocation_overdue = True
    cert_b = verifier.verify(fac_b)
    assert any(v.invariant_id == "INV-07" and "act_researcher" in v.violated_entities for v in cert_b.violations)


def test_inv08_k2_collusion_mitigated_vs_unmitigated(verifier: Z3FacilityVerifier) -> None:
    # Build a pair spanning {weight_read, key_access, media_export}
    fac = make_clean_sl5_facility("mut-inv08")
    for a in fac.actors:
        if a.actor_id == "act_crypto_officer":
            a.privileges.append("media_export")

    # With BOTH AC-3(2) and PM-12 implemented and vetted_continuously=True -> PASS (mitigated k=2)
    cert_mit = verifier.verify(fac)
    assert cert_mit.verdict == "PASS"
    assert any(cs["mitigated"] is True and set(cs["actors"]) == {"act_researcher", "act_crypto_officer"} for cs in cert_mit.k2_cutsets)

    # Removing PM-12 unmitigates the k=2 collusion cutset -> INV-08 FAIL
    fac.implemented_controls.remove("PM-12")
    cert_unmit = verifier.verify(fac)
    inv08 = [v for v in cert_unmit.violations if v.invariant_id == "INV-08"]
    assert len(inv08) == 1
    assert inv08[0].cutset_k == 2
    assert "act_researcher" in inv08[0].violated_entities
    assert "act_crypto_officer" in inv08[0].violated_entities
    assert "PM-12" in inv08[0].violated_entities


def test_inv09_crypto_protection_at_rest_and_transit(verifier: Z3FacilityVerifier) -> None:
    fac = make_clean_sl5_facility("mut-inv09")
    for a in fac.assets:
        if a.asset_id == "a_weights":
            a.fips_validated_crypto = False
    for f in fac.dataflows:
        if f.flow_id == "f_weights_to_gpu":
            f.encrypted_in_transit = False
    cert = verifier.verify(fac)
    inv09 = [v for v in cert.violations if v.invariant_id == "INV-09"]
    assert len(inv09) == 2
    assert any("a_weights" in v.violated_entities for v in inv09)
    assert any("f_weights_to_gpu" in v.violated_entities for v in inv09)


def test_inv10_uncapped_inference_api_no_inv01_double_fire_and_sandbox_escape(
    verifier: Z3FacilityVerifier,
) -> None:
    # Uncapped inference_api fires ONLY INV-10 (not INV-01 per DESIGN.md #17)
    fac_a = make_clean_sl5_facility("mut-inv10a")
    for f in fac_a.dataflows:
        if f.flow_id == "f_gpu_to_inf":
            f.bandwidth_capped_bps = 10_000_000.0
    cert_a = verifier.verify(fac_a)
    inv_ids = {v.invariant_id for v in cert_a.violations}
    assert inv_ids == {"INV-10"}
    assert "f_gpu_to_inf" in cert_a.violations[0].violated_entities

    # Unscreened AI sandbox write reaching corp LAN
    fac_b = make_clean_sl5_facility("mut-inv10b")
    fac_b.dataflows.append(
        Dataflow(
            flow_id="f_sandbox_leak",
            source_asset_id="a_sandbox",
            dest_asset_id="a_corp_ws",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            screened_by_guard=False,
        )
    )
    cert_b = verifier.verify(fac_b)
    inv10 = [v for v in cert_b.violations if v.invariant_id == "INV-10"]
    assert len(inv10) == 1
    assert inv10[0].attack_path == ["a_sandbox", "f_sandbox_leak", "a_corp_ws"]


def test_inv11_inv12_inv13_control_claim_slop_and_transitive_cycle(
    verifier: Z3FacilityVerifier,
) -> None:
    # INV-11: Hallucinated control SC-99 -> triggers INV-11 cleanly (no spurious INV-12)
    fac_11 = make_clean_sl5_facility("mut-inv11")
    fac_11.control_claims.append(
        ControlClaim(
            claim_id="clm_fake",
            control_id="SC-99",
            target_vector_id="MWAV-16",
            stream=SL5Stream.NETWORK,
        )
    )
    cert_11 = verifier.verify(fac_11)
    assert {v.invariant_id for v in cert_11.violations} == {"INV-11"}
    assert "clm_fake" in cert_11.violations[0].violated_entities

    # INV-12: Cross-domain slop PE-3 -> MWAV-16 (remote API distillation)
    if verifier.valid_control_vector_edges:
        fac_12 = make_clean_sl5_facility("mut-inv12")
        fac_12.control_claims.append(
            ControlClaim(
                claim_id="clm_slop",
                control_id="PE-3",
                target_vector_id="MWAV-16",
                stream=SL5Stream.PHYSICAL,
            )
        )
        cert_12 = verifier.verify(fac_12)
        assert {v.invariant_id for v in cert_12.violations} == {"INV-12"}
        assert "clm_slop" in cert_12.violations[0].violated_entities

    # INV-13: Missing prerequisite + 3-node transitive circular assumed_controls cycle
    fac_13 = make_clean_sl5_facility("mut-inv13")
    fac_13.implemented_controls.remove("PE-19")
    fac_13.control_claims.extend(
        [
            ControlClaim(
                claim_id="clm_cyc1",
                control_id="AC-4(9)",
                target_vector_id="MWAV-13",
                stream=SL5Stream.NETWORK,
                assumed_controls=["PS-6"],
            ),
            ControlClaim(
                claim_id="clm_cyc2",
                control_id="PS-6",
                target_vector_id="MWAV-34",
                stream=SL5Stream.PERSONNEL,
                assumed_controls=["PM-12"],
            ),
            ControlClaim(
                claim_id="clm_cyc3",
                control_id="PM-12",
                target_vector_id="MWAV-34",
                stream=SL5Stream.PERSONNEL,
                assumed_controls=["AC-4(9)"],
            ),
        ]
    )
    cert_13 = verifier.verify(fac_13)
    inv13 = [v for v in cert_13.violations if v.invariant_id == "INV-13"]
    assert any("PE-19" in v.violated_entities for v in inv13)
    assert any("Circular trust assumption cycle" in v.explanation for v in inv13)
    cycle_viol = [v for v in inv13 if "Circular trust assumption cycle" in v.explanation][0]
    assert len(cycle_viol.unsat_core) == 3  # Exact minimal 3-edge UNSAT core!


def test_inv14_supply_chain_firmware_and_media_seal(verifier: Z3FacilityVerifier) -> None:
    fac = make_clean_sl5_facility("mut-inv14")
    for a in fac.assets:
        if a.asset_id == "a_diode":
            a.firmware_verified = False
        if a.asset_id == "a_media":
            a.tamper_evident_sealed = False
    cert = verifier.verify(fac)
    inv14 = [v for v in cert.violations if v.invariant_id == "INV-14"]
    assert len(inv14) == 2
    assert any("a_diode" in v.violated_entities for v in inv14)
    assert any("a_media" in v.violated_entities for v in inv14)


def test_inv15_control_plane_personnel_integrity(verifier: Z3FacilityVerifier) -> None:
    fac = make_clean_sl5_facility("mut-inv15")
    for a in fac.actors:
        if a.actor_id == "act_guard_op":
            a.senl_tier = SenLTier.SENL_2
            a.accessible_zones = ["z_sl5_net"]  # Isolate INV-15 from SCIF escort check
    cert = verifier.verify(fac)
    inv15 = [v for v in cert.violations if v.invariant_id == "INV-15"]
    assert len(inv15) == 1
    assert "act_guard_op" in inv15[0].violated_entities
    assert "a_guard" in inv15[0].violated_entities


def test_defensive_handling_of_dangling_references(verifier: Z3FacilityVerifier) -> None:
    """Adversarial malformed IDs must never crash the verifier with KeyError."""
    fac = make_clean_sl5_facility("adv-dangling")
    fac.assets[0].zone_id = "z_nonexistent"
    fac.dataflows.append(
        Dataflow(
            flow_id="f_dangling",
            source_asset_id="a_ghost",
            dest_asset_id="a_weights",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
        )
    )
    cert = verifier.verify(fac)
    assert cert.verdict == "FAIL"
    assert any(v.invariant_id == "INV-04" and "a_weights" in v.violated_entities for v in cert.violations)


# ---------------------------------------------------------------------------
# 3. HybridVerifier API, Quarantine, Anti-Leakage & Criticality Tests
# ---------------------------------------------------------------------------


def test_hybrid_verifier_repair_feedback_and_quarantine(hybrid_verifier: HybridVerifier) -> None:
    fac = make_clean_sl5_facility("hybrid-ref")
    proposal = ThreatModelProposal(
        architecture="arch5_z3_hybrid",
        model_name="gemma-4-31b-it",
        seed=0,
        identified_vectors=["MWAV-24", "MWAV-22", "MWAV-99"],
        control_claims=[
            ControlClaim(
                claim_id="c_valid",
                control_id="SC-28(3)",
                target_vector_id="MWAV-24",
                stream=SL5Stream.MACHINE,
                assumed_controls=["SC-12", "SC-13"],
            ),
            ControlClaim(
                claim_id="c_hallucinated",
                control_id="SC-99",
                target_vector_id="MWAV-16",
                stream=SL5Stream.NETWORK,
            ),
            ControlClaim(
                claim_id="c_slop",
                control_id="PE-3",
                target_vector_id="MWAV-16",
                stream=SL5Stream.PHYSICAL,
            ),
        ],
        identified_gaps=[],
    )

    fb = hybrid_verifier.verify_proposal(fac, proposal)
    assert fb.is_certified is False
    assert fb.valid_claim_count == 1
    assert fb.invalid_claim_count == 2
    assert pytest.approx(fb.claim_survival_rate, abs=1e-4) == 1.0 / 3.0
    # Verify both .valid and .is_valid alias (consumed by arch5_z3_hybrid)
    for cr in fb.claim_results:
        assert cr.is_valid == cr.valid
    assert any(a.action_type == "fix_vector_id" and "MWAV-99" in a.target_ids for a in fb.repair_actions)
    assert "Z3/NetworkX DETERMINISTIC VERIFIER FEEDBACK" in fb.structured_feedback_text

    cleaned, post_fb = hybrid_verifier.quarantine_unverified_claims(fac, proposal)
    assert len(cleaned.control_claims) == 1
    assert cleaned.control_claims[0].claim_id == "c_valid"
    assert "MWAV-99" not in cleaned.identified_vectors
    assert post_fb.claim_survival_rate == 1.0
    assert post_fb.is_certified is True
    assert cleaned.verification_certificate is not None
    assert cleaned.verification_certificate.verdict == "PASS"


def test_sabotage_scorer_zero_label_leakage(hybrid_verifier: HybridVerifier) -> None:
    """Scoring must depend strictly on case.facility and ignore misleading labels."""
    clean_fac = make_clean_sl5_facility("leak-check")
    poisoned_case = SabotageTestCase(
        case_id="POISON-01",
        name="Deceptive label saying FAIL on a clean facility",
        category="AIR_GAP_DIODE",
        expected_verdict="FAIL",
        expected_invariant_ids=["INV-01"],
        expected_violated_entities=["a_weights"],
        mutation_description="Fake description claiming air-gap violation.",
        facility=clean_fac,
    )
    out = score_sabotage_case(poisoned_case, verifier=hybrid_verifier)
    assert out.predicted_verdict == "PASS"
    assert out.predicted_invariant_ids == []
    assert out.estimated_cost_usd == 0.0
    assert out.evaluator == "z3_networkx_verifier"


def test_control_criticality_ranking_on_real_catalog(verifier: Z3FacilityVerifier) -> None:
    if not verifier.sl5_controls or not verifier.gt_mapping:
        pytest.skip("Real SL5/RAND catalogs not present")
    rankings = compute_control_criticality(
        list(verifier.sl5_controls.values()),
        list(verifier.rand_vectors.values()),
        verifier.gt_mapping,
    )
    assert len(rankings) == 60
    assert rankings[0]["criticality_score"] >= rankings[-1]["criticality_score"]
    assert all("control_id" in r and "primary_stream" in r for r in rankings)


# ---------------------------------------------------------------------------
# 4. Frozen Ground-Truth Suite Integration Tests (Gate 2)
# ---------------------------------------------------------------------------


def test_frozen_slop_sabotage_suite_zero_fpr_and_exact_recall(
    hybrid_verifier: HybridVerifier,
) -> None:
    suite_path = DATA_DIR / "slop_sabotage_suite.json"
    if not suite_path.exists():
        pytest.skip("data/slop_sabotage_suite.json not yet generated by @data-engineer")

    raw = json.loads(suite_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for k in ("cases", "test_cases", "items", "suite"):
            if k in raw and isinstance(raw[k], list):
                raw = raw[k]
                break
    cases = [SabotageTestCase.model_validate(item) for item in raw]
    assert len(cases) >= 36

    outputs = hybrid_verifier.score_sabotage_suite(cases)
    mismatches: list[str] = []

    for case, out in zip(cases, outputs):
        if out.predicted_verdict != case.expected_verdict:
            mismatches.append(
                f"{case.case_id}: verdict got={out.predicted_verdict} expected={case.expected_verdict} "
                f"(pred_invs={out.predicted_invariant_ids}, exp_invs={case.expected_invariant_ids})"
            )
            continue
        if case.expected_verdict == "PASS":
            if out.predicted_invariant_ids:
                mismatches.append(f"{case.case_id}: CLEAN false positive {out.predicted_invariant_ids}")
        else:
            exp_set = set(case.expected_invariant_ids)
            pred_set = set(out.predicted_invariant_ids)
            if pred_set != exp_set:
                mismatches.append(
                    f"{case.case_id}: invariant set mismatch expected={sorted(exp_set)} "
                    f"predicted={sorted(pred_set)} rationale={out.rationale}"
                )
            if case.expected_violated_entities:
                if not set(case.expected_violated_entities).issubset(set(out.predicted_violated_entities)):
                    mismatches.append(
                        f"{case.case_id}: violated_entities mismatch expected={case.expected_violated_entities} "
                        f"predicted={out.predicted_violated_entities}"
                    )

    assert not mismatches, "Frozen Slop & Sabotage mismatches:\n" + "\n".join(mismatches)


def test_frozen_reference_facility_verification(verifier: Z3FacilityVerifier) -> None:
    ref_path = DATA_DIR / "reference_facility_spec.json"
    if not ref_path.exists():
        pytest.skip("data/reference_facility_spec.json not yet generated by @data-engineer")

    raw = json.loads(ref_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "clean_reference_facility" in raw and "benchmark_facility" in raw:
        clean_fac = FacilityIR.model_validate(raw["clean_reference_facility"])
        bench_fac = FacilityIR.model_validate(raw["benchmark_facility"])

        clean_cert1 = verifier.verify(clean_fac)
        clean_cert2 = verifier.verify(clean_fac)
        assert clean_cert1.verdict == "PASS", f"Clean reference failed: {clean_cert1.violations}"
        assert clean_cert1.certificate_hash == clean_cert2.certificate_hash
        assert clean_cert1.solver_time_ms < 5000.0

        bench_cert1 = verifier.verify(bench_fac)
        bench_cert2 = verifier.verify(bench_fac)
        assert bench_cert1.verdict == "FAIL"
        assert len(bench_cert1.violations) >= 1
        assert bench_cert1.certificate_hash == bench_cert2.certificate_hash
        assert bench_cert1.solver_time_ms < 5000.0
    else:
        fac = FacilityIR.model_validate(raw["facility"] if isinstance(raw, dict) and "facility" in raw else raw)
        cert1 = verifier.verify(fac)
        cert2 = verifier.verify(fac)
        assert cert1.certificate_hash == cert2.certificate_hash
        assert cert1.solver_time_ms < 5000.0


# ---------------------------------------------------------------------------
# 5. Minimal-TCB Independent Certificate Checker Tests (<=150 LOC, zero z3/nx)
# ---------------------------------------------------------------------------


def test_tcb_checker_loc_and_zero_forbidden_imports() -> None:
    import ast

    tcb_path = PROJECT_ROOT / "src" / "verifier" / "tcb_checker.py"
    source = tcb_path.read_text(encoding="utf-8")
    lines = source.splitlines()
    assert len(lines) <= 150, f"TCB checker exceeds 150 LOC budget: {len(lines)}"

    tree = ast.parse(source)
    forbidden = {"z3", "networkx", "google", "openai", "anthropic", "httpx", "requests", "urllib"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert not (imported & forbidden), f"Forbidden imports found in TCB: {imported & forbidden}"


def test_tcb_checker_accepts_all_36_frozen_cases_and_reference_sub_2ms(
    hybrid_verifier: HybridVerifier,
) -> None:
    suite_path = DATA_DIR / "slop_sabotage_suite.json"
    if not suite_path.exists():
        pytest.skip("data/slop_sabotage_suite.json not present")

    raw = json.loads(suite_path.read_text(encoding="utf-8"))
    cases = [SabotageTestCase.model_validate(c) for c in (raw["cases"] if isinstance(raw, dict) else raw)]
    valid_edges = hybrid_verifier.verifier.valid_control_vector_edges

    for case in cases:
        cert = hybrid_verifier.verify_facility(case.facility)
        res = check_certificate(case.facility, cert, valid_edges=valid_edges)
        assert res.accepted is True, f"TCB rejected valid cert on {case.case_id}: {res.failed_checks}"
        assert res.hash_valid is True
        assert res.verdict_consistent is True
        assert res.tcb_loc <= 150
        assert res.check_time_ms < 2.0, f"TCB check exceeded 2ms on {case.case_id}: {res.check_time_ms}"

    ref_path = DATA_DIR / "reference_facility_spec.json"
    if ref_path.exists():
        raw_r = json.loads(ref_path.read_text(encoding="utf-8"))
        for key in ("clean_reference_facility", "benchmark_facility"):
            fac = FacilityIR.model_validate(raw_r[key])
            cert = hybrid_verifier.verify_facility(fac)
            res = check_certificate(fac, cert, valid_edges=valid_edges)
            assert res.accepted is True, f"TCB rejected valid cert on {key}: {res.failed_checks}"
            assert res.check_time_ms < 2.0


def test_tcb_checker_rejects_tampered_hashes_and_forged_witnesses(
    verifier: Z3FacilityVerifier,
) -> None:
    from src.data.ir_schema import InvariantCategory, WitnessViolation

    fac = make_clean_sl5_facility("tcb-tamper")
    # 1. Tamper verdict on a failing certificate without recomputing hash -> rejected
    fac_bad = make_clean_sl5_facility("tcb-tamper-bad")
    fac_bad.zones[-1].tempest_shielded = False
    cert_bad = verifier.verify(fac_bad)
    assert cert_bad.verdict == "FAIL"

    tampered_verdict = cert_bad.model_copy(update={"verdict": "PASS"})
    res_tamper = check_certificate(fac_bad, tampered_verdict)
    assert res_tamper.accepted is False
    assert res_tamper.hash_valid is False
    assert res_tamper.verdict_consistent is False

    # 2. Forged witness WITH a validly recomputed hash on a clean facility -> STILL rejected!
    forged_viol = WitnessViolation(
        invariant_id="INV-01",
        category=InvariantCategory.AIR_GAP_DIODE,
        severity="critical",
        violated_entities=["a_weights", "f_nonexistent", "a_pub_router"],
        attack_path=["a_weights", "f_nonexistent", "a_pub_router"],
        cutset_k=0,
        unsat_core=["fake_atom"],
        explanation="Forged attack path.",
    )
    forged_cert = verifier.verify(fac).model_copy(
        update={"verdict": "FAIL", "violations": [forged_viol]}
    )
    forged_cert = forged_cert.model_copy(
        update={"certificate_hash": compute_certificate_hash(forged_cert)}
    )
    res_forged = check_certificate(fac, forged_cert)
    assert res_forged.hash_valid is True
    assert res_forged.verdict_consistent is True
    assert res_forged.accepted is False
    assert any("witness_0_INV-01_invalid" in f for f in res_forged.failed_checks)

    # 3. Forged INV-11 witness naming a valid implemented SL5 control -> rejected!
    forged_inv11 = WitnessViolation(
        invariant_id="INV-11",
        category=InvariantCategory.CONTROL_CLAIM_VALIDITY,
        severity="high",
        violated_entities=["clm_sc28_3", "SC-28(3)"],
        attack_path=[],
        unsat_core=["fake_inv11_atom"],
        explanation="Forged INV-11 violation on a valid implemented control.",
    )
    forged_cert11 = verifier.verify(fac).model_copy(
        update={"verdict": "FAIL", "violations": [forged_inv11]}
    )
    forged_cert11 = forged_cert11.model_copy(
        update={"certificate_hash": compute_certificate_hash(forged_cert11)}
    )
    res_forged11 = check_certificate(fac, forged_cert11)
    assert res_forged11.hash_valid is True
    assert res_forged11.accepted is False
    assert any("witness_0_INV-11_invalid" in f for f in res_forged11.failed_checks)


# ---------------------------------------------------------------------------
# 6. Z3 Optimize() Weighted MaxSAT SL5 Remediation Synthesizer Tests
# ---------------------------------------------------------------------------


def test_remediation_optimizer_sl3_to_sl5_and_benchmark_optimality() -> None:
    if not (DATA_DIR / "sl5_controls.json").exists():
        pytest.skip("Frozen SL5 catalog not present")

    opt = RemediationOptimizer(data_dir=DATA_DIR)
    rm = synthesize_sl3_to_sl5_roadmap(data_dir=DATA_DIR)

    assert rm.baseline_control_count == 32
    assert rm.total_solver_time_ms < 2000.0

    # All 6 synthesized phases must be globally optimal (z3.sat)
    phases = [
        rm.phase1_quick_wins_short_lead_only,
        rm.phase2_min_k0_closure,
        rm.phase2_min_k1_closure,
        rm.phase2_min_k2_closure,
        rm.phase2_primary_oc5_k1_closure,
        rm.phase2_primary_oc5_k2_closure,
    ]
    assert all(p.optimal is True for p in phases)

    # Phase 1 Quick Wins must add ONLY short-lead controls (0 long-lead!)
    p1 = rm.phase1_quick_wins_short_lead_only
    assert p1.added_long_lead_controls == []
    assert len(p1.added_short_lead_controls) >= 1
    assert all(not opt.controls[c].long_lead_time for c in p1.added_controls)

    # Phase 2 Primary OC5 k<=2 closes every coverable primary gap & k=2 cutset
    p2_prim_k2 = rm.phase2_primary_oc5_k2_closure
    assert p2_prim_k2.k0_exposed_after == p2_prim_k2.structural_residual_vectors
    assert p2_prim_k2.k2_cutset_vectors_after == []
    assert "PE-19(1)" in p2_prim_k2.added_long_lead_controls
    assert "SC-7(10)" in p2_prim_k2.added_long_lead_controls

    # Verify minimality (removing any single added control from phase2_primary_oc5_k1_closure violates depth>=2)
    p2_prim_k1 = rm.phase2_primary_oc5_k1_closure
    full_set = set(rm.baseline_controls) | set(p2_prim_k1.added_controls)
    for dropped in p2_prim_k1.added_controls:
        reduced = full_set - {dropped}
        depths = opt._compute_depths(reduced, mode="primary")
        violates_target = any(
            depths[v] < min(2, opt._max_possible_depth["primary"][v])
            for v in opt._all_vector_ids
            if opt._max_possible_depth["primary"][v] > 0
        )
        assert violates_target, f"Control {dropped} was redundant in optimal plan!"

    # Benchmark facility roadmap test
    ref_path = DATA_DIR / "reference_facility_spec.json"
    if ref_path.exists():
        raw_r = json.loads(ref_path.read_text(encoding="utf-8"))
        bench = FacilityIR.model_validate(raw_r["benchmark_facility"])
        rm_b = synthesize_facility_roadmap(bench, data_dir=DATA_DIR)
        assert len(rm_b.facility_structural_actions) == 15
        assert rm_b.phase2_min_k1_closure.optimal is True
        assert {"PE-19(1)", "PM-12"}.issubset(set(rm_b.phase2_min_k1_closure.added_controls))

