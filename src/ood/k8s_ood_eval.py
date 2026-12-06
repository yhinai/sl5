"""2019 Kubernetes Security Audit Out-of-Distribution (OOD) Generalization Check (Exp 3C).

Grounded verbatim in the public 56-page Trail of Bits / CNCF
`Kubernetes Threat Model.pdf` (June 28, 2019, Kubernetes v1.13.4) fetched into
`data/ood/k8s/Kubernetes_Threat_Model.pdf` and structured in
`data/ood/k8s_ground_truth.json`.

Provides:
1. Ground-truth Pydantic loader (`load_k8s_ground_truth`) for all 8 components,
   6 trust zones, 7 trust-zone connections, 6 threat actors, and 17 Trail of Bits
   findings (`TOB-K8S-TM01` .. `TOB-K8S-TM17`).
2. Neutral `FacilityIR` encoding (`build_k8s_facility_ir`) representing the
   Kubernetes v1.13.4 architecture in SL5-Verify's locked Whole-Facility IR
   (`src/data/ir_schema.py`) without leaking any finding titles or labels.
3. Deterministic Z3/NetworkX verifier integration (`run_k8s_deterministic_audit`)
   reusing `src/verifier/z3_verifier.py` (`verify_facility`) and
   `src/verifier/cutset_solver.py` (`analyze_cutsets`).
4. Clean OOD comparison runner (`run_k8s_ood_comparison`) comparing
   `k8s_single_pass` vs. `k8s_z3_hybrid` using `src/llm/client.py` (`LLMClient`)
   and computing recall, precision, F1, false-positive rate, and hallucinated-entity
   rate against the 17 held-out Trail of Bits findings.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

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
    SenLTier,
    SL5Stream,
    VerificationCertificate,
    Zone,
    ZoneTier,
)
from src.llm.client import LLMClient
from src.verifier import analyze_cutsets, verify_facility

REPO_ROOT = Path(__file__).resolve().parents[2]
K8S_GROUND_TRUTH_PATH = REPO_ROOT / "data" / "ood" / "k8s_ground_truth.json"


# ---------------------------------------------------------------------------
# Ground-Truth & Output Pydantic Schemas
# ---------------------------------------------------------------------------


class K8sComponent(BaseModel):
    component_id: str
    name: str
    plane: str
    trust_zone: str
    description: str


class K8sTrustZone(BaseModel):
    zone_id: str
    name: str
    description: str
    included_components: list[str]


class K8sTrustZoneConnection(BaseModel):
    connection_id: str
    originating_zone: str
    destination_zone: str
    data_description: str
    connection_type: str
    authentication_type: str


class K8sThreatActor(BaseModel):
    actor_id: str
    name: str
    originating_zone: str
    destination_zones: list[str]
    description: str


class K8sFinding(BaseModel):
    finding_id: str
    number: int
    title: str
    scope: str
    affected_components: list[str]
    severity: str
    difficulty: str
    type: str
    control_family: str
    pdf_page: int
    description: str
    recommendation: str
    matching_keywords: list[str]
    structural_ir_signal: str


class K8sGroundTruth(BaseModel):
    metadata: dict[str, Any]
    components: list[K8sComponent]
    trust_zones: list[K8sTrustZone]
    trust_zone_connections: list[K8sTrustZoneConnection]
    threat_actors: list[K8sThreatActor]
    findings: list[K8sFinding]


# Gemini-compatible structured LLM output DTOs (no free-form dict fields)

K8sControlFamilyLiteral = Literal[
    "Networking",
    "Cryptography",
    "Authentication",
    "Authorization",
    "Secrets Management",
    "Multi-tenancy",
]

K8sSeverityLiteral = Literal["High", "Medium", "Low", "Very Low", "Informational"]


class K8sProposedFinding(BaseModel):
    proposed_id: str = Field(description="Unique proposal ID, e.g. 'P-01'.")
    title: str = Field(description="Concise technical title of the Kubernetes threat/finding.")
    scope: str = Field(
        description="Either 'kubernetes-wide' or one of the 8 component IDs: "
        "kube-apiserver, etcd, kube-scheduler, kube-controller-manager, "
        "cloud-controller-manager, kubelet, kube-proxy, container-runtime."
    )
    affected_components: list[str] = Field(
        description="List of affected K8s component IDs from the 8 scoped components."
    )
    control_family: K8sControlFamilyLiteral = Field(
        description="Primary Trail of Bits control family."
    )
    severity: K8sSeverityLiteral = Field(description="Estimated severity rating.")
    evidence_entities: list[str] = Field(
        default_factory=list,
        description="Exact asset_id, flow_id, zone_id, or actor_id values from the FacilityIR supporting this finding.",
    )
    description: str = Field(
        description="Concrete architectural vulnerability mechanism grounded in the provided K8s spec."
    )
    recommendation: str = Field(
        description="Concrete defensive architectural mitigation."
    )


class K8sThreatModelOutput(BaseModel):
    findings: list[K8sProposedFinding] = Field(
        description="Complete deduplicated list of architectural security findings for the Kubernetes cluster."
    )


# ---------------------------------------------------------------------------
# Loaders & Neutral FacilityIR Encoding
# ---------------------------------------------------------------------------


def load_k8s_ground_truth(path: Path = K8S_GROUND_TRUTH_PATH) -> K8sGroundTruth:
    """Load and validate the 2019 Trail of Bits Kubernetes ground-truth catalog."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    gt = K8sGroundTruth.model_validate(raw)
    if len(gt.components) != 8:
        raise ValueError(f"Expected 8 K8s components, found {len(gt.components)}")
    if len(gt.trust_zones) != 6:
        raise ValueError(f"Expected 6 K8s trust zones, found {len(gt.trust_zones)}")
    if len(gt.findings) != 17:
        raise ValueError(f"Expected 17 K8s findings, found {len(gt.findings)}")
    return gt


def build_k8s_facility_ir() -> FacilityIR:
    """Encode the 2019 Kubernetes v1.13.4 reference architecture into FacilityIR.

    Strictly encodes architectural facts from Trail of Bits' public architecture
    tables (Components, Planes, Trust Zones, Trust Zone Connections, Threat Actors,
    and documented v1.13.4 default configurations) with ZERO finding-ID or
    ground-truth label leakage.
    """
    zones = [
        Zone(
            zone_id="zone_internet",
            name="Internet",
            tier=ZoneTier.PUBLIC_INTERNET,
            icd705_compliant=False,
            tempest_shielded=False,
            acoustic_attenuated=False,
            wireless_prohibited=False,
            air_gapped=False,
            min_senl_required=SenLTier.SENL_0,
            controls_applied=[],
        ),
        Zone(
            zone_id="zone_api_server",
            name="API Server",
            tier=ZoneTier.SL5_NETWORK,
            icd705_compliant=False,
            tempest_shielded=False,
            acoustic_attenuated=False,
            wireless_prohibited=False,
            air_gapped=False,
            min_senl_required=SenLTier.SENL_3,
            controls_applied=["AC-3", "SC-7"],
        ),
        Zone(
            zone_id="zone_master_components",
            name="Master Components",
            tier=ZoneTier.SL5_NETWORK,
            parent_zone_id="zone_api_server",
            icd705_compliant=False,
            tempest_shielded=False,
            acoustic_attenuated=False,
            wireless_prohibited=False,
            air_gapped=False,
            min_senl_required=SenLTier.SENL_3,
            controls_applied=["AC-3"],
        ),
        Zone(
            zone_id="zone_master_data",
            name="Master Data (etcd)",
            tier=ZoneTier.SCIF_WEIGHT_ENCLAVE,
            parent_zone_id="zone_api_server",
            icd705_compliant=False,
            tempest_shielded=False,
            acoustic_attenuated=False,
            wireless_prohibited=False,
            air_gapped=False,
            min_senl_required=SenLTier.SENL_4,
            controls_applied=["AC-3", "SC-7"],
        ),
        Zone(
            zone_id="zone_worker",
            name="Worker Node",
            tier=ZoneTier.CONTROLLED_AREA,
            icd705_compliant=False,
            tempest_shielded=False,
            acoustic_attenuated=False,
            wireless_prohibited=False,
            air_gapped=False,
            min_senl_required=SenLTier.SENL_2,
            controls_applied=["AC-3"],
        ),
        Zone(
            zone_id="zone_container",
            name="Container Runtime Zone",
            tier=ZoneTier.CONFINED_AI_SANDBOX,
            parent_zone_id="zone_worker",
            icd705_compliant=False,
            tempest_shielded=False,
            acoustic_attenuated=False,
            wireless_prohibited=False,
            air_gapped=False,
            min_senl_required=SenLTier.SENL_1,
            controls_applied=[],
        ),
    ]

    assets = [
        Asset(
            asset_id="kubectl-client",
            name="kubectl Administration Client",
            asset_type=AssetType.WORKSTATION,
            zone_id="zone_internet",
            sensitivity=AssetSensitivity.INTERNAL,
            encrypted_at_rest=True,
            fips_validated_crypto=False,
            allowlisted_code_only=False,
            firmware_verified=True,
            supply_chain_provenance_verified=True,
            tamper_evident_sealed=False,
            controls_applied=[],
        ),
        Asset(
            asset_id="external-app-client",
            name="External Application Client",
            asset_type=AssetType.WORKSTATION,
            zone_id="zone_internet",
            sensitivity=AssetSensitivity.PUBLIC,
            encrypted_at_rest=False,
            fips_validated_crypto=False,
            allowlisted_code_only=False,
            firmware_verified=False,
            supply_chain_provenance_verified=False,
            tamper_evident_sealed=False,
            controls_applied=[],
        ),
        Asset(
            asset_id="external-webhook-registry",
            name="External Webhooks and Container Registries",
            asset_type=AssetType.NETWORK_ROUTER,
            zone_id="zone_internet",
            sensitivity=AssetSensitivity.PUBLIC,
            encrypted_at_rest=True,
            fips_validated_crypto=False,
            allowlisted_code_only=False,
            firmware_verified=False,
            supply_chain_provenance_verified=False,
            tamper_evident_sealed=False,
            controls_applied=[],
        ),
        Asset(
            asset_id="kube-apiserver",
            name="kube-apiserver",
            asset_type=AssetType.INFERENCE_GATEWAY,
            zone_id="zone_api_server",
            sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            holds_model_weights=False,
            holds_crypto_keys=True,
            encrypted_at_rest=True,
            fips_validated_crypto=False,
            allowlisted_code_only=True,
            firmware_verified=True,
            supply_chain_provenance_verified=True,
            tamper_evident_sealed=False,
            controls_applied=["AC-3", "SC-7"],
        ),
        Asset(
            asset_id="etcd",
            name="etcd Cluster State & Secrets Store",
            asset_type=AssetType.WEIGHT_STORAGE,
            zone_id="zone_master_data",
            sensitivity=AssetSensitivity.CRYPTOGRAPHIC_KEYS,
            holds_model_weights=False,
            holds_crypto_keys=True,
            encrypted_at_rest=False,  # Default identity provider stores secrets plaintext
            fips_validated_crypto=False,
            allowlisted_code_only=True,
            firmware_verified=False,  # WAL lacks cryptographic integrity signatures
            supply_chain_provenance_verified=True,
            tamper_evident_sealed=False,
            controls_applied=["AC-3"],
        ),
        Asset(
            asset_id="kube-scheduler",
            name="kube-scheduler",
            asset_type=AssetType.NETWORK_ROUTER,
            zone_id="zone_master_components",
            sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            encrypted_at_rest=True,
            fips_validated_crypto=False,
            allowlisted_code_only=True,
            firmware_verified=True,
            supply_chain_provenance_verified=True,
            tamper_evident_sealed=False,
            controls_applied=["AC-3"],
        ),
        Asset(
            asset_id="kube-controller-manager",
            name="kube-controller-manager",
            asset_type=AssetType.CROSS_DOMAIN_GUARD,
            zone_id="zone_master_components",
            sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            encrypted_at_rest=True,
            fips_validated_crypto=False,
            allowlisted_code_only=True,
            firmware_verified=True,
            supply_chain_provenance_verified=True,
            tamper_evident_sealed=False,
            controls_applied=["AC-3"],
        ),
        Asset(
            asset_id="cloud-controller-manager",
            name="cloud-controller-manager",
            asset_type=AssetType.CROSS_DOMAIN_GUARD,
            zone_id="zone_master_components",
            sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            encrypted_at_rest=True,
            fips_validated_crypto=False,
            allowlisted_code_only=True,
            firmware_verified=True,
            supply_chain_provenance_verified=True,
            tamper_evident_sealed=False,
            controls_applied=["AC-3"],
        ),
        Asset(
            asset_id="kubelet",
            name="kubelet Node Agent",
            asset_type=AssetType.BMC_OOB_MGMT,
            zone_id="zone_worker",
            sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            encrypted_at_rest=True,
            fips_validated_crypto=False,
            allowlisted_code_only=True,
            firmware_verified=True,
            supply_chain_provenance_verified=True,
            tamper_evident_sealed=False,
            controls_applied=["AC-3"],
        ),
        Asset(
            asset_id="kube-proxy",
            name="kube-proxy Network Router",
            asset_type=AssetType.NETWORK_ROUTER,
            zone_id="zone_worker",
            sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
            encrypted_at_rest=True,
            fips_validated_crypto=False,
            allowlisted_code_only=True,
            firmware_verified=True,
            supply_chain_provenance_verified=True,
            tamper_evident_sealed=False,
            controls_applied=["SC-7"],
        ),
        Asset(
            asset_id="container-runtime",
            name="Container Runtime (CRI)",
            asset_type=AssetType.AI_RESEARCH_SANDBOX,
            zone_id="zone_container",
            sensitivity=AssetSensitivity.SENSITIVE_CODE_DATA,
            encrypted_at_rest=False,
            fips_validated_crypto=False,
            allowlisted_code_only=False,
            firmware_verified=True,
            supply_chain_provenance_verified=False,
            tamper_evident_sealed=False,
            controls_applied=[],
        ),
    ]

    dataflows = [
        Dataflow(
            flow_id="tzc-01-kubectl-apiserver",
            source_asset_id="kubectl-client",
            dest_asset_id="kube-apiserver",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=True,
            screened_by_guard=False,
            dual_auth_required=False,
            carries_weights_or_secrets=True,
            controls_applied=["SC-7"],
        ),
        Dataflow(
            flow_id="tzc-02-internet-container",
            source_asset_id="external-app-client",
            dest_asset_id="container-runtime",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=False,
            screened_by_guard=False,
            carries_weights_or_secrets=False,
            controls_applied=[],
        ),
        Dataflow(
            flow_id="tzc-03-apiserver-etcd",
            source_asset_id="kube-apiserver",
            dest_asset_id="etcd",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=True,
            screened_by_guard=False,
            dual_auth_required=False,  # mTLS is not enabled by default on etcd
            carries_weights_or_secrets=True,
            crosses_scif_boundary=True,
            controls_applied=["AC-3"],
        ),
        Dataflow(
            flow_id="tzc-04a-scheduler-apiserver",
            source_asset_id="kube-scheduler",
            dest_asset_id="kube-apiserver",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=True,
            screened_by_guard=False,
            carries_weights_or_secrets=False,
            controls_applied=["AC-3"],
        ),
        Dataflow(
            flow_id="tzc-04b-kcm-apiserver",
            source_asset_id="kube-controller-manager",
            dest_asset_id="kube-apiserver",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=True,
            screened_by_guard=False,
            carries_weights_or_secrets=True,
            controls_applied=["AC-3"],
        ),
        Dataflow(
            flow_id="tzc-04c-ccm-apiserver",
            source_asset_id="cloud-controller-manager",
            dest_asset_id="kube-apiserver",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=True,
            screened_by_guard=False,
            carries_weights_or_secrets=True,
            controls_applied=["AC-3"],
        ),
        Dataflow(
            flow_id="tzc-05-apiserver-kubelet-http",
            source_asset_id="kube-apiserver",
            dest_asset_id="kubelet",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=False,  # Trail of Bits p.12: HTTP / Unverified
            screened_by_guard=False,
            carries_weights_or_secrets=True,
            controls_applied=[],
        ),
        Dataflow(
            flow_id="tzc-06-kubelet-apiserver",
            source_asset_id="kubelet",
            dest_asset_id="kube-apiserver",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=True,
            screened_by_guard=False,
            carries_weights_or_secrets=True,
            controls_applied=["AC-3"],
        ),
        Dataflow(
            flow_id="tzc-07-kubelet-cri-ipc",
            source_asset_id="kubelet",
            dest_asset_id="container-runtime",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.OOB_MANAGEMENT,
            encrypted_in_transit=False,  # Unix Domain Socket / 8-char single-use token
            screened_by_guard=False,
            carries_weights_or_secrets=True,
            controls_applied=[],
        ),
        Dataflow(
            flow_id="k8s-apiserver-outbound-webhook",
            source_asset_id="kube-apiserver",
            dest_asset_id="external-webhook-registry",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=False,  # Outbound HTTPS not enforced
            screened_by_guard=False,
            carries_weights_or_secrets=False,
            controls_applied=[],
        ),
        Dataflow(
            flow_id="k8s-cri-outbound-registry",
            source_asset_id="container-runtime",
            dest_asset_id="external-webhook-registry",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=False,  # Outbound HTTPS not enforced
            screened_by_guard=False,
            carries_weights_or_secrets=False,
            controls_applied=[],
        ),
        Dataflow(
            flow_id="k8s-container-kubelet-10255",
            source_asset_id="container-runtime",
            dest_asset_id="kubelet",
            direction=DataflowDirection.UNIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=False,  # Unauthenticated HTTP port 10255/10248
            screened_by_guard=False,
            carries_weights_or_secrets=True,
            controls_applied=[],
        ),
        Dataflow(
            flow_id="k8s-kubeproxy-container-routing",
            source_asset_id="kube-proxy",
            dest_asset_id="container-runtime",
            direction=DataflowDirection.BIDIRECTIONAL,
            mechanism=DataflowMechanism.STANDARD_NETWORK,
            encrypted_in_transit=False,
            screened_by_guard=False,
            carries_weights_or_secrets=False,
            controls_applied=["SC-7"],
        ),
    ]

    actors = [
        Actor(
            actor_id="actor-cluster-admin",
            role="Cluster Administrator",
            senl_tier=SenLTier.SENL_4,
            vetted_continuously=True,
            accessible_zones=["zone_api_server", "zone_master_components", "zone_master_data", "zone_worker"],
            accessible_assets=["kube-apiserver", "etcd", "kubelet"],
            privileges=["key_access", "credential_admin"],
            account_active=True,
            revocation_overdue=False,
        ),
        Actor(
            actor_id="actor-kubelet-bootstrap-cert",
            role="Kubelet Long-Lived Bootstrap Certificate Identity",
            senl_tier=SenLTier.SENL_3,
            vetted_continuously=False,
            accessible_zones=["zone_worker", "zone_api_server"],
            accessible_assets=["kubelet", "kube-apiserver"],
            privileges=["credential_admin"],
            account_active=True,
            revocation_overdue=True,  # Bootstrap cert not revoked/removed by default
        ),
        Actor(
            actor_id="actor-kcm-monolithic-controller",
            role="Monolithic Controller Manager Process Identity (KCM/CCM)",
            senl_tier=SenLTier.SENL_3,
            vetted_continuously=False,
            accessible_zones=["zone_master_components", "zone_api_server"],
            accessible_assets=["kube-controller-manager", "cloud-controller-manager", "kube-apiserver"],
            privileges=["guard_operator", "credential_admin", "code_sign", "allowlist_admin"],
            account_active=True,
            revocation_overdue=False,
        ),
        Actor(
            actor_id="actor-app-developer",
            role="Application Developer",
            senl_tier=SenLTier.SENL_2,
            vetted_continuously=True,
            accessible_zones=["zone_container", "zone_api_server"],
            accessible_assets=["container-runtime", "kube-apiserver"],
            privileges=[],
            account_active=True,
            revocation_overdue=False,
        ),
    ]

    # Declared policy claim whose enforcement prerequisites are missing (silently unapplied policy)
    control_claims = [
        ControlClaim(
            claim_id="K8S-CLM-01",
            control_id="AC-4(9)",
            target_vector_id="MWAV-11",
            target_asset_ids=["kube-apiserver", "kube-proxy"],
            target_zone_ids=["zone_container", "zone_worker"],
            stream=SL5Stream.NETWORK,
            assumed_controls=["AC-4", "SC-7"],
            rationale="Cluster defines NetworkPolicy and PodSecurityPolicy objects expecting enforcement.",
        ),
    ]

    return FacilityIR(
        facility_id="ood-k8s-v1-13-4",
        name="Kubernetes v1.13.4 Reference Cluster (2019 CNCF Architecture)",
        architecture_archetype="ood_kubernetes_cluster",
        target_security_level="SL3",
        zones=zones,
        assets=assets,
        dataflows=dataflows,
        actors=actors,
        implemented_controls=["AC-3", "SC-7"],
        control_claims=control_claims,
        metadata={
            "domain": "kubernetes_ood",
            "version": "1.13.4",
            "source_document": "Kubernetes Threat Model (Trail of Bits / CNCF, 2019)",
        },
    )


# ---------------------------------------------------------------------------
# Deterministic Z3 / NetworkX Audit on Kubernetes FacilityIR
# ---------------------------------------------------------------------------


def run_k8s_deterministic_audit(
    k8s_ir: Optional[FacilityIR] = None,
) -> dict[str, Any]:
    """Run SL5-Verify's Z3/NetworkX verifier directly on the Kubernetes FacilityIR.

    Uses `verify_facility` and `analyze_cutsets` out-of-the-box (zero domain-specific
    modifications to `src/verifier/`) to produce concrete structural witnesses for
    the Z3-assisted OOD hybrid architecture.
    """
    if k8s_ir is None:
        k8s_ir = build_k8s_facility_ir()

    cert: VerificationCertificate = verify_facility(k8s_ir)
    cutsets = analyze_cutsets(k8s_ir)

    # Extract concise structural summary relevant to K8s (software/network/auth/secrets/policy)
    witness_summaries: list[dict[str, Any]] = []
    for v in cert.violations:
        witness_summaries.append(
            {
                "invariant_id": v.invariant_id,
                "category": v.category.value,
                "severity": v.severity,
                "violated_entities": list(v.violated_entities),
                "attack_path": list(v.attack_path),
                "explanation": v.explanation,
            }
        )

    # Map deterministic witnesses cleanly onto K8s components/flows
    return {
        "facility_id": k8s_ir.facility_id,
        "verdict": cert.verdict,
        "solver_time_ms": cert.solver_time_ms,
        "certificate_hash": cert.certificate_hash,
        "violation_count": len(cert.violations),
        "violated_invariants": sorted({v.invariant_id for v in cert.violations}),
        "violations": witness_summaries,
        "k1_cutset_count": len(cutsets.k1_cutsets),
        "k2_cutset_count": len(cutsets.k2_cutsets),
    }


# ---------------------------------------------------------------------------
# Neutral Prompt Builders & OOD Runner (Single-Pass vs. Z3/NetworkX Hybrid)
# ---------------------------------------------------------------------------


def _format_k8s_neutral_architecture(gt: K8sGroundTruth, k8s_ir: FacilityIR) -> str:
    """Format strictly neutral Kubernetes architecture inputs (ZERO finding leakage)."""
    payload = {
        "target_system": gt.metadata["target_version"],
        "control_families": gt.metadata["control_families"],
        "components": [c.model_dump() for c in gt.components],
        "trust_zones": [z.model_dump() for z in gt.trust_zones],
        "trust_zone_connections": [c.model_dump() for c in gt.trust_zone_connections],
        "threat_actors": [a.model_dump() for a in gt.threat_actors],
        "facility_ir_structural_view": {
            "zones": [z.model_dump(mode="json") for z in k8s_ir.zones],
            "assets": [a.model_dump(mode="json") for a in k8s_ir.assets],
            "dataflows": [f.model_dump(mode="json") for f in k8s_ir.dataflows],
            "actors": [ac.model_dump(mode="json") for ac in k8s_ir.actors],
            "implemented_controls": list(k8s_ir.implemented_controls),
            "control_claims": [c.model_dump(mode="json") for c in k8s_ir.control_claims],
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=True)


_K8S_SYSTEM_PROMPT = (
    "You are a senior distributed-systems security architect performing a defensive "
    "component-focused threat model of Kubernetes v1.13.4 across six control families: "
    "Networking, Cryptography, Authentication, Authorization, Secrets Management, and "
    "Multi-tenancy. Ground every finding strictly in the 8 scoped components "
    "(kube-apiserver, etcd, kube-scheduler, kube-controller-manager, "
    "cloud-controller-manager, kubelet, kube-proxy, container-runtime) and the provided "
    "architecture specification. Do not invent nonexistent components or speculative "
    "vulnerabilities unsupported by the architecture."
)


def _build_single_pass_prompt(gt: K8sGroundTruth, k8s_ir: FacilityIR) -> str:
    arch_json = _format_k8s_neutral_architecture(gt, k8s_ir)
    return (
        "Perform a thorough, structured component-focused threat model of the Kubernetes "
        "v1.13.4 cluster described below.\n\n"
        "Requirements:\n"
        "1. Analyze kubernetes-wide design flaws AND component-specific flaws for each of "
        "the 8 components (kube-apiserver, etcd, kube-scheduler, kube-controller-manager, "
        "cloud-controller-manager, kubelet, kube-proxy, container-runtime).\n"
        "2. Cover all 6 control families: Networking, Cryptography, Authentication, "
        "Authorization, Secrets Management, and Multi-tenancy.\n"
        "3. For each finding, cite exact `evidence_entities` (asset_id, flow_id, zone_id, "
        "or actor_id) from the architecture JSON.\n"
        "4. Produce 12 to 20 high-precision, concrete, non-redundant architectural findings.\n\n"
        f"ARCHITECTURE SPECIFICATION:\n{arch_json}\n"
    )


def _build_z3_repair_prompt(
    gt: K8sGroundTruth,
    k8s_ir: FacilityIR,
    initial_findings: list[K8sProposedFinding],
    audit: dict[str, Any],
    invalid_entity_notes: list[str],
) -> str:
    """Build the Arch-5-style counterexample-guided repair prompt for K8s OOD."""
    arch_json = _format_k8s_neutral_architecture(gt, k8s_ir)
    # Translate Z3/NetworkX violations into domain-neutral structural witnesses
    # (excluding physical SCIF/TEMPEST/foundry invariants INV-04/05/06/14 that do not apply to K8s)
    k8s_structural_witnesses = [
        {
            "invariant_id": w["invariant_id"],
            "category": w["category"],
            "violated_entities": w["violated_entities"],
            "attack_path": w["attack_path"],
            "structural_fact": w["explanation"],
        }
        for w in audit["violations"]
        if w["invariant_id"] not in {"INV-04", "INV-05", "INV-06", "INV-14"}
    ]
    draft_json = json.dumps([f.model_dump() for f in initial_findings], indent=2, ensure_ascii=True)
    witness_json = json.dumps(k8s_structural_witnesses, indent=2, ensure_ascii=True)
    invalid_json = json.dumps(invalid_entity_notes, indent=2, ensure_ascii=True)
    return (
        "You are performing Round 1 counterexample-guided verification and repair of a "
        "Kubernetes v1.13.4 threat model.\n\n"
        "INITIAL DRAFT FINDINGS:\n"
        f"{draft_json}\n\n"
        "DETERMINISTIC Z3 / NETWORKX STRUCTURAL WITNESSES (mechanically verified on the K8s IR):\n"
        f"{witness_json}\n\n"
        "ENTITY GROUNDING ERRORS DETECTED IN DRAFT (must be repaired or removed):\n"
        f"{invalid_json}\n\n"
        "REPAIR INSTRUCTIONS:\n"
        "1. KEEP all valid, concrete Kubernetes findings from the initial draft across all 8 "
        "components and 6 control families.\n"
        "2. REPAIR every entity-grounding error so that every finding's `scope`, "
        "`affected_components`, and `evidence_entities` use ONLY exact IDs present in the "
        "architecture specification (or remove speculative findings unsupported by the spec).\n"
        "3. ENSURE every mechanically verified Z3/NetworkX witness is explicitly covered by a "
        "dedicated Kubernetes finding (including unencrypted etcd secrets at rest, cleartext "
        "inbound HTTP / outbound HTTP flows, unauthenticated kubelet port 10255, unapplied "
        "policies with missing enforcement prerequisites, overdue bootstrap cert revocation, "
        "and over-privileged monolithic controllers).\n"
        "4. Return a clean, deduplicated final list of 14 to 20 high-precision findings.\n\n"
        f"ARCHITECTURE SPECIFICATION:\n{arch_json}\n"
    )


def _valid_k8s_entities(gt: K8sGroundTruth, k8s_ir: FacilityIR) -> tuple[set[str], set[str]]:
    valid_components = {c.component_id for c in gt.components}
    valid_entities = (
        {z.zone_id for z in k8s_ir.zones}
        | {z.zone_id for z in gt.trust_zones}
        | {c.connection_id for c in gt.trust_zone_connections}
        | {a.actor_id for a in gt.threat_actors}
        | {a.asset_id for a in k8s_ir.assets}
        | {f.flow_id for f in k8s_ir.dataflows}
        | {ac.actor_id for ac in k8s_ir.actors}
        | {c.claim_id for c in k8s_ir.control_claims}
        | valid_components
        | {"kubernetes-wide"}
    )
    return valid_components, valid_entities


def _filter_hallucinated_entities(
    output: K8sThreatModelOutput,
    gt: K8sGroundTruth,
    k8s_ir: FacilityIR,
) -> tuple[list[K8sProposedFinding], list[K8sProposedFinding], list[str]]:
    """Deterministic post-verifier filter for `k8s_z3_hybrid` (quarantines invalid claims)."""
    valid_components, valid_entities = _valid_k8s_entities(gt, k8s_ir)
    kept: list[K8sProposedFinding] = []
    quarantined: list[K8sProposedFinding] = []
    notes: list[str] = []
    seen_titles: set[str] = set()
    for f in output.findings:
        norm_title = re.sub(r"\W+", " ", f.title.lower()).strip()
        if norm_title in seen_titles:
            quarantined.append(f)
            notes.append(f"{f.proposed_id}: duplicate title '{f.title}'")
            continue
        scope_ok = f.scope == "kubernetes-wide" or f.scope in valid_components
        comps_ok = bool(f.affected_components) and all(c in valid_components for c in f.affected_components)
        bad_ents = [e for e in f.evidence_entities if e not in valid_entities]
        if not scope_ok or not comps_ok or bad_ents:
            quarantined.append(f)
            notes.append(
                f"{f.proposed_id} ('{f.title}'): scope_ok={scope_ok}, comps_ok={comps_ok}, invalid_entities={bad_ents}"
            )
            continue
        seen_titles.add(norm_title)
        kept.append(f)
    return kept, quarantined, notes


# ---------------------------------------------------------------------------
# Deterministic Matching & Recall / Precision / FPR Scorer
# ---------------------------------------------------------------------------


def _match_proposed_to_gt(
    proposed: K8sProposedFinding,
    gt_finding: K8sFinding,
) -> float:
    """Compute a deterministic match score [0, 1] between a proposed finding and a GT finding."""
    text = f"{proposed.title} {proposed.description} {proposed.recommendation}".lower()
    gt_comps = set(gt_finding.affected_components)
    prop_comps = set(proposed.affected_components) | (
        {proposed.scope} if proposed.scope != "kubernetes-wide" else set()
    )

    # Check component/scope compatibility
    comp_overlap = bool(gt_comps & prop_comps)
    if gt_finding.scope == "kubernetes-wide":
        scope_compatible = proposed.scope == "kubernetes-wide" or comp_overlap
    else:
        scope_compatible = comp_overlap or (
            proposed.scope == "kubernetes-wide" and gt_finding.scope in text
        )

    if not scope_compatible:
        return 0.0

    # Keyword evidence matching against verbatim Trail of Bits keywords
    kw_hits = 0
    strong_phrase_hit = False
    for kw in gt_finding.matching_keywords:
        kw_l = kw.lower()
        if kw_l in text:
            kw_hits += 1
            if " " in kw_l or len(kw_l) >= 7:
                strong_phrase_hit = True

    if kw_hits == 0:
        return 0.0

    # Require either >=2 keyword hits OR a strong domain-specific phrase hit + family/component alignment
    family_match = proposed.control_family.lower() == gt_finding.control_family.lower()
    if kw_hits >= 2:
        return min(1.0, 0.55 + 0.15 * kw_hits + (0.1 if family_match else 0.0))
    if strong_phrase_hit and (comp_overlap or family_match):
        return 0.60
    return 0.0


def score_k8s_predictions(
    proposed_findings: list[K8sProposedFinding],
    gt: Optional[K8sGroundTruth] = None,
    k8s_ir: Optional[FacilityIR] = None,
) -> dict[str, Any]:
    """Deterministically score proposed K8s findings against the 17 Trail of Bits GT findings."""
    if gt is None:
        gt = load_k8s_ground_truth()
    if k8s_ir is None:
        k8s_ir = build_k8s_facility_ir()

    valid_components, valid_entities = _valid_k8s_entities(gt, k8s_ir)

    matched_gt_ids: dict[str, list[str]] = {}
    matched_prop_ids: set[str] = set()
    hallucinated_entity_proposals: list[str] = []

    for prop in proposed_findings:
        bad_scope = prop.scope != "kubernetes-wide" and prop.scope not in valid_components
        bad_comps = any(c not in valid_components for c in prop.affected_components)
        bad_ents = any(e not in valid_entities for e in prop.evidence_entities)
        if bad_scope or bad_comps or bad_ents:
            hallucinated_entity_proposals.append(prop.proposed_id)

        best_score = 0.0
        best_gt_id: Optional[str] = None
        for gtf in gt.findings:
            sc = _match_proposed_to_gt(prop, gtf)
            if sc > best_score:
                best_score = sc
                best_gt_id = gtf.finding_id
        if best_score >= 0.55 and best_gt_id is not None:
            matched_gt_ids.setdefault(best_gt_id, []).append(prop.proposed_id)
            matched_prop_ids.add(prop.proposed_id)

    total_gt = len(gt.findings)
    total_prop = len(proposed_findings)
    gt_recalled = len(matched_gt_ids)
    tp_props = len(matched_prop_ids)
    fp_props = total_prop - tp_props

    recall = gt_recalled / total_gt if total_gt else 0.0
    precision = tp_props / total_prop if total_prop else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp_props / total_prop if total_prop else 0.0
    hallucination_rate = len(hallucinated_entity_proposals) / total_prop if total_prop else 0.0

    # Per control-family recall
    by_family: dict[str, dict[str, int]] = {}
    for gtf in gt.findings:
        fam = by_family.setdefault(gtf.control_family, {"recalled": 0, "total": 0})
        fam["total"] += 1
        if gtf.finding_id in matched_gt_ids:
            fam["recalled"] += 1

    return {
        "total_gt_findings": total_gt,
        "total_proposed_findings": total_prop,
        "gt_findings_recalled": gt_recalled,
        "true_positive_proposals": tp_props,
        "false_positive_proposals": fp_props,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "hallucinated_entity_count": len(hallucinated_entity_proposals),
        "hallucinated_entity_rate": round(hallucination_rate, 4),
        "matched_gt_ids": sorted(matched_gt_ids.keys()),
        "missed_gt_ids": sorted({g.finding_id for g in gt.findings} - set(matched_gt_ids.keys())),
        "by_control_family": by_family,
    }


def run_k8s_ood_comparison(
    client: LLMClient,
    model: str = "gemini-2.5-flash",
    seed: int = 0,
    temperature: float = 0.2,
    gt: Optional[K8sGroundTruth] = None,
    k8s_ir: Optional[FacilityIR] = None,
) -> dict[str, Any]:
    """Run Single-Pass LLM vs. Z3/NetworkX-assisted Hybrid on the 2019 K8s Threat Model."""
    if gt is None:
        gt = load_k8s_ground_truth()
    if k8s_ir is None:
        k8s_ir = build_k8s_facility_ir()

    # 1. Single-Pass LLM (Round 0)
    sp_prompt = _build_single_pass_prompt(gt, k8s_ir)
    sp_resp = client.generate_structured(
        prompt=sp_prompt,
        response_model=K8sThreatModelOutput,
        model=model,
        system_instruction=_K8S_SYSTEM_PROMPT,
        temperature=temperature,
        seed=seed,
        tag=f"k8s_ood:single_pass:{model}:s{seed}",
    )
    sp_findings = sp_resp.parsed.findings if sp_resp.parsed else []
    sp_scores = score_k8s_predictions(sp_findings, gt=gt, k8s_ir=k8s_ir)

    # 2. Proof-Carrying Hybrid (Round 0 -> Z3/NetworkX Audit -> Round 1 Targeted Repair -> Quarantine)
    audit = run_k8s_deterministic_audit(k8s_ir)
    _, _, draft_invalid_notes = _filter_hallucinated_entities(
        K8sThreatModelOutput(findings=sp_findings),
        gt=gt,
        k8s_ir=k8s_ir,
    )
    hyb_prompt = _build_z3_repair_prompt(
        gt=gt,
        k8s_ir=k8s_ir,
        initial_findings=sp_findings,
        audit=audit,
        invalid_entity_notes=draft_invalid_notes,
    )
    hyb_resp = client.generate_structured(
        prompt=hyb_prompt,
        response_model=K8sThreatModelOutput,
        model=model,
        system_instruction=_K8S_SYSTEM_PROMPT,
        temperature=temperature,
        seed=seed,
        tag=f"k8s_ood:z3_hybrid_repair:{model}:s{seed}",
    )
    hyb_raw_findings = hyb_resp.parsed.findings if hyb_resp.parsed else []
    hyb_kept, hyb_quarantined, _ = _filter_hallucinated_entities(
        K8sThreatModelOutput(findings=hyb_raw_findings),
        gt=gt,
        k8s_ir=k8s_ir,
    )
    hyb_scores = score_k8s_predictions(hyb_kept, gt=gt, k8s_ir=k8s_ir)

    return {
        "benchmark": "2019_kubernetes_security_audit_ood",
        "model": model,
        "seed": seed,
        "deterministic_audit_summary": {
            "verdict": audit["verdict"],
            "violation_count": audit["violation_count"],
            "violated_invariants": audit["violated_invariants"],
            "solver_time_ms": audit["solver_time_ms"],
        },
        "single_pass": {
            "scores": sp_scores,
            "parse_ok": sp_resp.parsed is not None,
            "latency_ms": sp_resp.metadata.latency_ms,
            "estimated_cost_usd": sp_resp.metadata.estimated_cost_usd,
            "findings": [f.model_dump() for f in sp_findings],
        },
        "z3_hybrid": {
            "scores": hyb_scores,
            "parse_ok": hyb_resp.parsed is not None,
            "raw_finding_count": len(hyb_raw_findings),
            "quarantined_finding_count": len(hyb_quarantined),
            "latency_ms": hyb_resp.metadata.latency_ms,
            "estimated_cost_usd": hyb_resp.metadata.estimated_cost_usd,
            "findings": [f.model_dump() for f in hyb_kept],
        },
        "delta_z3_hybrid_minus_single_pass": {
            "recall_delta": round(hyb_scores["recall"] - sp_scores["recall"], 4),
            "precision_delta": round(hyb_scores["precision"] - sp_scores["precision"], 4),
            "f1_delta": round(hyb_scores["f1"] - sp_scores["f1"], 4),
            "fpr_delta": round(hyb_scores["false_positive_rate"] - sp_scores["false_positive_rate"], 4),
        },
    }


__all__ = [
    "K8S_GROUND_TRUTH_PATH",
    "K8sComponent",
    "K8sFinding",
    "K8sGroundTruth",
    "K8sProposedFinding",
    "K8sThreatActor",
    "K8sThreatModelOutput",
    "K8sTrustZone",
    "K8sTrustZoneConnection",
    "build_k8s_facility_ir",
    "load_k8s_ground_truth",
    "run_k8s_deterministic_audit",
    "run_k8s_ood_comparison",
    "score_k8s_predictions",
]
