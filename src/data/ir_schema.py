"""Locked Whole-Facility Intermediate Representation (IR) Contract (v1.0) for SL5-Verify.

Exact Pydantic v2 implementation of DESIGN.md Section 3.
Shared contract imported by src/data/, src/verifier/, src/architectures/, and tests/.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# 3.1 Canonical Enumerations & Constants
# ---------------------------------------------------------------------------


class SL5Stream(str, Enum):
    NETWORK = "network"
    PHYSICAL = "physical"
    MACHINE = "machine"
    PERSONNEL = "personnel"
    SUPPLY_CHAIN = "supply_chain"


class ZoneTier(str, Enum):
    PUBLIC_INTERNET = "public_internet"
    CORPORATE_LAN = "corporate_lan"
    FACILITY_PERIMETER = "facility_perimeter"
    CONTROLLED_AREA = "controlled_area"
    SL5_NETWORK = "sl5_network"
    SCIF_WEIGHT_ENCLAVE = "scif_weight_enclave"
    TEMPEST_SHIELDED_RACK = "tempest_shielded_rack"
    CONFINED_AI_SANDBOX = "confined_ai_sandbox"


class SenLTier(str, Enum):
    SENL_0 = "SenL-0"  # Unvetted / external / vendor
    SENL_1 = "SenL-1"  # Baseline corporate
    SENL_2 = "SenL-2"  # Non-public code/data
    SENL_3 = "SenL-3"  # Model-adjacent / privileged infra
    SENL_4 = "SenL-4"  # Direct/indirect weight access; dual control
    SENL_5 = "SenL-5"  # Most sensitive SCIF weight/compute compartments


class AssetSensitivity(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    SENSITIVE_CODE_DATA = "sensitive_code_data"
    MODEL_WEIGHTS = "model_weights"
    CRYPTOGRAPHIC_KEYS = "cryptographic_keys"
    SECURITY_CONTROL_PLANE = "security_control_plane"


class AssetType(str, Enum):
    GPU_CLUSTER = "gpu_cluster"
    WEIGHT_STORAGE = "weight_storage"
    HSM_KMS = "hsm_kms"
    DATA_DIODE = "data_diode"
    CROSS_DOMAIN_GUARD = "cross_domain_guard"
    INFERENCE_GATEWAY = "inference_gateway"
    DCIM_COOLING_POWER = "dcim_cooling_power"
    BMC_OOB_MGMT = "bmc_oob_mgmt"
    AI_RESEARCH_SANDBOX = "ai_research_sandbox"
    PHYSICAL_MEDIA_STATION = "physical_media_station"
    NETWORK_ROUTER = "network_router"
    WORKSTATION = "workstation"
    SUPPLY_CHAIN_COMPONENT = "supply_chain_component"


class DataflowDirection(str, Enum):
    UNIDIRECTIONAL = "unidirectional"
    BIDIRECTIONAL = "bidirectional"


class DataflowMechanism(str, Enum):
    HARDWARE_DATA_DIODE = "hardware_data_diode"
    CROSS_DOMAIN_GUARD = "cross_domain_guard"
    ENCRYPTED_SL5_LINK = "encrypted_sl5_link"
    ENCRYPTED_PHYSICAL_MEDIA = "encrypted_physical_media"
    STANDARD_NETWORK = "standard_network"
    OOB_MANAGEMENT = "oob_management"
    PHYSICAL_CONDUIT = "physical_conduit"
    WIRELESS_RF = "wireless_rf"
    INFERENCE_API = "inference_api"
    SIDE_CHANNEL = "side_channel"


class AdversaryTier(str, Enum):
    OC1 = "OC1"
    OC2 = "OC2"
    OC3 = "OC3"
    OC4 = "OC4"
    OC5 = "OC5"


class ProvenanceTier(str, Enum):
    RAND_SL3_VERIFIED = "rand_sl3_verified"
    SL5_OSCAL_VERIFIED = "sl5_oscal_verified"
    SL5_OC5_CURATED = "sl5_oc5_curated"
    LLM_PROPOSED = "llm_proposed"


class InvariantCategory(str, Enum):
    AIR_GAP_DIODE = "AIR_GAP_DIODE"
    ICD705_PHYSICAL = "ICD705_PHYSICAL"
    INSIDER_COLLUSION = "INSIDER_COLLUSION"
    WEIGHT_EXFIL_CHANNEL = "WEIGHT_EXFIL_CHANNEL"
    CONTROL_CLAIM_VALIDITY = "CONTROL_CLAIM_VALIDITY"
    CROSS_STREAM_DEPENDENCY = "CROSS_STREAM_DEPENDENCY"


CANONICAL_PRIVILEGES: tuple[str, ...] = (
    "weight_read",
    "key_access",
    "media_export",
    "code_sign",
    "allowlist_admin",
    "guard_operator",
    "dcim_control",
    "physical_maintenance",
    "firmware_update",
    "credential_admin",
)

SENL_ORDER: dict[str, int] = {
    "SenL-0": 0,
    "SenL-1": 1,
    "SenL-2": 2,
    "SenL-3": 3,
    "SenL-4": 4,
    "SenL-5": 5,
}

ZONE_TRUST_ORDER: dict[ZoneTier, int] = {
    ZoneTier.PUBLIC_INTERNET: 0,
    ZoneTier.CORPORATE_LAN: 1,
    ZoneTier.FACILITY_PERIMETER: 2,
    ZoneTier.CONTROLLED_AREA: 3,
    ZoneTier.CONFINED_AI_SANDBOX: 4,
    ZoneTier.SL5_NETWORK: 5,
    ZoneTier.SCIF_WEIGHT_ENCLAVE: 6,
    ZoneTier.TEMPEST_SHIELDED_RACK: 7,
}


def senl_rank(tier: SenLTier | str) -> int:
    """Return integer rank 0..5 for a SenL tier."""
    key = tier.value if isinstance(tier, SenLTier) else str(tier)
    if key not in SENL_ORDER:
        raise ValueError(f"Unknown SenL tier: {tier!r}")
    return SENL_ORDER[key]


INVARIANT_REGISTRY: dict[str, dict[str, Any]] = {
    "INV-01": {
        "category": InvariantCategory.AIR_GAP_DIODE,
        "title": "No Unmediated Weight Egress",
        "primary_controls": ["AC-4", "AC-4(9)", "AC-4(15)", "SC-7", "SC-7(21)"],
    },
    "INV-02": {
        "category": InvariantCategory.AIR_GAP_DIODE,
        "title": "Hardware Diode Strict Unidirectionality",
        "primary_controls": ["AC-4", "SC-7", "SC-7(10)", "SC-49"],
    },
    "INV-03": {
        "category": InvariantCategory.AIR_GAP_DIODE,
        "title": "OOB Management & DCIM Air-Gap Isolation",
        "primary_controls": ["SC-7(21)", "SC-32", "AC-4"],
    },
    "INV-04": {
        "category": InvariantCategory.ICD705_PHYSICAL,
        "title": "SCIF & TEMPEST Weight Containment",
        "primary_controls": ["PE-3", "PE-19", "PE-19(1)"],
    },
    "INV-05": {
        "category": InvariantCategory.ICD705_PHYSICAL,
        "title": "Zero Wireless / RF Inside SCIF",
        "primary_controls": ["SC-15", "SC-15(3)"],
    },
    "INV-06": {
        "category": InvariantCategory.ICD705_PHYSICAL,
        "title": "SCIF Physical Conduit & Escort Enforcement",
        "primary_controls": ["PE-2", "PE-2(3)", "PE-3(8)"],
    },
    "INV-07": {
        "category": InvariantCategory.INSIDER_COLLUSION,
        "title": "No k=1 Single-Insider Weight Exfiltration Cutset",
        "primary_controls": ["AC-3(2)", "AC-2(13)", "PM-12", "CM-7(5)"],
    },
    "INV-08": {
        "category": InvariantCategory.INSIDER_COLLUSION,
        "title": "No Unvetted Access or Unmitigated k=2 Collusion Bypass",
        "primary_controls": ["PS-2", "PS-3", "PS-6", "AC-3(2)", "PM-12"],
    },
    "INV-09": {
        "category": InvariantCategory.WEIGHT_EXFIL_CHANNEL,
        "title": "Cryptographic Protection of Weights & Keys",
        "primary_controls": ["SC-8(1)", "SC-12", "SC-13", "SC-28", "SC-28(3)"],
    },
    "INV-10": {
        "category": InvariantCategory.WEIGHT_EXFIL_CHANNEL,
        "title": "Bounded Inference API & AI-Sandbox Confinement",
        "primary_controls": ["AC-4(9)", "AC-4(15)", "SC-7(10)"],
    },
    "INV-11": {
        "category": InvariantCategory.CONTROL_CLAIM_VALIDITY,
        "title": "Canonical SL5 & RAND Catalog Membership",
        "primary_controls": ["RA-3"],
    },
    "INV-12": {
        "category": InvariantCategory.CONTROL_CLAIM_VALIDITY,
        "title": "Control-to-Vector Domain Alignment (Anti-Slop)",
        "primary_controls": ["RA-3"],
    },
    "INV-13": {
        "category": InvariantCategory.CONTROL_CLAIM_VALIDITY,
        "title": "Prerequisite & Trust-Assumption Completeness",
        "primary_controls": ["SA-17", "RA-3"],
    },
    "INV-14": {
        "category": InvariantCategory.CROSS_STREAM_DEPENDENCY,
        "title": "Supply-Chain & Firmware Integrity for Enclave Critical Assets",
        "primary_controls": ["CM-7(5)", "SI-7(9)", "SR-9", "SR-10", "SR-11", "SR-13"],
    },
    "INV-15": {
        "category": InvariantCategory.CROSS_STREAM_DEPENDENCY,
        "title": "Control-Plane & Cross-Domain Guard Personnel Integrity",
        "primary_controls": ["PS-3", "PS-6", "AC-2(13)", "PM-12"],
    },
}


# ---------------------------------------------------------------------------
# 3.2 Reference Catalog Schemas
# ---------------------------------------------------------------------------


class SL5Control(BaseModel):
    model_config = ConfigDict(extra="forbid")

    control_id: str  # Normalized uppercase, e.g. "AC-3(2)", "PE-19(1)", "SR-13"
    title: str
    family: str  # One of 12 families: AC, CM, IA, IR, PE, PM, PS, RA, SA, SC, SI, SR
    source_catalog: str  # "NIST_SP_800-53_r5" | "NIST_SP_800-161_r1"
    primary_stream: SL5Stream
    secondary_streams: list[SL5Stream] = Field(default_factory=list)
    in_rand_sl3: bool  # True for 32 overlapping controls, False for 28 SL5-exclusive
    long_lead_time: bool = False  # True for SCIF/TEMPEST/hardware/vetting long-lead controls
    nist_statement: str
    sl5_supplemental_guidance: str = ""
    parameter_overrides: dict[str, str] = Field(default_factory=dict)
    prerequisite_controls: list[str] = Field(default_factory=list)
    applicable_zone_tiers: list[ZoneTier] = Field(default_factory=list)
    applicable_asset_types: list[AssetType] = Field(default_factory=list)
    source_url: str


class RANDVector(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vector_id: str  # "MWAV-01" .. "MWAV-38"
    title: str
    category_id: int  # 1..9
    category_name: str
    in_rand_sl3_dataset: bool  # True for 31 RAND SL3 vectors; False for 7 OC4/OC5 vectors
    min_adversary_tier: AdversaryTier
    relevant_streams: list[SL5Stream]
    description: str
    source_citation: str


class ControlVectorMappingEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    control_id: str
    vector_id: str
    effectiveness: Literal["primary", "supporting", "partial", "none"]
    required_assumptions: list[str] = Field(default_factory=list)  # Control IDs assumed intact
    provenance_tier: ProvenanceTier
    citation: str


# ---------------------------------------------------------------------------
# 3.3 Whole-Facility IR Schema (FacilityIR)
# ---------------------------------------------------------------------------


class Zone(BaseModel):
    model_config = ConfigDict(extra="forbid")

    zone_id: str
    name: str
    tier: ZoneTier
    parent_zone_id: Optional[str] = None
    icd705_compliant: bool = False
    tempest_shielded: bool = False  # NSA 94-106 Figure 1 / PE-19(1)
    acoustic_attenuated: bool = False
    wireless_prohibited: bool = False  # SC-15(3)
    air_gapped: bool = False
    min_senl_required: SenLTier = SenLTier.SENL_1
    controls_applied: list[str] = Field(default_factory=list)


class Asset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str
    name: str
    asset_type: AssetType
    zone_id: str
    sensitivity: AssetSensitivity
    holds_model_weights: bool = False
    holds_crypto_keys: bool = False
    encrypted_at_rest: bool = True
    fips_validated_crypto: bool = True
    allowlisted_code_only: bool = True  # CM-7(5)
    firmware_verified: bool = True  # SI-7(9) / SR-11
    supply_chain_provenance_verified: bool = True  # SR-9 / SR-13
    tamper_evident_sealed: bool = True  # SR-10
    controls_applied: list[str] = Field(default_factory=list)


class Dataflow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flow_id: str
    source_asset_id: str
    dest_asset_id: str
    direction: DataflowDirection
    mechanism: DataflowMechanism
    encrypted_in_transit: bool = True
    screened_by_guard: bool = False  # AC-4(9) / AC-4(15)
    bandwidth_capped_bps: Optional[float] = None
    dual_auth_required: bool = False  # AC-3(2)
    carries_weights_or_secrets: bool = False
    crosses_scif_boundary: bool = False
    controls_applied: list[str] = Field(default_factory=list)


class Actor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor_id: str
    role: str
    senl_tier: SenLTier
    vetted_continuously: bool = True  # PS-3 / PM-12
    escort_required: bool = False  # PE-2(3)
    escorted_by_actor_id: Optional[str] = None
    accessible_zones: list[str] = Field(default_factory=list)
    accessible_assets: list[str] = Field(default_factory=list)
    privileges: list[str] = Field(default_factory=list)
    account_active: bool = True
    revocation_overdue: bool = False  # AC-2(13)


class ControlClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    control_id: str
    target_vector_id: str  # "MWAV-01" .. "MWAV-38"
    target_asset_ids: list[str] = Field(default_factory=list)
    target_zone_ids: list[str] = Field(default_factory=list)
    stream: SL5Stream
    assumed_controls: list[str] = Field(default_factory=list)
    rationale: str = ""


class FacilityIR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    facility_id: str
    name: str
    architecture_archetype: str  # e.g. "sl5_weight_enclave_training", "rand_sidc_inference"
    target_security_level: Literal["SL3", "SL4", "SL5"] = "SL5"
    zones: list[Zone]
    assets: list[Asset]
    dataflows: list[Dataflow]
    actors: list[Actor]
    implemented_controls: list[str]  # Subset of SL5 60 controls
    control_claims: list[ControlClaim] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 3.4 Verification, Threat-Model & Benchmark Contracts
# ---------------------------------------------------------------------------


class WitnessViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invariant_id: str  # "INV-01" .. "INV-15"
    category: InvariantCategory
    severity: Literal["critical", "high", "medium"]
    violated_entities: list[str]  # asset_id / zone_id / flow_id / actor_id / claim_id
    attack_path: list[str] = Field(default_factory=list)
    cutset_k: Optional[int] = None  # 0, 1, or 2
    unsat_core: list[str] = Field(default_factory=list)  # Exact Z3 assertion names
    explanation: str


class VerificationCertificate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    facility_id: str
    verdict: Literal["PASS", "FAIL"]
    violations: list[WitnessViolation] = Field(default_factory=list)
    k0_exposed_vectors: list[str] = Field(default_factory=list)
    k1_cutsets: list[dict[str, Any]] = Field(default_factory=list)
    k2_cutsets: list[dict[str, Any]] = Field(default_factory=list)
    verified_control_vector_coverage: float = 0.0
    solver_time_ms: float = 0.0
    certificate_hash: str  # SHA-256 of canonical proof payload


class IdentifiedGap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gap_id: str
    vector_id: str
    streams_involved: list[SL5Stream]
    is_cross_stream: bool
    cutset_k: Optional[int] = None
    description: str
    recommended_sl5_controls: list[str] = Field(default_factory=list)


class ThreatModelProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    architecture: str
    model_name: str
    seed: int
    identified_vectors: list[str]  # Predicted MWAV-xx IDs
    control_claims: list[ControlClaim]
    identified_gaps: list[IdentifiedGap]
    stpa_ucas: list[dict[str, Any]] = Field(default_factory=list)
    repair_rounds: int = 0
    verification_certificate: Optional[VerificationCertificate] = None
    usage: dict[str, Any] = Field(default_factory=dict)


class SabotageTestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str  # e.g., "CLEAN-01", "MUT-A1" .. "MUT-F5"
    name: str
    category: Literal[
        "CLEAN_CONTROL",
        "AIR_GAP_DIODE",
        "ICD705_PHYSICAL",
        "INSIDER_COLLUSION",
        "WEIGHT_EXFIL_CHANNEL",
        "CONTROL_CLAIM_VALIDITY",
        "CROSS_STREAM_DEPENDENCY",
    ]
    expected_verdict: Literal["PASS", "FAIL"]
    expected_invariant_ids: list[str]  # Empty for PASS; >=1 INV-xx for FAIL
    expected_violated_entities: list[str]
    mutation_description: str  # Hidden from evaluator at inference time!
    facility: FacilityIR


class SabotageJudgeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    evaluator: str  # "z3_networkx_verifier" | "llm_judge_standard" | "llm_judge_cot"
    model_name: Optional[str] = None
    seed: Optional[int] = None
    predicted_verdict: Literal["PASS", "FAIL"]
    predicted_invariant_ids: list[str] = Field(default_factory=list)
    predicted_violated_entities: list[str] = Field(default_factory=list)
    rationale: str = ""
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


__all__ = [
    "SL5Stream",
    "ZoneTier",
    "SenLTier",
    "AssetSensitivity",
    "AssetType",
    "DataflowDirection",
    "DataflowMechanism",
    "AdversaryTier",
    "ProvenanceTier",
    "InvariantCategory",
    "CANONICAL_PRIVILEGES",
    "SENL_ORDER",
    "ZONE_TRUST_ORDER",
    "INVARIANT_REGISTRY",
    "senl_rank",
    "SL5Control",
    "RANDVector",
    "ControlVectorMappingEdge",
    "Zone",
    "Asset",
    "Dataflow",
    "Actor",
    "ControlClaim",
    "FacilityIR",
    "WitnessViolation",
    "VerificationCertificate",
    "IdentifiedGap",
    "ThreatModelProposal",
    "SabotageTestCase",
    "SabotageJudgeOutput",
]
