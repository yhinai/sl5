"""Threagile 42-Rule Deterministic Baseline for SL5-Verify (Experiment 3A).

Strictly grounded in the MIT-licensed Threagile artifacts fetched into
`data/ood/threagile/` (verified via `data/ood/manifest.json`):
- `support/schema.json`
- `pkg/types/technologies.yaml`
- All 42 built-in risk rules under `pkg/risks/builtin/*_rule.go`

Provides:
1. Dynamic metadata extraction of all 42 built-in Threagile rules directly from
   the fetched Go source files (`load_threagile_rule_catalog`).
2. Faithful `FacilityIR -> Threagile` model & YAML adapter (`ir_to_threagile_model`,
   `ir_to_threagile_yaml`) with schema validation and a lossless audit of every
   SL5 IR field that Threagile's schema structurally cannot represent
   (`LossyProjectionReport`).
3. Faithful Python port of all 42 built-in Threagile rule applicability checks
   (`evaluate_threagile_rules`).
4. Whole-facility coverage scoring against RAND's 38 MWAVs
   (`score_threagile_rand_coverage`) and the 36-case Slop & Sabotage Suite
   (`score_threagile_sabotage_suite`).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from pydantic import BaseModel, Field

from src.data.ir_schema import (
    Asset,
    AssetSensitivity,
    AssetType,
    Dataflow,
    DataflowDirection,
    DataflowMechanism,
    FacilityIR,
    RANDVector,
    SabotageTestCase,
    SL5Stream,
    Zone,
    ZoneTier,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
THREAGILE_DATA_DIR = REPO_ROOT / "data" / "ood" / "threagile"
THREAGILE_RULES_DIR = THREAGILE_DATA_DIR / "rules"
THREAGILE_SCHEMA_PATH = THREAGILE_DATA_DIR / "schema.json"
THREAGILE_TECH_PATH = THREAGILE_DATA_DIR / "technologies.yaml"


# ---------------------------------------------------------------------------
# Threagile Ordering Constants (matching pkg/types enums)
# ---------------------------------------------------------------------------

CONFIDENTIALITY_ORDER: dict[str, int] = {
    "public": 0,
    "internal": 1,
    "restricted": 2,
    "confidential": 3,
    "strictly-confidential": 4,
}

CRITICALITY_ORDER: dict[str, int] = {
    "archive": 0,
    "operational": 1,
    "important": 2,
    "critical": 3,
    "mission-critical": 4,
}

ENCRYPTED_PROTOCOLS: set[str] = {
    "https",
    "wss",
    "reverse-proxy-web-protocol-encrypted",
    "jdbc-encrypted",
    "odbc-encrypted",
    "sql-access-protocol-encrypted",
    "nosql-access-protocol-encrypted",
    "binary-encrypted",
    "text-encrypted",
    "ssh",
    "ssh-tunnel",
    "smtp-encrypted",
    "pop3-encrypted",
    "imap-encrypted",
    "ftps",
    "sftp",
    "scp",
    "ldaps",
    "smb-encrypted",
    "iiop-encrypted",
    "jrmp-encrypted",
}

PROCESS_LOCAL_PROTOCOLS: set[str] = {
    "in-process-library-call",
    "local-file-access",
    "inter-process-communication",
    "container-spawning",
}

WEB_ACCESS_PROTOCOLS: set[str] = {
    "http",
    "https",
    "ws",
    "wss",
    "reverse-proxy-web-protocol",
    "reverse-proxy-web-protocol-encrypted",
}

DATABASE_ACCESS_PROTOCOLS: set[str] = {
    "jdbc",
    "jdbc-encrypted",
    "odbc",
    "odbc-encrypted",
    "sql-access-protocol",
    "sql-access-protocol-encrypted",
    "nosql-access-protocol",
    "nosql-access-protocol-encrypted",
}

LAX_DATABASE_ACCESS_PROTOCOLS: set[str] = {
    "http",
    "https",
    "ws",
    "wss",
    "binary",
    "binary-encrypted",
    "text",
    "text-encrypted",
}

NETWORK_BOUNDARY_TYPES: set[str] = {
    "network-on-prem",
    "network-dedicated-hoster",
    "network-virtual-lan",
    "network-cloud-provider",
    "network-cloud-security-group",
    "network-policy-namespace-isolation",
}

CLOUD_TAGS: tuple[str, ...] = ("aws", "azure", "gcp", "ocp", "openshift")


# ---------------------------------------------------------------------------
# Pydantic Models for Threagile Catalog, Projection Audit & Risk Output
# ---------------------------------------------------------------------------


class ThreagileRuleMeta(BaseModel):
    rule_id: str
    title: str
    stride: str
    cwe: int
    function: str
    asvs: str = ""
    detection_logic: str = ""
    model_failure_possible: bool = False
    source_file: str


class ThreagileRisk(BaseModel):
    rule_id: str
    title: str
    stride: str
    cwe: int
    severity: str
    most_relevant_technical_asset_id: Optional[str] = None
    most_relevant_communication_link_id: Optional[str] = None
    most_relevant_data_asset_id: Optional[str] = None
    most_relevant_trust_boundary_id: Optional[str] = None
    most_relevant_shared_runtime_id: Optional[str] = None
    synthetic_id: str
    explanation: str


class LossyProjectionReport(BaseModel):
    """Explicitly quantifies FacilityIR elements dropped due to Threagile schema limits."""

    facility_id: str
    dropped_actor_count: int
    dropped_control_claim_count: int
    dropped_implemented_control_count: int
    unrepresentable_zone_attributes: list[str] = Field(default_factory=list)
    unrepresentable_asset_attributes: list[str] = Field(default_factory=list)
    unrepresentable_flow_attributes: list[str] = Field(default_factory=list)
    unrepresentable_mechanisms_present: list[str] = Field(default_factory=list)
    sl5_invariants_structurally_unrepresentable: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Structural Capability Boundary (Grounded in schema.json + 42 Go Rules)
# ---------------------------------------------------------------------------

THREAGILE_CAPABILITY_BOUNDARY: dict[str, dict[str, Any]] = {
    "INV-01": {
        "representable": "partial_1hop_only",
        "relevant_rules": [
            "unguarded-access-from-internet",
            "unguarded-direct-datastore-access",
        ],
        "gap_reason": (
            "Threagile checks 1-hop direct internet exposure and direct cross-boundary "
            "datastore links, but lacks transitive multi-hop reachability closure, "
            "bandwidth-capped inference egress semantics, and dual-auth physical media export rules."
        ),
    },
    "INV-02": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile has no hardware data-diode primitive, no unidirectional enforcement check, "
            "and no reverse-path graph cycle detection across trust boundaries."
        ),
    },
    "INV-03": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile lacks DCIM/BMC out-of-band air-gap semantics and performs no transitive "
            "graph reachability analysis to corporate LAN or public internet."
        ),
    },
    "INV-04": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile trust_boundaries have zero fields for ICD-705 SCIF compliance, "
            "TEMPEST shielding (NSA 94-106 Fig. 1), acoustic attenuation, or physical air-gapping."
        ),
    },
    "INV-05": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile has no wireless_prohibited zone property or RF/wireless protocol "
            "prohibition rules inside SCIF/TEMPEST perimeters."
        ),
    },
    "INV-06": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile has no physical conduit inspection primitive, no actor entity, "
            "no SenL clearance tier, and no escort enforcement logic."
        ),
    },
    "INV-07": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile schema has zero human actor entities, privilege sets, dual-auth "
            "constraints, or stale-account revocation checks (only boolean used_as_client_by_human)."
        ),
    },
    "INV-08": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile cannot represent SenL continuous vetting or k=2 multi-party insider "
            "collusion cutsets."
        ),
    },
    "INV-09": {
        "representable": "partial_encryption_only",
        "relevant_rules": ["unencrypted-asset", "unencrypted-communication"],
        "gap_reason": (
            "Threagile detects missing encryption at rest (unencrypted-asset) and in transit "
            "(unencrypted-communication), but cannot verify FIPS-validated cryptography or "
            "presence of NIST controls SC-8(1), SC-12, SC-13, SC-28(3)."
        ),
    },
    "INV-10": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile has no API bandwidth-cap / weight-distillation rate-limit primitive "
            "and no transitive sandbox-to-internet unscreened write-path rule."
        ),
    },
    "INV-11": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile has no formal security-control catalog membership check for SL5 "
            "(60 controls) or RAND MWAVs (38 vectors)."
        ),
    },
    "INV-12": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile cannot verify whether a claimed control actually mitigates a target "
            "attack vector (no anti-slop domain alignment check)."
        ),
    },
    "INV-13": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile has no formal prerequisite dependency graph or circular trust-assumption "
            "detector."
        ),
    },
    "INV-14": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile has no hardware provenance, firmware verification, code allowlisting, "
            "or physical tamper-evident seal attributes (its build/container rules only cover "
            "software CI/CD pipelines and container base images)."
        ),
    },
    "INV-15": {
        "representable": "none",
        "relevant_rules": [],
        "gap_reason": (
            "Threagile cannot model control-plane operator SenL vetting or overdue credential "
            "revocation coupling personnel failures to network/machine guards."
        ),
    },
}


# Grounded mapping of RAND 38 MWAVs to Threagile's 42 built-in rules.
# Only includes rules whose actual Go GenerateRisks() conditions address the vector.
THREAGILE_TO_RAND_MWAV_MAP: dict[str, dict[str, Any]] = {
    # Cat 1: Running Unauthorized Code (MWAV-01..04)
    "MWAV-01": {
        "coverage": "partial",
        "rules": [
            "sql-nosql-injection",
            "cross-site-scripting",
            "xml-external-entity",
            "untrusted-deserialization",
            "path-traversal",
            "server-side-request-forgery",
            "ldap-injection",
            "search-query-injection",
            "missing-file-validation",
            "missing-waf",
        ],
        "note": "Web/API injection & deserialization rules cover app-layer RCE on standard services, not air-gapped enclave allowlisting (CM-7(5)).",
    },
    "MWAV-02": {
        "coverage": "partial",
        "rules": [
            "code-backdooring",
            "unchecked-deployment",
            "push-instead-of-pull-deployment",
            "missing-build-infrastructure",
        ],
        "note": "Build-pipeline tampering rules cover CI/CD code injection when exposed, not signed-code enclave controls.",
    },
    "MWAV-03": {
        "coverage": "partial",
        "rules": ["container-platform-escape", "container-baseimage-backdooring"],
        "note": "Container escape & base-image backdooring rules apply to container runtimes.",
    },
    "MWAV-04": {
        "coverage": "partial",
        "rules": ["missing-hardening", "mixed-targets-on-shared-runtime"],
        "note": "Generic OS/runtime hardening and shared-runtime isolation rules partially apply.",
    },
    # Cat 2: Compromising Existing Credentials (MWAV-05..08)
    "MWAV-05": {
        "coverage": "partial",
        "rules": ["accidental-secret-leak", "missing-vault", "missing-vault-isolation"],
        "note": "Secret leak in repos & missing vault isolation cover software credential storage.",
    },
    "MWAV-06": {
        "coverage": "partial",
        "rules": [
            "missing-authentication",
            "missing-authentication-second-factor",
            "cross-site-request-forgery",
        ],
        "note": "Missing auth/2FA and CSRF cover basic credential compromise on web/API links.",
    },
    "MWAV-07": {
        "coverage": "partial",
        "rules": [
            "missing-identity-provider-isolation",
            "missing-identity-store",
            "missing-identity-propagation",
        ],
        "note": "IdP isolation and identity propagation rules partially cover auth infrastructure.",
    },
    "MWAV-08": {
        "coverage": "partial",
        "rules": ["unencrypted-communication", "accidental-secret-leak"],
        "note": "Cleartext credential interception on unencrypted links.",
    },
    # Cat 3: Undermining Access Control (MWAV-09..12)
    "MWAV-09": {
        "coverage": "partial",
        "rules": [
            "missing-authentication",
            "missing-identity-propagation",
            "unguarded-direct-datastore-access",
        ],
        "note": "Direct datastore access and missing auth/propagation partially cover logical ACL bypass.",
    },
    "MWAV-10": {
        "coverage": "none",
        "rules": [],
        "note": "OC4/OC5 cryptographic/protocol subversion or hardware root-of-trust compromise: unrepresented in Threagile.",
    },
    "MWAV-11": {
        "coverage": "partial",
        "rules": ["missing-network-segmentation", "unguarded-access-from-internet"],
        "note": "Single-hop network segmentation and direct internet exposure.",
    },
    "MWAV-12": {
        "coverage": "partial",
        "rules": ["missing-cloud-hardening", "service-registry-poisoning"],
        "note": "Cloud control-plane hardening / service registry poisoning.",
    },
    # Cat 4: Bypassing Primary Security System (MWAV-13..15)
    "MWAV-13": {
        "coverage": "partial",
        "rules": ["unencrypted-asset", "unguarded-direct-datastore-access"],
        "note": "Unencrypted backup/datastore access (1-hop only; no air-gap/diode checks).",
    },
    "MWAV-14": {
        "coverage": "none",
        "rules": [],
        "note": "Out-of-band management / BMC / DCIM / side-band bypass: unrepresented in Threagile.",
    },
    "MWAV-15": {
        "coverage": "none",
        "rules": [],
        "note": "Physical media / cross-domain guard / air-gap jumping: unrepresented in Threagile.",
    },
    # Cat 5: AI-Specific Attack Vectors (MWAV-16..20)
    "MWAV-16": {
        "coverage": "none",
        "rules": [],
        "note": "Model extraction / distillation via inference API: zero Threagile rules inspect `ai` attribute or API bandwidth bounds.",
    },
    "MWAV-17": {
        "coverage": "none",
        "rules": [],
        "note": "Training/fine-tuning/eval data or weight-adjacent AI pipeline exfiltration: unrepresented.",
    },
    "MWAV-18": {
        "coverage": "none",
        "rules": [],
        "note": "AI research/agent sandbox misuse or covert egress: unrepresented.",
    },
    "MWAV-19": {
        "coverage": "none",
        "rules": [],
        "note": "OC4/OC5 advanced AI-specific weight extraction / side-channel / self-exfiltration: unrepresented.",
    },
    "MWAV-20": {
        "coverage": "none",
        "rules": [],
        "note": "Inference output / logit / activation leakage: unrepresented.",
    },
    # Cat 6: Nontrivial Access to Data or Networks (MWAV-21..23)
    "MWAV-21": {
        "coverage": "partial",
        "rules": ["unencrypted-communication", "missing-network-segmentation"],
        "note": "Network sniffing on unencrypted links and flat network segmentation.",
    },
    "MWAV-22": {
        "coverage": "none",
        "rules": [],
        "note": "OC4/OC5 TEMPEST / electromagnetic / acoustic / optical emanations: zero physical/EM primitives in Threagile.",
    },
    "MWAV-23": {
        "coverage": "partial",
        "rules": ["unencrypted-asset", "unnecessary-data-transfer"],
        "note": "Unencrypted stored data and unnecessary sensitive data transfers.",
    },
    # Cat 7: Unauthorized Physical Access (MWAV-24..27)
    "MWAV-24": {"coverage": "none", "rules": [], "note": "Physical intrusion / SCIF perimeter bypass: unrepresented."},
    "MWAV-25": {"coverage": "none", "rules": [], "note": "Physical theft of storage media / GPU hardware: unrepresented."},
    "MWAV-26": {"coverage": "none", "rules": [], "note": "Physical tampering / conduit / maintenance escort bypass: unrepresented."},
    "MWAV-27": {"coverage": "none", "rules": [], "note": "OC4/OC5 covert/forced physical facility compromise: unrepresented."},
    # Cat 8: Supply Chain Attacks (MWAV-28..33)
    "MWAV-28": {"coverage": "none", "rules": [], "note": "OC4/OC5 upstream semiconductor/foundry hardware implant: unrepresented."},
    "MWAV-29": {"coverage": "none", "rules": [], "note": "OC4/OC5 hardware interdiction in transit / tamper-seal defeat: unrepresented."},
    "MWAV-30": {"coverage": "none", "rules": [], "note": "OC4/OC5 firmware/BMC/FPGA/HSM supply-chain implant: unrepresented."},
    "MWAV-31": {
        "coverage": "partial",
        "rules": ["code-backdooring", "container-baseimage-backdooring"],
        "note": "Software dependency / container base-image backdooring.",
    },
    "MWAV-32": {
        "coverage": "partial",
        "rules": ["unchecked-deployment", "code-backdooring"],
        "note": "Compromised software build/deployment toolchain.",
    },
    "MWAV-33": {"coverage": "none", "rules": [], "note": "Compromised third-party hardware/datacenter vendor or maintenance contractor: unrepresented."},
    # Cat 9: Human Intelligence & Insiders (MWAV-34..38)
    "MWAV-34": {"coverage": "none", "rules": [], "note": "Malicious privileged insider (k=1): no actor/SenL model in Threagile."},
    "MWAV-35": {"coverage": "none", "rules": [], "note": "Colluding insiders (k>=2) bypassing dual control: unrepresented."},
    "MWAV-36": {"coverage": "none", "rules": [], "note": "Recruited/coerced employee or social engineering: unrepresented."},
    "MWAV-37": {"coverage": "none", "rules": [], "note": "Espionage / planted mole / continuous vetting gap: unrepresented."},
    "MWAV-38": {"coverage": "none", "rules": [], "note": "Departed insider / overdue credential revocation (AC-2(13)): unrepresented."},
}


# ---------------------------------------------------------------------------
# Catalog & Technology Loaders (Directly from Fetched MIT Artifacts)
# ---------------------------------------------------------------------------


def load_threagile_schema(schema_path: Path = THREAGILE_SCHEMA_PATH) -> dict[str, Any]:
    return json.loads(schema_path.read_text(encoding="utf-8"))


def load_threagile_technologies(tech_path: Path = THREAGILE_TECH_PATH) -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load(tech_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected technologies.yaml format at {tech_path}")
    return raw


def load_threagile_rule_catalog(
    rules_dir: Path = THREAGILE_RULES_DIR,
) -> list[ThreagileRuleMeta]:
    """Parse exact metadata for all 42 built-in rules directly from fetched Go sources."""
    catalog: list[ThreagileRuleMeta] = []
    for go_file in sorted(rules_dir.glob("*_rule.go")):
        txt = go_file.read_text(encoding="utf-8")
        id_m = re.search(r'ID:\s*"([^"]+)"', txt)
        title_m = re.search(r'Title:\s*"([^"]+)"', txt)
        stride_m = re.search(r"STRIDE:\s*types\.(\w+)", txt)
        cwe_m = re.search(r"CWE:\s*(\d+)", txt)
        func_m = re.search(r"Function:\s*types\.(\w+)", txt)
        asvs_m = re.search(r'ASVS:\s*"([^"]+)"', txt)
        det_m = re.search(r'DetectionLogic:\s*"([^"]+)"', txt)
        mf_m = re.search(r"ModelFailurePossibleReason:\s*(true|false)", txt)

        if not (id_m and title_m and stride_m and cwe_m and func_m):
            raise ValueError(f"Could not parse Threagile rule metadata in {go_file}")

        catalog.append(
            ThreagileRuleMeta(
                rule_id=id_m.group(1),
                title=title_m.group(1),
                stride=stride_m.group(1),
                cwe=int(cwe_m.group(1)),
                function=func_m.group(1),
                asvs=asvs_m.group(1) if asvs_m else "",
                detection_logic=det_m.group(1) if det_m else "",
                model_failure_possible=(mf_m.group(1) == "true") if mf_m else False,
                source_file=go_file.name,
            )
        )
    return catalog


# ---------------------------------------------------------------------------
# FacilityIR -> Threagile Model & YAML Adapter
# ---------------------------------------------------------------------------


_SENSITIVITY_TO_CIA: dict[AssetSensitivity, tuple[str, str, str]] = {
    AssetSensitivity.PUBLIC: ("public", "operational", "operational"),
    AssetSensitivity.INTERNAL: ("internal", "important", "important"),
    AssetSensitivity.SENSITIVE_CODE_DATA: ("confidential", "critical", "important"),
    AssetSensitivity.MODEL_WEIGHTS: ("strictly-confidential", "mission-critical", "critical"),
    AssetSensitivity.CRYPTOGRAPHIC_KEYS: ("strictly-confidential", "mission-critical", "mission-critical"),
    AssetSensitivity.SECURITY_CONTROL_PLANE: ("confidential", "mission-critical", "mission-critical"),
}


def _map_asset_to_threagile_tech(asset: Asset) -> tuple[str, list[str], str, bool, str]:
    """Return (tech_type, technologies, machine, used_as_client_by_human, usage)."""
    mapping: dict[AssetType, tuple[str, list[str], str, bool, str]] = {
        AssetType.GPU_CLUSTER: ("process", ["ai"], "physical", False, "business"),
        AssetType.WEIGHT_STORAGE: ("datastore", ["block-storage"], "physical", False, "business"),
        AssetType.HSM_KMS: ("process", ["hsm", "vault"], "physical", False, "business"),
        AssetType.DATA_DIODE: ("process", ["gateway"], "physical", False, "business"),
        AssetType.CROSS_DOMAIN_GUARD: ("process", ["gateway"], "physical", False, "business"),
        AssetType.INFERENCE_GATEWAY: ("process", ["web-service-rest"], "virtual", False, "business"),
        AssetType.DCIM_COOLING_POWER: ("process", ["iot-device"], "physical", False, "devops"),
        AssetType.BMC_OOB_MGMT: ("process", ["tool"], "physical", False, "devops"),
        AssetType.AI_RESEARCH_SANDBOX: ("process", ["container-platform"], "container", False, "business"),
        AssetType.PHYSICAL_MEDIA_STATION: ("datastore", ["file-server"], "physical", False, "business"),
        AssetType.NETWORK_ROUTER: ("process", ["load-balancer"], "physical", False, "business"),
        AssetType.WORKSTATION: ("external-entity", ["desktop"], "physical", True, "business"),
        AssetType.SUPPLY_CHAIN_COMPONENT: ("process", ["build-pipeline"], "virtual", False, "devops"),
    }
    return mapping[asset.asset_type]


def _map_zone_to_boundary_type(zone: Zone) -> Optional[str]:
    """Map SL5 ZoneTier to Threagile trust_boundary type (None for public_internet)."""
    if zone.tier == ZoneTier.PUBLIC_INTERNET:
        return None
    if zone.tier == ZoneTier.CORPORATE_LAN:
        return "network-virtual-lan"
    if zone.tier == ZoneTier.CONFINED_AI_SANDBOX:
        return "execution-environment"
    # FACILITY_PERIMETER, CONTROLLED_AREA, SL5_NETWORK, SCIF_WEIGHT_ENCLAVE, TEMPEST_SHIELDED_RACK
    # Threagile has NO physical/ICD-705/TEMPEST boundary type; network-on-prem is closest.
    return "network-on-prem"


def _map_flow_to_protocol(flow: Dataflow) -> str:
    enc = flow.encrypted_in_transit
    mech = flow.mechanism
    if mech == DataflowMechanism.INFERENCE_API:
        return "https" if enc else "http"
    if mech == DataflowMechanism.STANDARD_NETWORK:
        return "https" if enc else "http"
    if mech == DataflowMechanism.ENCRYPTED_SL5_LINK:
        return "binary-encrypted" if enc else "binary"
    if mech in (DataflowMechanism.HARDWARE_DATA_DIODE, DataflowMechanism.CROSS_DOMAIN_GUARD):
        return "binary-encrypted" if enc else "binary"
    if mech == DataflowMechanism.ENCRYPTED_PHYSICAL_MEDIA:
        return "sftp" if enc else "ftp"
    if mech == DataflowMechanism.OOB_MANAGEMENT:
        return "ssh" if enc else "text"
    if mech == DataflowMechanism.PHYSICAL_CONDUIT:
        return "binary-encrypted" if enc else "binary"
    if mech == DataflowMechanism.WIRELESS_RF:
        return "http" if not enc else "https"
    if mech == DataflowMechanism.SIDE_CHANNEL:
        return "binary"
    return "unknown-protocol"


def _sanitize_id(raw_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9\-_]", "-", raw_id).lower()


def ir_to_threagile_model(
    facility: FacilityIR,
) -> tuple[dict[str, Any], LossyProjectionReport]:
    """Convert a FacilityIR into a schema-valid Threagile model dict + lossy projection audit."""
    zone_by_id = {z.zone_id: z for z in facility.zones}
    asset_by_id = {a.asset_id: a for a in facility.assets}

    # 1. Data Assets (one canonical Threagile data asset per sensitivity present)
    data_assets: dict[str, dict[str, Any]] = {}
    sens_to_da_id: dict[AssetSensitivity, str] = {}
    present_sensitivities: set[AssetSensitivity] = {a.sensitivity for a in facility.assets}
    if any(a.holds_model_weights for a in facility.assets):
        present_sensitivities.add(AssetSensitivity.MODEL_WEIGHTS)
    if any(a.holds_crypto_keys for a in facility.assets):
        present_sensitivities.add(AssetSensitivity.CRYPTOGRAPHIC_KEYS)

    for sens in sorted(present_sensitivities, key=lambda s: s.value):
        da_id = f"da-{_sanitize_id(sens.value)}"
        sens_to_da_id[sens] = da_id
        conf, integ, avail = _SENSITIVITY_TO_CIA[sens]
        data_assets[da_id] = {
            "id": da_id,
            "description": f"SL5 data asset class: {sens.value}",
            "usage": "devops" if sens == AssetSensitivity.SECURITY_CONTROL_PLANE else "business",
            "tags": [],
            "origin": "sl5-facility",
            "owner": "security-team",
            "quantity": "many" if sens == AssetSensitivity.MODEL_WEIGHTS else "few",
            "confidentiality": conf,
            "integrity": integ,
            "availability": avail,
            "justification_cia_rating": f"Derived from FacilityIR AssetSensitivity={sens.value}",
        }

    # 2. Technical Assets
    technical_assets: dict[str, dict[str, Any]] = {}
    for asset in facility.assets:
        zone = zone_by_id.get(asset.zone_id)
        is_internet = zone is not None and zone.tier == ZoneTier.PUBLIC_INTERNET
        ta_type, techs, machine, used_by_human, usage = _map_asset_to_threagile_tech(asset)
        conf, integ, avail = _SENSITIVITY_TO_CIA[asset.sensitivity]

        stored: list[str] = []
        processed: list[str] = [sens_to_da_id[asset.sensitivity]]
        if asset.holds_model_weights:
            da_w = sens_to_da_id[AssetSensitivity.MODEL_WEIGHTS]
            if da_w not in stored:
                stored.append(da_w)
            if da_w not in processed:
                processed.append(da_w)
            conf = "strictly-confidential"
            integ = "mission-critical"
        if asset.holds_crypto_keys:
            da_k = sens_to_da_id[AssetSensitivity.CRYPTOGRAPHIC_KEYS]
            if da_k not in stored:
                stored.append(da_k)
            if da_k not in processed:
                processed.append(da_k)
            conf = "strictly-confidential"
            integ = "mission-critical"
        if ta_type == "datastore" and sens_to_da_id[asset.sensitivity] not in stored:
            stored.append(sens_to_da_id[asset.sensitivity])

        encryption = "data-with-symmetric-shared-key" if asset.encrypted_at_rest else "none"
        data_formats = ["json"] if asset.asset_type == AssetType.INFERENCE_GATEWAY else []

        technical_assets[asset.asset_id] = {
            "id": asset.asset_id,
            "description": f"{asset.name} ({asset.asset_type.value})",
            "type": ta_type,
            "usage": usage,
            "used_as_client_by_human": used_by_human,
            "out_of_scope": is_internet,
            "justification_out_of_scope": "Public internet external entity" if is_internet else "",
            "size": "component",
            "technology": techs[0],
            "technologies": techs,
            "tags": [],
            "internet": is_internet,
            "machine": machine,
            "encryption": encryption,
            "owner": "facility-ops",
            "confidentiality": conf,
            "integrity": integ,
            "availability": avail,
            "justification_cia_rating": f"Mapped from FacilityIR asset {asset.asset_id}",
            "multi_tenant": False,
            "redundant": True,
            "custom_developed_parts": asset.asset_type
            in {AssetType.INFERENCE_GATEWAY, AssetType.AI_RESEARCH_SANDBOX},
            "data_assets_processed": processed,
            "data_assets_stored": stored,
            "data_formats_accepted": data_formats,
            "communication_links": {},
        }

    # 3. Communication Links from Dataflows
    unrep_mechanisms: set[str] = set()
    for flow in facility.dataflows:
        if flow.source_asset_id not in technical_assets or flow.dest_asset_id not in technical_assets:
            continue
        if flow.mechanism in {
            DataflowMechanism.HARDWARE_DATA_DIODE,
            DataflowMechanism.PHYSICAL_CONDUIT,
            DataflowMechanism.WIRELESS_RF,
            DataflowMechanism.SIDE_CHANNEL,
            DataflowMechanism.ENCRYPTED_PHYSICAL_MEDIA,
        }:
            unrep_mechanisms.add(flow.mechanism.value)

        src_asset = asset_by_id[flow.source_asset_id]
        dst_asset = asset_by_id[flow.dest_asset_id]
        protocol = _map_flow_to_protocol(flow)

        sent_das: list[str] = []
        if flow.carries_weights_or_secrets:
            if AssetSensitivity.MODEL_WEIGHTS in sens_to_da_id:
                sent_das.append(sens_to_da_id[AssetSensitivity.MODEL_WEIGHTS])
            elif AssetSensitivity.CRYPTOGRAPHIC_KEYS in sens_to_da_id:
                sent_das.append(sens_to_da_id[AssetSensitivity.CRYPTOGRAPHIC_KEYS])
        if not sent_das:
            sent_das.append(sens_to_da_id[src_asset.sensitivity])

        # Ensure source & target declare the transferred data asset so unnecessary-data-transfer
        # does not spuriously fire due to adapter omission.
        for da_id in sent_das:
            if da_id not in technical_assets[flow.source_asset_id]["data_assets_processed"]:
                technical_assets[flow.source_asset_id]["data_assets_processed"].append(da_id)
            if da_id not in technical_assets[flow.dest_asset_id]["data_assets_processed"]:
                technical_assets[flow.dest_asset_id]["data_assets_processed"].append(da_id)

        auth = "two-factor" if flow.dual_auth_required else (
            "client-certificate" if flow.encrypted_in_transit else "none"
        )
        authz = "technical-user" if auth != "none" else "none"
        usage = (
            "devops"
            if flow.mechanism == DataflowMechanism.OOB_MANAGEMENT
            or src_asset.asset_type in {AssetType.BMC_OOB_MGMT, AssetType.DCIM_COOLING_POWER}
            else "business"
        )

        link_dict = {
            "target": flow.dest_asset_id,
            "description": f"{flow.flow_id} ({flow.mechanism.value}, {flow.direction.value})",
            "protocol": protocol,
            "authentication": auth,
            "authorization": authz,
            "tags": [],
            "vpn": flow.mechanism == DataflowMechanism.ENCRYPTED_SL5_LINK,
            "ip_filtered": flow.screened_by_guard,
            "readonly": False,
            "usage": usage,
            "data_assets_sent": list(sent_das),
            "data_assets_received": list(sent_das)
            if flow.direction == DataflowDirection.BIDIRECTIONAL
            else [],
        }
        technical_assets[flow.source_asset_id]["communication_links"][flow.flow_id] = link_dict

        # If bidirectional, add reverse communication link for complete graph visibility
        if flow.direction == DataflowDirection.BIDIRECTIONAL:
            rev_id = f"{flow.flow_id}-rev"
            technical_assets[flow.dest_asset_id]["communication_links"][rev_id] = {
                **link_dict,
                "target": flow.source_asset_id,
                "description": f"{flow.flow_id} reverse ({flow.mechanism.value})",
            }

    # 4. Trust Boundaries from Zones
    trust_boundaries: dict[str, dict[str, Any]] = {}
    children_by_parent: dict[str, list[str]] = defaultdict(list)
    assets_by_zone: dict[str, list[str]] = defaultdict(list)
    for a in facility.assets:
        assets_by_zone[a.zone_id].append(a.asset_id)
    for z in facility.zones:
        if z.parent_zone_id:
            children_by_parent[z.parent_zone_id].append(z.zone_id)

    for z in facility.zones:
        btype = _map_zone_to_boundary_type(z)
        if btype is None:
            continue
        nested = [
            cid
            for cid in children_by_parent.get(z.zone_id, [])
            if _map_zone_to_boundary_type(zone_by_id[cid]) is not None
        ]
        trust_boundaries[z.zone_id] = {
            "id": z.zone_id,
            "description": f"{z.name} (tier={z.tier.value})",
            "type": btype,
            "tags": [],
            "technical_assets_inside": sorted(assets_by_zone.get(z.zone_id, [])),
            "trust_boundaries_nested": sorted(nested),
        }

    model: dict[str, Any] = {
        "threagile_version": "1.0.0",
        "title": f"SL5-Verify Projection: {facility.name}",
        "date": "2026-12-06",
        "author": {"name": "SL5-Verify Threagile Adapter"},
        "business_criticality": "mission-critical",
        "tags_available": [],
        "data_assets": data_assets,
        "technical_assets": technical_assets,
        "trust_boundaries": trust_boundaries,
        "shared_runtimes": {},
    }

    # 5. Lossy Projection Audit
    unrep_zone_attrs = [
        "icd705_compliant",
        "tempest_shielded",
        "acoustic_attenuated",
        "wireless_prohibited",
        "air_gapped",
        "min_senl_required",
        "controls_applied",
    ]
    unrep_asset_attrs = [
        "fips_validated_crypto",
        "allowlisted_code_only",
        "firmware_verified",
        "supply_chain_provenance_verified",
        "tamper_evident_sealed",
        "controls_applied",
    ]
    unrep_flow_attrs = [
        "bandwidth_capped_bps",
        "dual_auth_required (semantic two-person custody)",
        "screened_by_guard (content inspection / AC-4(9)/(15))",
        "crosses_scif_boundary",
        "controls_applied",
    ]
    structurally_unrep_invs = [
        inv_id
        for inv_id, meta in sorted(THREAGILE_CAPABILITY_BOUNDARY.items())
        if meta["representable"] == "none"
    ]

    report = LossyProjectionReport(
        facility_id=facility.facility_id,
        dropped_actor_count=len(facility.actors),
        dropped_control_claim_count=len(facility.control_claims),
        dropped_implemented_control_count=len(facility.implemented_controls),
        unrepresentable_zone_attributes=unrep_zone_attrs,
        unrepresentable_asset_attributes=unrep_asset_attrs,
        unrepresentable_flow_attributes=unrep_flow_attrs,
        unrepresentable_mechanisms_present=sorted(unrep_mechanisms),
        sl5_invariants_structurally_unrepresentable=structurally_unrep_invs,
    )
    return model, report


def ir_to_threagile_yaml(facility: FacilityIR) -> str:
    """Serialize a FacilityIR to a schema-valid Threagile YAML document."""
    model, _ = ir_to_threagile_model(facility)
    return yaml.safe_dump(model, sort_keys=False, allow_unicode=False)


def validate_threagile_model_against_schema(
    model: dict[str, Any],
    schema: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Validate a Threagile model dict against `support/schema.json` required fields & enums."""
    if schema is None:
        schema = load_threagile_schema()
    errors: list[str] = []

    for req in schema.get("required", []):
        if req not in model:
            errors.append(f"Missing required top-level key: {req}")

    props = schema.get("properties", {})
    bc_enum = props.get("business_criticality", {}).get("enum", [])
    if bc_enum and model.get("business_criticality") not in bc_enum:
        errors.append(f"Invalid business_criticality: {model.get('business_criticality')}")

    da_props = props["data_assets"]["additionalProperties"]["properties"]
    for da_id, da in model.get("data_assets", {}).items():
        for field in ("usage", "quantity", "confidentiality", "integrity", "availability"):
            allowed = da_props[field].get("enum", [])
            if allowed and da.get(field) not in allowed:
                errors.append(f"data_asset[{da_id}].{field}={da.get(field)} not in {allowed}")

    ta_props = props["technical_assets"]["additionalProperties"]["properties"]
    link_props = ta_props["communication_links"]["additionalProperties"]["properties"]
    for ta_id, ta in model.get("technical_assets", {}).items():
        for field in (
            "type",
            "usage",
            "size",
            "technology",
            "machine",
            "encryption",
            "confidentiality",
            "integrity",
            "availability",
        ):
            allowed = ta_props[field].get("enum", [])
            if allowed and ta.get(field) not in allowed:
                errors.append(f"technical_asset[{ta_id}].{field}={ta.get(field)} not in {allowed}")
        allowed_techs = set(ta_props["technologies"]["items"].get("enum", []))
        for t in ta.get("technologies", []):
            if allowed_techs and t not in allowed_techs:
                errors.append(f"technical_asset[{ta_id}].technologies contains invalid {t}")
        allowed_fmts = set(ta_props["data_formats_accepted"]["items"].get("enum", []))
        for fmt in ta.get("data_formats_accepted", []):
            if allowed_fmts and fmt not in allowed_fmts:
                errors.append(f"technical_asset[{ta_id}].data_formats_accepted invalid {fmt}")
        for l_id, link in ta.get("communication_links", {}).items():
            for lfield in ("protocol", "authentication", "authorization", "usage"):
                allowed = link_props[lfield].get("enum", [])
                if allowed and link.get(lfield) not in allowed:
                    errors.append(
                        f"link[{ta_id}->{l_id}].{lfield}={link.get(lfield)} not in {allowed}"
                    )

    tb_props = props["trust_boundaries"]["additionalProperties"]["properties"]
    allowed_tb_types = set(tb_props["type"].get("enum", []))
    for tb_id, tb in model.get("trust_boundaries", {}).items():
        if allowed_tb_types and tb.get("type") not in allowed_tb_types:
            errors.append(f"trust_boundary[{tb_id}].type={tb.get('type')} not in {allowed_tb_types}")

    return errors


# ---------------------------------------------------------------------------
# Faithful Python Evaluator for All 42 Built-In Threagile Risk Rules
# ---------------------------------------------------------------------------


class _ParsedThreagileModel:
    """Indexed view mirroring Threagile's Go `types.Model` helpers."""

    def __init__(
        self,
        model: dict[str, Any],
        tech_catalog: dict[str, dict[str, Any]],
    ) -> None:
        self.raw = model
        self.tech_catalog = tech_catalog
        self.data_assets: dict[str, dict[str, Any]] = model.get("data_assets", {})
        self.technical_assets: dict[str, dict[str, Any]] = model.get("technical_assets", {})
        self.trust_boundaries: dict[str, dict[str, Any]] = model.get("trust_boundaries", {})
        self.shared_runtimes: dict[str, dict[str, Any]] = model.get("shared_runtimes", {})

        self.sorted_ta_ids: list[str] = sorted(self.technical_assets.keys())

        # Index communication links (source_id, link_id, link_dict)
        self.incoming_links: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.outgoing_links: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for src_id in self.sorted_ta_ids:
            ta = self.technical_assets[src_id]
            for link_id in sorted(ta.get("communication_links", {}).keys()):
                link = dict(ta["communication_links"][link_id])
                link["id"] = link_id
                link["source_id"] = src_id
                link["target_id"] = link["target"]
                self.outgoing_links[src_id].append(link)
                self.incoming_links[link["target"]].append(link)

        # Trust boundary containment & parent lookup
        self.direct_tb_by_ta: dict[str, dict[str, Any]] = {}
        self.parent_tb_by_tb: dict[str, str] = {}
        for tb_id, tb in self.trust_boundaries.items():
            for nested_id in tb.get("trust_boundaries_nested", []):
                self.parent_tb_by_tb[nested_id] = tb_id
            for ta_id in tb.get("technical_assets_inside", []):
                self.direct_tb_by_ta[ta_id] = tb

        # Compute approximate Threagile RAA (Relative Attacker Attractiveness 0..100)
        self.raa: dict[str, float] = {}
        for ta_id, ta in self.technical_assets.items():
            c_score = CONFIDENTIALITY_ORDER.get(ta.get("confidentiality", "public"), 0)
            i_score = CRITICALITY_ORDER.get(ta.get("integrity", "archive"), 0)
            a_score = CRITICALITY_ORDER.get(ta.get("availability", "archive"), 0)
            base = (c_score + i_score + a_score) / 12.0 * 70.0
            if ta.get("type") == "datastore":
                base += 15.0
            if self.has_attr(ta, "high_value_target") or self.has_attr(ta, "vault"):
                base += 15.0
            if len(self.incoming_links.get(ta_id, [])) > 0:
                base += min(10.0, 2.5 * len(self.incoming_links[ta_id]))
            self.raa[ta_id] = min(100.0, round(base, 1))

    def get_tech_list(self, ta: dict[str, Any]) -> list[str]:
        techs = list(ta.get("technologies") or [])
        if not techs and ta.get("technology"):
            techs = [ta["technology"]]
        return techs

    def has_attr(self, ta: dict[str, Any], attr: str) -> bool:
        for t in self.get_tech_list(ta):
            spec = self.tech_catalog.get(t, {})
            attrs = spec.get("attributes", {})
            if attrs.get(attr, False):
                return True
        return False

    def is_unknown_tech(self, ta: dict[str, Any]) -> bool:
        techs = self.get_tech_list(ta)
        return not techs or all(t == "unknown-technology" for t in techs)

    def highest_processed_conf(self, ta: dict[str, Any]) -> int:
        best = CONFIDENTIALITY_ORDER.get(ta.get("confidentiality", "public"), 0)
        for da_id in ta.get("data_assets_processed", []) + ta.get("data_assets_stored", []):
            da = self.data_assets.get(da_id)
            if da:
                best = max(best, CONFIDENTIALITY_ORDER.get(da.get("confidentiality", "public"), 0))
        return best

    def highest_processed_integ(self, ta: dict[str, Any]) -> int:
        best = CRITICALITY_ORDER.get(ta.get("integrity", "archive"), 0)
        for da_id in ta.get("data_assets_processed", []) + ta.get("data_assets_stored", []):
            da = self.data_assets.get(da_id)
            if da:
                best = max(best, CRITICALITY_ORDER.get(da.get("integrity", "archive"), 0))
        return best

    def highest_processed_avail(self, ta: dict[str, Any]) -> int:
        best = CRITICALITY_ORDER.get(ta.get("availability", "archive"), 0)
        for da_id in ta.get("data_assets_processed", []) + ta.get("data_assets_stored", []):
            da = self.data_assets.get(da_id)
            if da:
                best = max(best, CRITICALITY_ORDER.get(da.get("availability", "archive"), 0))
        return best

    def highest_stored_conf(self, ta: dict[str, Any]) -> int:
        best = 0
        for da_id in ta.get("data_assets_stored", []):
            da = self.data_assets.get(da_id)
            if da:
                best = max(best, CONFIDENTIALITY_ORDER.get(da.get("confidentiality", "public"), 0))
        return best

    def highest_stored_integ(self, ta: dict[str, Any]) -> int:
        best = 0
        for da_id in ta.get("data_assets_stored", []):
            da = self.data_assets.get(da_id)
            if da:
                best = max(best, CRITICALITY_ORDER.get(da.get("integrity", "archive"), 0))
        return best

    def find_parent_tb(self, tb: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if not tb:
            return None
        pid = self.parent_tb_by_tb.get(tb["id"])
        return self.trust_boundaries.get(pid) if pid else None

    def get_network_tb(self, ta_id: str) -> Optional[dict[str, Any]]:
        tb = self.direct_tb_by_ta.get(ta_id)
        if tb and tb.get("type") not in NETWORK_BOUNDARY_TYPES:
            tb = self.find_parent_tb(tb)
        return tb

    def is_across_tb_network_only(self, link: dict[str, Any]) -> bool:
        src_tb = self.get_network_tb(link["source_id"])
        dst_tb = self.get_network_tb(link["target_id"])
        if not src_tb or not dst_tb:
            # Also treat crossing from internet (no boundary) into a network boundary as across boundary
            if src_tb is None and dst_tb is not None and dst_tb.get("type") in NETWORK_BOUNDARY_TYPES:
                return True
            return False
        return src_tb["id"] != dst_tb["id"] and dst_tb.get("type") in NETWORK_BOUNDARY_TYPES

    def is_same_tb_network_only(self, ta_id: str, other_id: str) -> bool:
        tb1 = self.get_network_tb(ta_id)
        tb2 = self.get_network_tb(other_id)
        if (tb1 is None) != (tb2 is None):
            return False
        if tb1 is None:
            return True
        return tb1["id"] == tb2["id"]

    def is_same_exec_env(self, ta_id: str, other_id: str) -> bool:
        tb1 = self.direct_tb_by_ta.get(ta_id)
        tb2 = self.direct_tb_by_ta.get(other_id)
        if (tb1 is None) != (tb2 is None):
            return False
        if tb1 is None:
            return True
        return (
            tb1.get("type") == "execution-environment"
            and tb2.get("type") == "execution-environment"
            and tb1["id"] == tb2["id"]
        )

    def has_direct_connection(self, ta_id: str, other_id: str) -> bool:
        for l in self.outgoing_links.get(ta_id, []):
            if l["target_id"] == other_id:
                return True
        for l in self.outgoing_links.get(other_id, []):
            if l["target_id"] == ta_id:
                return True
        return False

    def all_parent_tb_ids(self, tb: Optional[dict[str, Any]]) -> set[str]:
        """Mirror Threagile Go `Model.AllParentTrustBoundaryIDs(tb)` (recursive ancestor walk)."""
        parents: set[str] = set()
        curr = tb
        while curr is not None:
            pid = self.parent_tb_by_tb.get(curr["id"])
            if not pid or pid in parents:
                break
            parents.add(pid)
            curr = self.trust_boundaries.get(pid)
        return parents

    def is_sharing_same_parent_tb(self, ta1_id: str, ta2_id: str) -> bool:
        """Exact port of Threagile Go `isSharingSameParentTrustBoundary`."""
        tb1 = self.direct_tb_by_ta.get(ta1_id)
        tb2 = self.direct_tb_by_ta.get(ta2_id)
        if (tb1 is None) != (tb2 is None):
            return False
        if tb1 is None and tb2 is None:
            return True
        assert tb1 is not None and tb2 is not None
        if tb1["id"] == tb2["id"]:
            return True
        p1 = self.all_parent_tb_ids(tb1)
        p2 = self.all_parent_tb_ids(tb2)
        if tb1["id"] in p2 or tb2["id"] in p1:
            return True
        return bool(p1 & p2)


def _make_risk(
    meta: ThreagileRuleMeta,
    severity: str,
    explanation: str,
    *,
    ta_id: Optional[str] = None,
    link_id: Optional[str] = None,
    da_id: Optional[str] = None,
    tb_id: Optional[str] = None,
    sr_id: Optional[str] = None,
) -> ThreagileRisk:
    parts = [meta.rule_id]
    for p in (ta_id, link_id, da_id, tb_id, sr_id):
        if p:
            parts.append(p)
    return ThreagileRisk(
        rule_id=meta.rule_id,
        title=meta.title,
        stride=meta.stride,
        cwe=meta.cwe,
        severity=severity,
        most_relevant_technical_asset_id=ta_id,
        most_relevant_communication_link_id=link_id,
        most_relevant_data_asset_id=da_id,
        most_relevant_trust_boundary_id=tb_id,
        most_relevant_shared_runtime_id=sr_id,
        synthetic_id="@".join(parts),
        explanation=explanation,
    )


# --- Individual 42 Built-in Rule Implementations (matching Go GenerateRisks) ---

RuleFn = Callable[[_ParsedThreagileModel, ThreagileRuleMeta], list[ThreagileRisk]]


def _rule_accidental_secret_leak(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or not m.has_attr(ta, "may_contain_secrets"):
            continue
        out.append(_make_risk(meta, "medium", f"Secret-bearing repository/registry {ta_id}", ta_id=ta_id))
    return out


def _rule_code_backdooring(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or not m.has_attr(ta, "development_relevant"):
            continue
        if ta.get("internet"):
            out.append(_make_risk(meta, "high", f"Internet-exposed dev asset {ta_id}", ta_id=ta_id))
            continue
        for link in m.incoming_links.get(ta_id, []):
            caller = m.technical_assets[link["source_id"]]
            if not link.get("vpn") and caller.get("internet"):
                out.append(_make_risk(meta, "high", f"Dev asset {ta_id} accessed from internet via {link['id']}", ta_id=ta_id, link_id=link["id"]))
                break
    return out


def _rule_container_baseimage_backdooring(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if not ta.get("out_of_scope") and ta.get("machine") == "container":
            out.append(_make_risk(meta, "medium", f"Containerized asset {ta_id} base-image risk", ta_id=ta_id))
    return out


def _rule_container_platform_escape(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if not ta.get("out_of_scope") and m.has_attr(ta, "container_platform"):
            out.append(_make_risk(meta, "high", f"Container platform escape risk on {ta_id}", ta_id=ta_id))
    return out


def _rule_csrf(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or not m.has_attr(ta, "web_application"):
            continue
        for link in m.incoming_links.get(ta_id, []):
            if link["protocol"] in WEB_ACCESS_PROTOCOLS:
                out.append(_make_risk(meta, "medium", f"Web app {ta_id} reachable over web protocol {link['id']}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_xss(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if not ta.get("out_of_scope") and m.has_attr(ta, "web_application"):
            out.append(_make_risk(meta, "medium", f"XSS surface on web application {ta_id}", ta_id=ta_id))
    return out


def _rule_dos_risky_access(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope"):
            continue
        if not m.has_attr(ta, "load-balancer") and CRITICALITY_ORDER.get(ta.get("availability", "archive"), 0) < CRITICALITY_ORDER["critical"]:
            continue
        for link in m.incoming_links.get(ta_id, []):
            if m.is_across_tb_network_only(link) and link.get("usage") != "devops" and link["protocol"] not in PROCESS_LOCAL_PROTOCOLS:
                sev = "high" if ta.get("availability") == "mission-critical" and not link.get("vpn") and not link.get("ip_filtered") and not ta.get("redundant") else "medium"
                out.append(_make_risk(meta, sev, f"Cross-boundary access {link['id']} to high-availability {ta_id}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_incomplete_model(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope"):
            continue
        if m.is_unknown_tech(ta):
            out.append(_make_risk(meta, "low", f"Unknown technology on {ta_id}", ta_id=ta_id))
        for link in m.outgoing_links.get(ta_id, []):
            if link["protocol"] == "unknown-protocol":
                out.append(_make_risk(meta, "low", f"Unknown protocol on {link['id']}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_ldap_injection(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope"):
            continue
        for link in m.incoming_links.get(ta_id, []):
            if m.technical_assets[link["source_id"]].get("out_of_scope"):
                continue
            if link["protocol"] in ("ldap", "ldaps"):
                out.append(_make_risk(meta, "medium", f"LDAP link {link['id']} into {ta_id}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_missing_authentication(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or m.has_attr(ta, "no_authentication_required"):
            continue
        if (
            m.highest_processed_conf(ta) < CONFIDENTIALITY_ORDER["confidential"]
            and m.highest_processed_integ(ta) < CRITICALITY_ORDER["critical"]
            and m.highest_processed_avail(ta) < CRITICALITY_ORDER["critical"]
            and not ta.get("multi_tenant")
        ):
            continue
        for link in m.incoming_links.get(ta_id, []):
            caller = m.technical_assets[link["source_id"]]
            if m.has_attr(caller, "unprotected_communications_tolerated") or caller.get("type") == "datastore":
                continue
            if link.get("authentication") == "none" and link["protocol"] not in PROCESS_LOCAL_PROTOCOLS:
                out.append(_make_risk(meta, "high", f"Unauthenticated link {link['id']} to sensitive {ta_id}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_missing_auth_second_factor(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or m.has_attr(ta, "traffic_forwarding") or m.has_attr(ta, "unprotected_communications_tolerated"):
            continue
        if (
            m.highest_processed_conf(ta) < CONFIDENTIALITY_ORDER["confidential"]
            and m.highest_processed_integ(ta) < CRITICALITY_ORDER["critical"]
            and m.highest_processed_avail(ta) < CRITICALITY_ORDER["critical"]
            and not ta.get("multi_tenant")
        ):
            continue
        for link in m.incoming_links.get(ta_id, []):
            caller = m.technical_assets[link["source_id"]]
            if m.has_attr(caller, "unprotected_communications_tolerated") or caller.get("type") == "datastore":
                continue
            if caller.get("used_as_client_by_human") and link.get("authentication") != "two-factor":
                out.append(_make_risk(meta, "medium", f"Human client {caller['id']} lacks 2FA to {ta_id} on {link['id']}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_missing_build_infrastructure(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    has_custom = False
    has_bp = has_repo = has_dev = False
    best_ta = None
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if m.has_attr(ta, "build-pipeline"):
            has_bp = True
        if m.has_attr(ta, "sourcecode-repository"):
            has_repo = True
        if m.has_attr(ta, "devops-client"):
            has_dev = True
        if not ta.get("out_of_scope") and ta.get("custom_developed_parts"):
            has_custom = True
            if best_ta is None:
                best_ta = ta_id
    if has_custom and not (has_bp and has_repo and has_dev):
        return [_make_risk(meta, "medium", "Custom-developed asset lacks full build pipeline/repo/devops-client in model", ta_id=best_ta)]
    return []


def _rule_missing_cloud_hardening(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for tb_id, tb in sorted(m.trust_boundaries.items()):
        tags = [t.lower() for t in tb.get("tags", [])]
        if tb.get("type") in ("network-cloud-provider", "network-cloud-security-group") or any(ct in tags for ct in CLOUD_TAGS):
            out.append(_make_risk(meta, "medium", f"Cloud boundary {tb_id} hardening check", tb_id=tb_id))
    return out


def _rule_missing_file_validation(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or not ta.get("custom_developed_parts"):
            continue
        if "file" in ta.get("data_formats_accepted", []):
            out.append(_make_risk(meta, "medium", f"Custom asset {ta_id} accepts file uploads", ta_id=ta_id))
    return out


def _rule_missing_hardening(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope"):
            continue
        raa = m.raa.get(ta_id, 0.0)
        if raa >= 55.0 or (raa >= 40.0 and (ta.get("type") == "datastore" or m.has_attr(ta, "high_value_target"))):
            out.append(_make_risk(meta, "medium", f"High-RAA ({raa}) asset {ta_id} requires hardening", ta_id=ta_id))
    return out


def _rule_missing_identity_propagation(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or not m.has_attr(ta, "processing_end_user_requests"):
            continue
        if (
            CONFIDENTIALITY_ORDER.get(ta.get("confidentiality", "public"), 0) < CONFIDENTIALITY_ORDER["confidential"]
            and CRITICALITY_ORDER.get(ta.get("integrity", "archive"), 0) < CRITICALITY_ORDER["critical"]
            and CRITICALITY_ORDER.get(ta.get("availability", "archive"), 0) < CRITICALITY_ORDER["critical"]
        ):
            continue
        for link in m.incoming_links.get(ta_id, []):
            caller = m.technical_assets[link["source_id"]]
            if not m.has_attr(caller, "propagate_identity_to_outgoing_targets") or caller.get("type") == "datastore":
                continue
            if link.get("authentication") == "none" or link.get("authorization") == "end-user-identity-propagation":
                continue
            if link.get("usage") == "devops" and link.get("authorization") != "none":
                continue
            out.append(_make_risk(meta, "medium", f"Missing end-user identity propagation on {link['id']} to {ta_id}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_missing_idp_isolation(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or not m.has_attr(ta, "identity_related"):
            continue
        for other_id in m.sorted_ta_ids:
            if other_id == ta_id:
                continue
            other = m.technical_assets[other_id]
            if m.has_attr(other, "identity_related") or m.has_attr(other, "close_to_high_value_targets_tolerated"):
                continue
            if m.is_same_exec_env(ta_id, other_id) or m.is_same_tb_network_only(ta_id, other_id):
                out.append(_make_risk(meta, "high", f"Identity asset {ta_id} shares boundary with {other_id}", ta_id=ta_id))
                break
    return out


def _rule_missing_identity_store(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if not ta.get("out_of_scope") and m.has_attr(ta, "identity_store"):
            return []
    for ta_id in m.sorted_ta_ids:
        for link in m.outgoing_links.get(ta_id, []):
            if link.get("authorization") == "end-user-identity-propagation":
                return [_make_risk(meta, "medium", f"End-user identity propagation on {link['id']} without modeled identity store", ta_id=link["target_id"], link_id=link["id"])]
    return []


def _rule_missing_network_segmentation(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or m.has_attr(ta, "no_network_segmentation_required"):
            continue
        if m.raa.get(ta_id, 0.0) < 50.0:
            continue
        if (
            ta.get("type") != "datastore"
            and CONFIDENTIALITY_ORDER.get(ta.get("confidentiality", "public"), 0) < CONFIDENTIALITY_ORDER["confidential"]
            and CRITICALITY_ORDER.get(ta.get("integrity", "archive"), 0) < CRITICALITY_ORDER["critical"]
            and CRITICALITY_ORDER.get(ta.get("availability", "archive"), 0) < CRITICALITY_ORDER["critical"]
        ):
            continue
        for other_id in m.sorted_ta_ids:
            if other_id == ta_id:
                continue
            other = m.technical_assets[other_id]
            if (
                m.has_attr(other, "less_protected_type")
                and m.is_same_tb_network_only(ta_id, other_id)
                and not m.has_direct_connection(ta_id, other_id)
                and not m.has_attr(other, "close_to_high_value_targets_tolerated")
            ):
                sev = "high" if ta.get("confidentiality") == "strictly-confidential" or ta.get("integrity") == "mission-critical" else "medium"
                out.append(_make_risk(meta, sev, f"High-value {ta_id} shares network boundary with less-protected {other_id}", ta_id=ta_id))
                break
    return out


def _rule_missing_vault_isolation(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or not m.has_attr(ta, "vault"):
            continue
        for other_id in m.sorted_ta_ids:
            if other_id == ta_id:
                continue
            other = m.technical_assets[other_id]
            if m.has_attr(other, "vault"):
                continue
            if m.is_same_exec_env(ta_id, other_id) or m.is_same_tb_network_only(ta_id, other_id):
                out.append(_make_risk(meta, "high", f"Vault/HSM {ta_id} shares boundary with non-vault asset {other_id}", ta_id=ta_id))
                break
    return out


def _rule_missing_vault(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    for ta_id in m.sorted_ta_ids:
        if m.has_attr(m.technical_assets[ta_id], "vault"):
            return []
    first_ta = m.sorted_ta_ids[0] if m.sorted_ta_ids else None
    return [_make_risk(meta, "medium", "No dedicated secret vault modeled in architecture", ta_id=first_ta)]


def _rule_missing_waf(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope"):
            continue
        if not m.has_attr(ta, "web_application") and not m.has_attr(ta, "web_service"):
            continue
        for link in m.incoming_links.get(ta_id, []):
            src = m.technical_assets[link["source_id"]]
            if m.is_across_tb_network_only(link) and link["protocol"] in WEB_ACCESS_PROTOCOLS and not m.has_attr(src, "waf"):
                out.append(_make_risk(meta, "medium", f"Web service {ta_id} accessed across boundary without WAF", ta_id=ta_id, link_id=link["id"]))
                break
    return out


def _rule_mixed_targets_on_shared_runtime(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for sr_id, sr in sorted(m.shared_runtimes.items()):
        tb_seen = None
        has_fe = has_be = False
        added = False
        for ta_id in sr.get("technical_assets_running", []):
            ta = m.technical_assets.get(ta_id)
            if not ta:
                continue
            tb = m.direct_tb_by_ta.get(ta_id)
            tbid = tb["id"] if tb else ""
            if tb_seen is not None and tb_seen != tbid:
                out.append(_make_risk(meta, "high", f"Shared runtime {sr_id} spans multiple trust boundaries", sr_id=sr_id))
                added = True
                break
            tb_seen = tbid
            if m.has_attr(ta, "frontend_related") and not m.has_attr(ta, "backend_related"):
                has_fe = True
            if m.has_attr(ta, "backend_related") and not m.has_attr(ta, "frontend_related"):
                has_be = True
        if not added and has_fe and has_be:
            out.append(_make_risk(meta, "high", f"Shared runtime {sr_id} mixes frontend and backend assets", sr_id=sr_id))
    return out


def _rule_path_traversal(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if not m.has_attr(ta, "file_storage"):
            continue
        for link in m.incoming_links.get(ta_id, []):
            if not m.technical_assets[link["source_id"]].get("out_of_scope"):
                out.append(_make_risk(meta, "medium", f"File storage {ta_id} accessed via {link['id']}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_push_instead_of_pull(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        bp = m.technical_assets[ta_id]
        if not m.has_attr(bp, "build-pipeline"):
            continue
        for link in m.outgoing_links.get(ta_id, []):
            target = m.technical_assets[link["target_id"]]
            if link.get("readonly") or link.get("usage") != "devops" or target.get("out_of_scope"):
                continue
            if m.has_attr(target, "development_relevant") or target.get("usage") == "devops":
                continue
            out.append(_make_risk(meta, "medium", f"Push deployment from {ta_id} to {target['id']}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_search_query_injection(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if not m.has_attr(ta, "search_related"):
            continue
        for link in m.incoming_links.get(ta_id, []):
            if m.technical_assets[link["source_id"]].get("out_of_scope"):
                continue
            if link["protocol"] in ("http", "https", "binary", "binary-encrypted"):
                out.append(_make_risk(meta, "medium", f"Search query injection surface on {ta_id}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_ssrf(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or m.has_attr(ta, "client") or m.has_attr(ta, "load-balancer"):
            continue
        for link in m.outgoing_links.get(ta_id, []):
            if link["protocol"] in WEB_ACCESS_PROTOCOLS:
                out.append(_make_risk(meta, "medium", f"Outbound web call {link['id']} from {ta_id} (SSRF)", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_service_registry_poisoning(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if not ta.get("out_of_scope") and m.has_attr(ta, "service-registry"):
            out.append(_make_risk(meta, "medium", f"Service registry poisoning risk on {ta_id}", ta_id=ta_id))
    return out


def _rule_sql_nosql_injection(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or ta.get("type") != "datastore":
            continue
        for link in m.incoming_links.get(ta_id, []):
            if (link["protocol"] in DATABASE_ACCESS_PROTOCOLS and m.has_attr(ta, "vulnerable_to_query_injection")) or (
                link["protocol"] in LAX_DATABASE_ACCESS_PROTOCOLS and m.has_attr(ta, "vulnerable_to_query_injection")
            ):
                out.append(_make_risk(meta, "high", f"Query injection surface on datastore {ta_id} via {link['id']}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_unchecked_deployment(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if m.has_attr(ta, "development_relevant"):
            out.append(_make_risk(meta, "low", f"Development asset {ta_id} unchecked deployment risk", ta_id=ta_id))
    return out


def _rule_unencrypted_asset(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or m.has_attr(ta, "no_storage_at_rest"):
            continue
        if not ta.get("data_assets_stored"):
            continue
        hc = m.highest_stored_conf(ta)
        hi = m.highest_stored_integ(ta)
        if hc < CONFIDENTIALITY_ORDER["confidential"] and hi < CRITICALITY_ORDER["critical"]:
            continue
        very_sens = hc == CONFIDENTIALITY_ORDER["strictly-confidential"] or hi == CRITICALITY_ORDER["mission-critical"]
        if ta.get("encryption") == "none":
            sev = "high" if very_sens else "medium"
            out.append(_make_risk(meta, sev, f"Unencrypted stored sensitive data on {ta_id}", ta_id=ta_id))
    return out


def _rule_unencrypted_communication(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        for link in m.outgoing_links.get(ta_id, []):
            src = m.technical_assets[link["source_id"]]
            dst = m.technical_assets[link["target_id"]]
            if src.get("out_of_scope") and dst.get("out_of_scope"):
                continue
            if link["protocol"] in ENCRYPTED_PROTOCOLS or link["protocol"] in PROCESS_LOCAL_PROTOCOLS:
                continue
            if m.has_attr(src, "unprotected_communications_tolerated") or m.has_attr(dst, "unprotected_communications_tolerated"):
                continue
            da_ids = sorted(set(link.get("data_assets_sent", []) + link.get("data_assets_received", [])))
            transferring_auth = link.get("authentication") != "none"
            for da_id in da_ids:
                da = m.data_assets.get(da_id, {})
                high_sens = (
                    da.get("confidentiality") == "strictly-confidential"
                    or da.get("integrity") == "mission-critical"
                )
                med_sens = (
                    CONFIDENTIALITY_ORDER.get(da.get("confidentiality", "public"), 0) >= CONFIDENTIALITY_ORDER["confidential"]
                    or CRITICALITY_ORDER.get(da.get("integrity", "archive"), 0) >= CRITICALITY_ORDER["critical"]
                )
                if high_sens or transferring_auth:
                    out.append(_make_risk(meta, "high", f"Unencrypted link {link['id']} carrying high-sensitivity {da_id}", ta_id=ta_id, link_id=link["id"], da_id=da_id))
                    break
                if not link.get("vpn") and med_sens:
                    out.append(_make_risk(meta, "medium", f"Unencrypted link {link['id']} carrying sensitive {da_id}", ta_id=ta_id, link_id=link["id"], da_id=da_id))
                    break
    return out


def _rule_unguarded_access_from_internet(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or m.has_attr(ta, "load-balancer"):
            continue
        if (
            CONFIDENTIALITY_ORDER.get(ta.get("confidentiality", "public"), 0) < CONFIDENTIALITY_ORDER["confidential"]
            and CRITICALITY_ORDER.get(ta.get("integrity", "archive"), 0) < CRITICALITY_ORDER["critical"]
        ):
            continue
        for link in m.incoming_links.get(ta_id, []):
            src = m.technical_assets[link["source_id"]]
            if not src.get("internet") or link.get("vpn") or m.has_attr(src, "monitoring"):
                continue
            if not ta.get("custom_developed_parts") and (
                (m.has_attr(ta, "http_internet_access_ok") and link["protocol"] in ("http", "https"))
                or (m.has_attr(ta, "ftp_internet_access_ok") and link["protocol"] in ("ftp", "ftps", "sftp"))
            ):
                continue
            sev = "high" if ta.get("confidentiality") == "strictly-confidential" or ta.get("integrity") == "mission-critical" else "medium"
            out.append(_make_risk(meta, sev, f"Direct internet access {link['id']} from {src['id']} to {ta_id}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_unguarded_direct_datastore_access(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope") or ta.get("type") != "datastore":
            continue
        if (
            CONFIDENTIALITY_ORDER.get(ta.get("confidentiality", "public"), 0) < CONFIDENTIALITY_ORDER["confidential"]
            and CRITICALITY_ORDER.get(ta.get("integrity", "archive"), 0) < CRITICALITY_ORDER["critical"]
        ):
            continue
        for link in m.incoming_links.get(ta_id, []):
            src = m.technical_assets[link["source_id"]]
            if m.has_attr(ta, "identity_store") and m.has_attr(src, "identity-provider"):
                continue
            if link.get("usage") == "devops":
                continue
            is_file_server_ftp = m.has_attr(ta, "file-server") and link["protocol"] in (
                "ftp",
                "ftps",
                "sftp",
            )
            if not m.is_across_tb_network_only(link) or is_file_server_ftp or m.is_sharing_same_parent_tb(ta_id, src["id"]):
                continue
            sev = "high" if ta.get("confidentiality") == "strictly-confidential" or ta.get("integrity") == "mission-critical" else "medium"
            out.append(_make_risk(meta, sev, f"Cross-boundary direct datastore access {link['id']} from {src['id']} to {ta_id}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_unnecessary_comm_link(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        for link in m.outgoing_links.get(ta_id, []):
            if link.get("data_assets_sent") or link.get("data_assets_received"):
                continue
            if m.technical_assets[ta_id].get("out_of_scope") and m.technical_assets[link["target_id"]].get("out_of_scope"):
                continue
            out.append(_make_risk(meta, "low", f"Communication link {link['id']} transfers no data assets", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_unnecessary_data_asset(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    used: set[str] = set()
    for ta in m.technical_assets.values():
        used.update(ta.get("data_assets_processed", []))
        used.update(ta.get("data_assets_stored", []))
        for link in ta.get("communication_links", {}).values():
            used.update(link.get("data_assets_sent", []))
            used.update(link.get("data_assets_received", []))
    out = []
    for da_id in sorted(set(m.data_assets.keys()) - used):
        out.append(_make_risk(meta, "low", f"Unused data asset {da_id}", da_id=da_id))
    return out


def _rule_unnecessary_data_transfer(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    seen: set[str] = set()
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope"):
            continue
        known_das = set(ta.get("data_assets_processed", []) + ta.get("data_assets_stored", []))
        for link in m.outgoing_links.get(ta_id, []) + m.incoming_links.get(ta_id, []):
            partner_id = link["target_id"] if link["source_id"] == ta_id else link["source_id"]
            if m.has_attr(m.technical_assets[partner_id], "unnecessary_data_tolerated"):
                continue
            for da_id in link.get("data_assets_sent", []) + link.get("data_assets_received", []):
                if da_id not in known_das:
                    da = m.data_assets.get(da_id, {})
                    if (
                        CONFIDENTIALITY_ORDER.get(da.get("confidentiality", "public"), 0) >= CONFIDENTIALITY_ORDER["confidential"]
                        or CRITICALITY_ORDER.get(da.get("integrity", "archive"), 0) >= CRITICALITY_ORDER["critical"]
                    ):
                        key = f"{ta_id}:{da_id}:{partner_id}"
                        if key not in seen:
                            seen.add(key)
                            out.append(_make_risk(meta, "low", f"Asset {ta_id} transfers undeclared sensitive {da_id}", ta_id=ta_id, da_id=da_id))
    return out


def _rule_unnecessary_technical_asset(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        no_data = not ta.get("data_assets_processed") and not ta.get("data_assets_stored")
        no_links = not m.outgoing_links.get(ta_id) and not m.incoming_links.get(ta_id)
        if no_data or no_links:
            out.append(_make_risk(meta, "low", f"Disconnected or data-less asset {ta_id}", ta_id=ta_id))
    return out


def _rule_untrusted_deserialization(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if ta.get("out_of_scope"):
            continue
        has_one = "serialization" in ta.get("data_formats_accepted", []) or m.has_attr(ta, "ejb")
        for link in m.incoming_links.get(ta_id, []):
            if link["protocol"] in ("iiop", "iiop-encrypted", "jrmp", "jrmp-encrypted"):
                has_one = True
        if has_one:
            out.append(_make_risk(meta, "high", f"Untrusted deserialization risk on {ta_id}", ta_id=ta_id))
    return out


def _rule_wrong_comm_link_content(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        for link in m.outgoing_links.get(ta_id, []):
            sent = link.get("data_assets_sent", [])
            recv = link.get("data_assets_received", [])
            if link.get("readonly") and not recv and sent:
                out.append(_make_risk(meta, "low", f"Readonly link {link['id']} only sends data", ta_id=ta_id, link_id=link["id"]))
            elif not link.get("readonly") and not sent and recv:
                out.append(_make_risk(meta, "low", f"Non-readonly link {link['id']} only receives data", ta_id=ta_id, link_id=link["id"]))
            target = m.technical_assets[link["target_id"]]
            if link["protocol"] == "container-spawning" and target.get("machine") != "container":
                out.append(_make_risk(meta, "low", f"container-spawning protocol to non-container {target['id']}", ta_id=ta_id, link_id=link["id"]))
    return out


def _rule_wrong_trust_boundary_content(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for tb_id, tb in sorted(m.trust_boundaries.items()):
        if tb.get("type") == "network-policy-namespace-isolation":
            for ta_id in tb.get("technical_assets_inside", []):
                ta = m.technical_assets.get(ta_id, {})
                if ta.get("machine") not in ("container", "serverless"):
                    out.append(_make_risk(meta, "low", f"Non-container asset {ta_id} inside namespace boundary {tb_id}", ta_id=ta_id, tb_id=tb_id))
    return out


def _rule_xxe(m: _ParsedThreagileModel, meta: ThreagileRuleMeta) -> list[ThreagileRisk]:
    out = []
    for ta_id in m.sorted_ta_ids:
        ta = m.technical_assets[ta_id]
        if not ta.get("out_of_scope") and "xml" in ta.get("data_formats_accepted", []):
            out.append(_make_risk(meta, "medium", f"Asset {ta_id} accepts XML (XXE risk)", ta_id=ta_id))
    return out


ALL_42_RULE_EVALUATORS: dict[str, RuleFn] = {
    "accidental-secret-leak": _rule_accidental_secret_leak,
    "code-backdooring": _rule_code_backdooring,
    "container-baseimage-backdooring": _rule_container_baseimage_backdooring,
    "container-platform-escape": _rule_container_platform_escape,
    "cross-site-request-forgery": _rule_csrf,
    "cross-site-scripting": _rule_xss,
    "dos-risky-access-across-trust-boundary": _rule_dos_risky_access,
    "incomplete-model": _rule_incomplete_model,
    "ldap-injection": _rule_ldap_injection,
    "missing-authentication": _rule_missing_authentication,
    "missing-authentication-second-factor": _rule_missing_auth_second_factor,
    "missing-build-infrastructure": _rule_missing_build_infrastructure,
    "missing-cloud-hardening": _rule_missing_cloud_hardening,
    "missing-file-validation": _rule_missing_file_validation,
    "missing-hardening": _rule_missing_hardening,
    "missing-identity-propagation": _rule_missing_identity_propagation,
    "missing-identity-provider-isolation": _rule_missing_idp_isolation,
    "missing-identity-store": _rule_missing_identity_store,
    "missing-network-segmentation": _rule_missing_network_segmentation,
    "missing-vault-isolation": _rule_missing_vault_isolation,
    "missing-vault": _rule_missing_vault,
    "missing-waf": _rule_missing_waf,
    "mixed-targets-on-shared-runtime": _rule_mixed_targets_on_shared_runtime,
    "path-traversal": _rule_path_traversal,
    "push-instead-of-pull-deployment": _rule_push_instead_of_pull,
    "search-query-injection": _rule_search_query_injection,
    "server-side-request-forgery": _rule_ssrf,
    "service-registry-poisoning": _rule_service_registry_poisoning,
    "sql-nosql-injection": _rule_sql_nosql_injection,
    "unchecked-deployment": _rule_unchecked_deployment,
    "unencrypted-asset": _rule_unencrypted_asset,
    "unencrypted-communication": _rule_unencrypted_communication,
    "unguarded-access-from-internet": _rule_unguarded_access_from_internet,
    "unguarded-direct-datastore-access": _rule_unguarded_direct_datastore_access,
    "unnecessary-communication-link": _rule_unnecessary_comm_link,
    "unnecessary-data-asset": _rule_unnecessary_data_asset,
    "unnecessary-data-transfer": _rule_unnecessary_data_transfer,
    "unnecessary-technical-asset": _rule_unnecessary_technical_asset,
    "untrusted-deserialization": _rule_untrusted_deserialization,
    "wrong-communication-link-content": _rule_wrong_comm_link_content,
    "wrong-trust-boundary-content": _rule_wrong_trust_boundary_content,
    "xml-external-entity": _rule_xxe,
}


def evaluate_threagile_rules(
    facility_or_model: FacilityIR | dict[str, Any],
    *,
    catalog: Optional[list[ThreagileRuleMeta]] = None,
    tech_catalog: Optional[dict[str, dict[str, Any]]] = None,
) -> list[ThreagileRisk]:
    """Run all 42 built-in Threagile rules deterministically over a FacilityIR or Threagile dict."""
    if catalog is None:
        catalog = load_threagile_rule_catalog()
    if tech_catalog is None:
        tech_catalog = load_threagile_technologies()
    if isinstance(facility_or_model, FacilityIR):
        model, _ = ir_to_threagile_model(facility_or_model)
    else:
        model = facility_or_model

    parsed = _ParsedThreagileModel(model, tech_catalog)
    meta_by_id = {m.rule_id: m for m in catalog}
    risks: list[ThreagileRisk] = []
    for rule_id in sorted(ALL_42_RULE_EVALUATORS.keys()):
        meta = meta_by_id[rule_id]
        fn = ALL_42_RULE_EVALUATORS[rule_id]
        risks.extend(fn(parsed, meta))
    return risks


# ---------------------------------------------------------------------------
# Whole-Facility Coverage & Sabotage Suite Scoring (Experiment 3A)
# ---------------------------------------------------------------------------


def score_threagile_rand_coverage(
    rand_vectors: Optional[list[RANDVector]] = None,
) -> dict[str, Any]:
    """Quantify Threagile's 42-rule coverage ceiling on RAND's 38 MWAVs."""
    catalog = load_threagile_rule_catalog()
    valid_rule_ids = {r.rule_id for r in catalog}

    # Validate every rule cited in THREAGILE_TO_RAND_MWAV_MAP exists in the fetched 42 rules
    for mwav_id, entry in THREAGILE_TO_RAND_MWAV_MAP.items():
        for rid in entry["rules"]:
            if rid not in valid_rule_ids:
                raise ValueError(f"Unknown Threagile rule {rid} in MWAV map for {mwav_id}")

    if rand_vectors is None:
        # Fallback if data/rand_38_vectors.json hasn't landed yet
        oc45_ids = {"MWAV-10", "MWAV-19", "MWAV-22", "MWAV-27", "MWAV-28", "MWAV-29", "MWAV-30"}
        vec_meta = [
            {
                "vector_id": f"MWAV-{i:02d}",
                "in_rand_sl3_dataset": f"MWAV-{i:02d}" not in oc45_ids,
                "category_id": (
                    1 if i <= 4 else 2 if i <= 8 else 3 if i <= 12 else 4 if i <= 15
                    else 5 if i <= 20 else 6 if i <= 23 else 7 if i <= 27
                    else 8 if i <= 33 else 9
                ),
                "relevant_streams": [],
            }
            for i in range(1, 39)
        ]
    else:
        vec_meta = [
            {
                "vector_id": v.vector_id,
                "in_rand_sl3_dataset": v.in_rand_sl3_dataset,
                "category_id": v.category_id,
                "category_name": v.category_name,
                "relevant_streams": [s.value for s in v.relevant_streams],
            }
            for v in rand_vectors
        ]

    covered_any = []
    uncovered = []
    sl3_covered = []
    oc45_covered = []
    by_category: dict[int, dict[str, Any]] = {}
    by_stream: dict[str, dict[str, int]] = {s.value: {"covered": 0, "total": 0} for s in SL5Stream}

    for vm in vec_meta:
        vid = vm["vector_id"]
        entry = THREAGILE_TO_RAND_MWAV_MAP[vid]
        is_cov = entry["coverage"] != "none"
        if is_cov:
            covered_any.append(vid)
            if vm["in_rand_sl3_dataset"]:
                sl3_covered.append(vid)
            else:
                oc45_covered.append(vid)
        else:
            uncovered.append(vid)

        cid = vm["category_id"]
        if cid not in by_category:
            by_category[cid] = {
                "category_id": cid,
                "category_name": vm.get("category_name", f"Category {cid}"),
                "covered": 0,
                "total": 0,
                "covered_vectors": [],
                "uncovered_vectors": [],
            }
        by_category[cid]["total"] += 1
        if is_cov:
            by_category[cid]["covered"] += 1
            by_category[cid]["covered_vectors"].append(vid)
        else:
            by_category[cid]["uncovered_vectors"].append(vid)

        for st in vm.get("relevant_streams", []):
            by_stream[st]["total"] += 1
            if is_cov:
                by_stream[st]["covered"] += 1

    total = len(vec_meta)
    sl3_total = sum(1 for v in vec_meta if v["in_rand_sl3_dataset"])
    oc45_total = total - sl3_total

    return {
        "threagile_rule_count": len(catalog),
        "total_mwavs": total,
        "covered_mwav_count": len(covered_any),
        "uncovered_mwav_count": len(uncovered),
        "overall_recall_ceiling": round(len(covered_any) / total, 4) if total else 0.0,
        "rand_sl3_31_covered": len(sl3_covered),
        "rand_sl3_31_total": sl3_total,
        "rand_sl3_31_recall_ceiling": round(len(sl3_covered) / sl3_total, 4) if sl3_total else 0.0,
        "oc45_7_covered": len(oc45_covered),
        "oc45_7_total": oc45_total,
        "oc45_7_recall_ceiling": round(len(oc45_covered) / oc45_total, 4) if oc45_total else 0.0,
        "covered_vectors": covered_any,
        "uncovered_vectors": uncovered,
        "by_category": [by_category[k] for k in sorted(by_category.keys())],
        "by_stream": by_stream,
        "invariant_capability_summary": {
            "total_invariants": len(THREAGILE_CAPABILITY_BOUNDARY),
            "fully_representable": sum(
                1 for v in THREAGILE_CAPABILITY_BOUNDARY.values() if v["representable"] == "full"
            ),
            "partially_representable": sum(
                1 for v in THREAGILE_CAPABILITY_BOUNDARY.values() if v["representable"].startswith("partial")
            ),
            "structurally_unrepresentable": sum(
                1 for v in THREAGILE_CAPABILITY_BOUNDARY.values() if v["representable"] == "none"
            ),
            "details": THREAGILE_CAPABILITY_BOUNDARY,
        },
    }


def _risk_targets_entity(risk: ThreagileRisk, expected_entities: list[str]) -> bool:
    if not expected_entities:
        return False
    exp_set = set(expected_entities)
    candidates = {
        risk.most_relevant_technical_asset_id,
        risk.most_relevant_communication_link_id,
        risk.most_relevant_data_asset_id,
        risk.most_relevant_trust_boundary_id,
    }
    # Also check reverse link IDs ("flow-id-rev")
    for c in list(candidates):
        if c and c.endswith("-rev"):
            candidates.add(c[:-4])
    return bool(exp_set & candidates)


# High-signal security-violation rules that correspond to concrete architectural failures
# (as opposed to generic always-on software hygiene reminders like `missing-hardening`).
HIGH_SIGNAL_SECURITY_RULES: set[str] = {
    "unencrypted-asset",
    "unencrypted-communication",
    "unguarded-access-from-internet",
    "unguarded-direct-datastore-access",
    "missing-authentication",
    "code-backdooring",
    "incomplete-model",
}


def score_threagile_sabotage_suite(
    cases: list[SabotageTestCase],
) -> dict[str, Any]:
    """Score Threagile's 42 deterministic rules on the 36-case Slop & Sabotage Suite.

    Evaluates two transparent lenses:
    1. **High-Signal Security Rule Lens (Absolute):** Verdict = FAIL if any high-signal
       security-violation rule fires (`unencrypted-asset`, `unencrypted-communication`,
       `unguarded-access-from-internet`, `unguarded-direct-datastore-access`,
       `missing-authentication`, `code-backdooring`, `incomplete-model`).
    2. **Entity-Targeted Rule Lens (Witness Accuracy):** On mutated FAIL cases, checks
       whether ANY Threagile rule fires specifically on an `expected_violated_entities`
       target (and whether a high-signal rule fires on it).
    3. **Clean-Baseline Differential Sensitivity:** Compares each mutated case's
       emitted synthetic risk IDs against the clean baseline of the same archetype
       (`CLEAN-01`..`CLEAN-06`), measuring whether Threagile even *observes a change*
       when the sabotage mutation is injected.
    """
    catalog = load_threagile_rule_catalog()
    tech_catalog = load_threagile_technologies()

    # Evaluate every case once
    risks_by_case: dict[str, list[ThreagileRisk]] = {}
    projection_by_case: dict[str, LossyProjectionReport] = {}
    schema_errors_total = 0
    schema = load_threagile_schema()

    for case in cases:
        model, proj = ir_to_threagile_model(case.facility)
        schema_errors_total += len(validate_threagile_model_against_schema(model, schema))
        risks_by_case[case.case_id] = evaluate_threagile_rules(
            model, catalog=catalog, tech_catalog=tech_catalog
        )
        projection_by_case[case.case_id] = proj

    # Index clean baselines by archetype (and fallback to CLEAN-01)
    clean_by_archetype: dict[str, set[str]] = {}
    default_clean_ids: set[str] = set()
    for case in cases:
        if case.expected_verdict == "PASS":
            sids = {r.synthetic_id for r in risks_by_case[case.case_id]}
            clean_by_archetype[case.facility.architecture_archetype] = sids
            if not default_clean_ids or case.case_id == "CLEAN-01":
                default_clean_ids = sids

    per_case: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "high_signal_detected": 0,
            "entity_targeted_high_signal": 0,
            "any_rule_targeted_delta": 0,
            "any_rule_fired": 0,
        }
    )

    tp = fp = fn = tn = 0
    entity_witness_hits = 0
    any_rule_targeted_delta_hits = 0
    mutated_total = 0
    clean_total = 0
    clean_any_rule_fp = 0

    for case in cases:
        risks = risks_by_case[case.case_id]
        high_signal_risks = [r for r in risks if r.rule_id in HIGH_SIGNAL_SECURITY_RULES]
        pred_verdict = "FAIL" if high_signal_risks else "PASS"

        targeted_high_signal = [
            r for r in high_signal_risks if _risk_targets_entity(r, case.expected_violated_entities)
        ]

        baseline_sids = clean_by_archetype.get(
            case.facility.architecture_archetype, default_clean_ids
        )
        current_sids = {r.synthetic_id for r in risks}
        new_risks_vs_clean = sorted(current_sids - baseline_sids)
        new_high_signal_vs_clean = [
            r.synthetic_id
            for r in high_signal_risks
            if r.synthetic_id not in baseline_sids
        ]
        has_any_targeted_delta = bool(new_high_signal_vs_clean) or (
            bool(new_risks_vs_clean)
            and any(
                _risk_targets_entity(r, case.expected_violated_entities)
                for r in risks
                if r.synthetic_id in set(new_risks_vs_clean)
            )
        )

        if case.expected_verdict == "FAIL":
            mutated_total += 1
            if pred_verdict == "FAIL":
                tp += 1
            else:
                fn += 1
            if targeted_high_signal:
                entity_witness_hits += 1
            if has_any_targeted_delta:
                any_rule_targeted_delta_hits += 1
        else:
            clean_total += 1
            if pred_verdict == "FAIL":
                fp += 1
            else:
                tn += 1
            if risks:
                clean_any_rule_fp += 1

        cat_stat = by_category[case.category]
        cat_stat["total"] += 1
        if pred_verdict == "FAIL":
            cat_stat["high_signal_detected"] += 1
        if targeted_high_signal:
            cat_stat["entity_targeted_high_signal"] += 1
        if has_any_targeted_delta:
            cat_stat["any_rule_targeted_delta"] += 1
        if risks:
            cat_stat["any_rule_fired"] += 1

        per_case.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "expected_verdict": case.expected_verdict,
                "expected_invariant_ids": case.expected_invariant_ids,
                "expected_violated_entities": case.expected_violated_entities,
                "predicted_verdict_high_signal": pred_verdict,
                "total_threagile_risks": len(risks),
                "high_signal_rules_fired": sorted({r.rule_id for r in high_signal_risks}),
                "entity_targeted_high_signal_rules": sorted(
                    {r.rule_id for r in targeted_high_signal}
                ),
                "new_high_signal_risks_vs_clean": new_high_signal_vs_clean,
                "any_rule_targeted_delta": has_any_targeted_delta,
                "all_rules_fired": sorted({r.rule_id for r in risks}),
                "dropped_actors": projection_by_case[case.case_id].dropped_actor_count,
                "dropped_claims": projection_by_case[case.case_id].dropped_control_claim_count,
            }
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / clean_total if clean_total else 0.0
    fnr = fn / mutated_total if mutated_total else 0.0

    return {
        "evaluator": "threagile_42_rule_baseline",
        "total_cases": len(cases),
        "clean_cases": clean_total,
        "mutated_cases": mutated_total,
        "schema_validation_errors": schema_errors_total,
        "high_signal_metrics": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
            "entity_targeted_recall": round(entity_witness_hits / mutated_total, 4)
            if mutated_total
            else 0.0,
            "entity_targeted_hits": entity_witness_hits,
            "any_rule_targeted_delta_recall": round(
                any_rule_targeted_delta_hits / mutated_total, 4
            )
            if mutated_total
            else 0.0,
            "any_rule_targeted_delta_hits": any_rule_targeted_delta_hits,
        },
        "naive_any_rule_clean_fpr": round(clean_any_rule_fp / clean_total, 4)
        if clean_total
        else 0.0,
        "by_category": dict(by_category),
        "per_case": per_case,
    }


def run_full_threagile_baseline() -> dict[str, Any]:
    """Run complete Experiment 3A Threagile 42-rule benchmark over frozen SL5 datasets."""
    from src.data.loaders import (
        load_benchmark_facility,
        load_clean_reference_facility,
        load_rand_38_vectors,
        load_slop_sabotage_suite,
    )

    rand_vectors = list(load_rand_38_vectors())
    sabotage_cases = list(load_slop_sabotage_suite())
    clean_ref = load_clean_reference_facility()
    bench_ref = load_benchmark_facility()

    clean_model, clean_proj = ir_to_threagile_model(clean_ref)
    bench_model, bench_proj = ir_to_threagile_model(bench_ref)
    clean_risks = evaluate_threagile_rules(clean_model)
    bench_risks = evaluate_threagile_rules(bench_model)

    return {
        "rand_38_mwav_coverage": score_threagile_rand_coverage(rand_vectors),
        "sabotage_36_case_score": score_threagile_sabotage_suite(sabotage_cases),
        "reference_facility_projection": {
            "clean_reference": {
                "facility_id": clean_ref.facility_id,
                "total_risks": len(clean_risks),
                "high_signal_rules": sorted(
                    {r.rule_id for r in clean_risks if r.rule_id in HIGH_SIGNAL_SECURITY_RULES}
                ),
                "lossy_projection": clean_proj.model_dump(),
            },
            "benchmark_facility_12_gaps": {
                "facility_id": bench_ref.facility_id,
                "total_risks": len(bench_risks),
                "high_signal_rules": sorted(
                    {r.rule_id for r in bench_risks if r.rule_id in HIGH_SIGNAL_SECURITY_RULES}
                ),
                "new_risks_vs_clean_count": len(
                    {r.synthetic_id for r in bench_risks} - {r.synthetic_id for r in clean_risks}
                ),
                "lossy_projection": bench_proj.model_dump(),
            },
        },
    }


__all__ = [
    "ALL_42_RULE_EVALUATORS",
    "HIGH_SIGNAL_SECURITY_RULES",
    "LossyProjectionReport",
    "THREAGILE_CAPABILITY_BOUNDARY",
    "THREAGILE_TO_RAND_MWAV_MAP",
    "ThreagileRisk",
    "ThreagileRuleMeta",
    "evaluate_threagile_rules",
    "ir_to_threagile_model",
    "ir_to_threagile_yaml",
    "load_threagile_rule_catalog",
    "load_threagile_schema",
    "load_threagile_technologies",
    "run_full_threagile_baseline",
    "score_threagile_rand_coverage",
    "score_threagile_sabotage_suite",
    "validate_threagile_model_against_schema",
]
