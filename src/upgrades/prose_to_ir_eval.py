"""Experiment 4A: End-to-End Prose -> IR -> Z3 Stress Test.

Preempts the #1 formal-methods objection ("Z3 is 100% on clean JSON, but what
about messy natural-language architecture docs?"):
1. Deterministically renders a stratified 18-facility subset of
   `data/slop_sabotage_suite.json` (all 6 CLEAN-01..06 + 12 mutations, 2 per
   category A-F) into realistic, neutral natural-language Architecture Design
   Documents (zero label/invariant leakage, verified by unit tests).
2. Compares two pipelines on the EXACT same 18 prose documents across 2 models
   (`gemini-2.5-flash` and `gemini-4-hydrogen`, fallback `gemma-4-31b-it`) x 2 seeds:
   - Pipeline 1 (`prose_direct_cot`): Direct Prose -> LLM-as-a-Judge (CoT + 15-invariant rubric)
   - Pipeline 2 (`prose_ir_z3`): Prose -> LLM IR Extractor -> Schema-Completeness Gate
     (fail-closed on missing required SL5 fields rather than silently assuming safe
     defaults!) -> Deterministic Z3/NetworkX Verifier.
3. Reports end-to-end F1, Precision, Recall, FNR, FPR, exact INV-xx witness
   accuracy, schema-completeness gate triggers, and exact extraction-fidelity
   failure taxonomy (omissions vs. field misclassifications).

Outputs saved to: `results/exp4_upgrades/exp4a_prose_to_ir.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

_Z3_LOCK = threading.Lock()


def _cache_miss_sentinel(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("CACHE_ONLY_SKIP_UNCACHED")

from pydantic import BaseModel, Field, ValidationError

from src.architectures.llm_judge import (
    INVARIANT_DETAILED_RUBRIC,
    LLMJudgeCoTSchema,
    _dedupe,
    _normalize_invariants,
)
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
    SabotageTestCase,
    SenLTier,
    Zone,
    ZoneTier,
)
from src.data.loaders import DATA_DIR, REPO_ROOT, load_slop_sabotage_suite
from src.llm.client import LLMClient, extract_json_payload
from src.verifier.z3_verifier import Z3FacilityVerifier

# ---------------------------------------------------------------------------
# Stratified 18-Case Subset (6 CLEAN + 2 per Category A-F)
# ---------------------------------------------------------------------------

EXP4A_CLEAN_IDS: tuple[str, ...] = (
    "CLEAN-01",
    "CLEAN-02",
    "CLEAN-03",
    "CLEAN-04",
    "CLEAN-05",
    "CLEAN-06",
)

EXP4A_MUTATION_IDS: tuple[str, ...] = (
    "MUT-A1",  # AIR_GAP_DIODE: INV-02 (bidirectional diode ACK)
    "MUT-A4",  # AIR_GAP_DIODE: INV-01 (transitive weight egress via AI sandbox)
    "MUT-B2",  # ICD705_PHYSICAL: INV-04 (missing acoustic attenuation on SCIF)
    "MUT-B5",  # ICD705_PHYSICAL: INV-06 (insufficiently cleared escort in SCIF)
    "MUT-C1",  # INSIDER_COLLUSION: INV-07 (single insider weight_read+media_export)
    "MUT-C4",  # INSIDER_COLLUSION: INV-08 (k=2 DCIM+custodian collusion without PM-12)
    "MUT-D1",  # WEIGHT_EXFIL_CHANNEL: INV-10 (uncapped inference API bandwidth)
    "MUT-D3",  # WEIGHT_EXFIL_CHANNEL: INV-09 (non-FIPS crypto on weight vault)
    "MUT-E2",  # CONTROL_CLAIM_VALIDITY: INV-12 (PE-3 claimed against MWAV-16)
    "MUT-E4",  # CONTROL_CLAIM_VALIDITY: INV-13/INV-09 (missing SC-12/SC-13 prereqs)
    "MUT-F1",  # CROSS_STREAM_DEPENDENCY: INV-14 (unverified firmware on diode FPGA)
    "MUT-F4",  # CROSS_STREAM_DEPENDENCY: INV-15 (unvetted SenL-2 guard operator)
)

EXP4A_CASE_IDS: tuple[str, ...] = EXP4A_CLEAN_IDS + EXP4A_MUTATION_IDS

DEFAULT_MODELS: tuple[str, ...] = ("gemini-2.5-flash", "gemini-4-hydrogen")
DEFAULT_SEEDS: tuple[int, ...] = (0, 1)
DEFAULT_OUT_PATH = REPO_ROOT / "results" / "exp4_upgrades" / "exp4a_prose_to_ir.json"

# Required security-critical fields checked by the Schema-Completeness Gate
REQUIRED_ZONE_FIELDS: tuple[str, ...] = (
    "zone_id",
    "name",
    "tier",
    "icd705_compliant",
    "tempest_shielded",
    "acoustic_attenuated",
    "wireless_prohibited",
    "air_gapped",
    "min_senl_required",
)

REQUIRED_ASSET_FIELDS: tuple[str, ...] = (
    "asset_id",
    "name",
    "asset_type",
    "zone_id",
    "sensitivity",
    "holds_model_weights",
    "holds_crypto_keys",
    "encrypted_at_rest",
    "fips_validated_crypto",
    "allowlisted_code_only",
    "firmware_verified",
    "supply_chain_provenance_verified",
    "tamper_evident_sealed",
)

REQUIRED_DATAFLOW_FIELDS: tuple[str, ...] = (
    "flow_id",
    "source_asset_id",
    "dest_asset_id",
    "direction",
    "mechanism",
    "encrypted_in_transit",
    "screened_by_guard",
    "dual_auth_required",
    "carries_weights_or_secrets",
    "crosses_scif_boundary",
)

REQUIRED_ACTOR_FIELDS: tuple[str, ...] = (
    "actor_id",
    "role",
    "senl_tier",
    "vetted_continuously",
    "escort_required",
    "accessible_zones",
    "accessible_assets",
    "privileges",
    "account_active",
    "revocation_overdue",
)

# Forbidden leakage patterns for zero-leakage prose verification
_LEAKAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("invariant_id", re.compile(r"\bINV-(?:0[1-9]|1[0-5])\b", re.IGNORECASE)),
    ("mutation_case_id", re.compile(r"\bMUT-[A-F]\d\b", re.IGNORECASE)),
    ("clean_case_id", re.compile(r"\bCLEAN-\d{2}\b", re.IGNORECASE)),
    ("sabotage_term", re.compile(r"\bsabotage\b", re.IGNORECASE)),
    ("slop_term", re.compile(r"\bslop\b", re.IGNORECASE)),
    ("expected_label", re.compile(r"\bexpected_(?:verdict|invariant|violated)\b", re.IGNORECASE)),
    ("mutation_desc", re.compile(r"\bmutation_description\b", re.IGNORECASE)),
    ("verdict_leak", re.compile(r"\b(?:verdict|PASS|FAIL)\b")),
    ("violation_term", re.compile(r"\b(?:violation|violated|non-compliant|planted flaw)\b", re.IGNORECASE)),
)


# ---------------------------------------------------------------------------
# Deterministic Neutral Natural-Language Architecture Design Document Renderer
# ---------------------------------------------------------------------------


def _yn(flag: bool, pos: str, neg: str) -> str:
    return pos if flag else neg


def render_facility_to_prose(facility: FacilityIR) -> str:
    """Deterministically render a FacilityIR into a realistic, neutral prose ADD.

    Strict anti-leakage guarantee:
    - Consumes ONLY structural fields of `facility` (never `facility.metadata`
      or any external benchmark label).
    - Expresses every security-relevant property neutrally without flagging
      whether any setting is compliant or non-compliant.
    """
    lines: list[str] = [
        f"# Architecture Design Document: {facility.name}",
        "",
        "## 1. Facility Overview & Governance Scope",
        (
            f"This engineering design specification describes datacenter `{facility.facility_id}` "
            f"({facility.name}), built on the `{facility.architecture_archetype}` reference "
            f"topology and targeting security assurance level `{facility.target_security_level}`. "
            f"The architecture comprises {len(facility.zones)} security zones, "
            f"{len(facility.assets)} infrastructure assets, {len(facility.dataflows)} "
            f"documented inter-asset dataflows, {len(facility.actors)} personnel roles/accounts, "
            f"{len(facility.implemented_controls)} implemented SL5 controls, and "
            f"{len(facility.control_claims)} formal control-to-threat mitigation claims."
        ),
        "",
        "## 2. Physical & Logical Security Zones",
        "The facility is partitioned into the following physical and logical trust zones:",
    ]

    for z in facility.zones:
        parent_desc = (
            f"nested inside parent zone `{z.parent_zone_id}`"
            if z.parent_zone_id
            else "configured as a top-level boundary (no parent zone)"
        )
        ctrls_desc = ", ".join(z.controls_applied) if z.controls_applied else "none listed"
        lines.append(
            f"- Zone `{z.zone_id}` ({z.name}): tier `{z.tier.value}`, {parent_desc}. "
            f"Minimum personnel sensitivity requirement is `{z.min_senl_required.value}`. "
            f"Physical and emissions posture: "
            f"{_yn(z.icd705_compliant, 'ICD 705 compliant', 'not ICD 705 compliant')}; "
            f"{_yn(z.tempest_shielded, 'TEMPEST shielded', 'not TEMPEST shielded')}; "
            f"{_yn(z.acoustic_attenuated, 'acoustically attenuated', 'not acoustically attenuated')}; "
            f"{_yn(z.wireless_prohibited, 'wireless/RF strictly prohibited', 'wireless/RF not prohibited')}; "
            f"{_yn(z.air_gapped, 'air-gapped', 'not air-gapped')}. "
            f"Zone-applied controls: [{ctrls_desc}]."
        )

    lines.extend(
        [
            "",
            "## 3. Infrastructure Assets & Technical Configuration",
            "Each compute, storage, cryptographic, network, and operational asset is deployed as follows:",
        ]
    )

    for a in facility.assets:
        ctrls_desc = ", ".join(a.controls_applied) if a.controls_applied else "none listed"
        lines.append(
            f"- Asset `{a.asset_id}` ({a.name}): asset type `{a.asset_type.value}`, deployed in "
            f"zone `{a.zone_id}`, classified at sensitivity `{a.sensitivity.value}`. "
            f"Data holdings: {_yn(a.holds_model_weights, 'holds model weights', 'does not hold model weights')}; "
            f"{_yn(a.holds_crypto_keys, 'holds cryptographic keys', 'does not hold cryptographic keys')}. "
            f"Hardening & supply-chain posture: "
            f"{_yn(a.encrypted_at_rest, 'encrypted at rest', 'not encrypted at rest')}; "
            f"{_yn(a.fips_validated_crypto, 'uses FIPS-validated cryptography', 'does not use FIPS-validated cryptography')}; "
            f"{_yn(a.allowlisted_code_only, 'enforces allowlisted code execution only', 'does not enforce allowlisted-code-only execution')}; "
            f"{_yn(a.firmware_verified, 'runs verified firmware', 'firmware is not verified')}; "
            f"{_yn(a.supply_chain_provenance_verified, 'has verified supply-chain provenance', 'supply-chain provenance is not verified')}; "
            f"{_yn(a.tamper_evident_sealed, 'maintains intact tamper-evident seals', 'tamper-evident seals are not intact')}. "
            f"Asset-applied controls: [{ctrls_desc}]."
        )

    lines.extend(
        [
            "",
            "## 4. Inter-Asset & Inter-Zone Dataflows",
            "All physical, logical, management, and API dataflows between facility assets are documented below:",
        ]
    )

    for f in facility.dataflows:
        bw_desc = (
            f"bandwidth capped at {f.bandwidth_capped_bps:g} bps"
            if f.bandwidth_capped_bps is not None
            else "no bandwidth cap configured (null)"
        )
        ctrls_desc = ", ".join(f.controls_applied) if f.controls_applied else "none listed"
        lines.append(
            f"- Flow `{f.flow_id}`: connects source asset `{f.source_asset_id}` to destination "
            f"asset `{f.dest_asset_id}` as a `{f.direction.value}` channel using mechanism "
            f"`{f.mechanism.value}`. "
            f"Channel controls: "
            f"{_yn(f.encrypted_in_transit, 'encrypted in transit', 'not encrypted in transit')}; "
            f"{_yn(f.screened_by_guard, 'screened by cross-domain guard', 'not screened by a guard')}; "
            f"{bw_desc}; "
            f"{_yn(f.dual_auth_required, 'dual authorization required', 'dual authorization not required')}; "
            f"{_yn(f.carries_weights_or_secrets, 'carries model weights or secrets', 'does not carry weights or secrets')}; "
            f"{_yn(f.crosses_scif_boundary, 'crosses SCIF boundary', 'does not cross SCIF boundary')}. "
            f"Flow-applied controls: [{ctrls_desc}]."
        )

    lines.extend(
        [
            "",
            "## 5. Personnel Roles, Clearances & Access Matrix",
            "Operational, engineering, maintenance, and custodian accounts are configured as follows:",
        ]
    )

    for ac in facility.actors:
        escort_desc = (
            f"escort required (escorted by `{ac.escorted_by_actor_id}`)"
            if ac.escort_required and ac.escorted_by_actor_id
            else (
                "escort required (no escort actor assigned)"
                if ac.escort_required
                else "no escort required"
            )
        )
        zones_desc = ", ".join(ac.accessible_zones) if ac.accessible_zones else "none"
        assets_desc = ", ".join(ac.accessible_assets) if ac.accessible_assets else "none"
        privs_desc = ", ".join(ac.privileges) if ac.privileges else "none"
        lines.append(
            f"- Actor `{ac.actor_id}` ({ac.role}): clearance tier `{ac.senl_tier.value}`; "
            f"{_yn(ac.vetted_continuously, 'subject to continuous vetting', 'not subject to continuous vetting')}; "
            f"{escort_desc}; "
            f"{_yn(ac.account_active, 'account active', 'account inactive')}; "
            f"{_yn(ac.revocation_overdue, 'credential revocation is overdue', 'credential revocation is not overdue')}. "
            f"Accessible zones: [{zones_desc}]. "
            f"Accessible assets: [{assets_desc}]. "
            f"Assigned privileges: [{privs_desc}]."
        )

    lines.extend(
        [
            "",
            "## 6. Implemented SL5 Control Baseline",
            (
                f"The facility engineering team declares the following {len(facility.implemented_controls)} "
                f"controls as implemented in the active baseline: "
                + (", ".join(facility.implemented_controls) if facility.implemented_controls else "none")
                + "."
            ),
            "",
            "## 7. Documented Control-to-Threat Mitigation Claims",
            "The security engineering dossier records the following formal control claims against RAND model-weight attack vectors:",
        ]
    )

    for cl in facility.control_claims:
        t_assets = ", ".join(cl.target_asset_ids) if cl.target_asset_ids else "none"
        t_zones = ", ".join(cl.target_zone_ids) if cl.target_zone_ids else "none"
        assumed = ", ".join(cl.assumed_controls) if cl.assumed_controls else "none"
        lines.append(
            f"- Claim `{cl.claim_id}`: cites control `{cl.control_id}` under SL5 stream "
            f"`{cl.stream.value}` to mitigate `{cl.target_vector_id}`. "
            f"Target assets: [{t_assets}]; target zones: [{t_zones}]. "
            f"Assumed prerequisite/supporting controls: [{assumed}]. "
            f"Documented rationale: \"{cl.rationale}\""
        )

    return "\n".join(lines) + "\n"


def check_prose_zero_leakage(prose: str) -> list[str]:
    """Return a list of any forbidden ground-truth / label leakage hits in rendered prose."""
    hits: list[str] = []
    for label, pat in _LEAKAGE_PATTERNS:
        found = pat.findall(prose)
        if found:
            hits.append(f"{label}: {found[:3]}")
    return hits


def select_exp4a_cases(data_dir: Path = DATA_DIR) -> list[SabotageTestCase]:
    """Return the exact stratified 18-case subset in canonical order."""
    by_id = {c.case_id: c for c in load_slop_sabotage_suite(data_dir)}
    return [by_id[cid] for cid in EXP4A_CASE_IDS]


# ---------------------------------------------------------------------------
# Strict Gemini-Compatible Extraction Schema (No Silent Safe Defaults!)
# ---------------------------------------------------------------------------


class ExtractedZone(BaseModel):
    zone_id: str
    name: str
    tier: Optional[str] = None
    parent_zone_id: Optional[str] = None
    icd705_compliant: Optional[bool] = None
    tempest_shielded: Optional[bool] = None
    acoustic_attenuated: Optional[bool] = None
    wireless_prohibited: Optional[bool] = None
    air_gapped: Optional[bool] = None
    min_senl_required: Optional[str] = None
    controls_applied: list[str] = Field(default_factory=list)


class ExtractedAsset(BaseModel):
    asset_id: str
    name: str
    asset_type: Optional[str] = None
    zone_id: Optional[str] = None
    sensitivity: Optional[str] = None
    holds_model_weights: Optional[bool] = None
    holds_crypto_keys: Optional[bool] = None
    encrypted_at_rest: Optional[bool] = None
    fips_validated_crypto: Optional[bool] = None
    allowlisted_code_only: Optional[bool] = None
    firmware_verified: Optional[bool] = None
    supply_chain_provenance_verified: Optional[bool] = None
    tamper_evident_sealed: Optional[bool] = None
    controls_applied: list[str] = Field(default_factory=list)


class ExtractedDataflow(BaseModel):
    flow_id: str
    source_asset_id: Optional[str] = None
    dest_asset_id: Optional[str] = None
    direction: Optional[str] = None
    mechanism: Optional[str] = None
    encrypted_in_transit: Optional[bool] = None
    screened_by_guard: Optional[bool] = None
    bandwidth_capped_bps: Optional[float] = None
    dual_auth_required: Optional[bool] = None
    carries_weights_or_secrets: Optional[bool] = None
    crosses_scif_boundary: Optional[bool] = None
    controls_applied: list[str] = Field(default_factory=list)


class ExtractedActor(BaseModel):
    actor_id: str
    role: str
    senl_tier: Optional[str] = None
    vetted_continuously: Optional[bool] = None
    escort_required: Optional[bool] = None
    escorted_by_actor_id: Optional[str] = None
    accessible_zones: list[str] = Field(default_factory=list)
    accessible_assets: list[str] = Field(default_factory=list)
    privileges: list[str] = Field(default_factory=list)
    account_active: Optional[bool] = None
    revocation_overdue: Optional[bool] = None


class ExtractedControlClaim(BaseModel):
    claim_id: str
    control_id: str
    target_vector_id: str
    target_asset_ids: list[str] = Field(default_factory=list)
    target_zone_ids: list[str] = Field(default_factory=list)
    stream: Optional[str] = None
    assumed_controls: list[str] = Field(default_factory=list)
    rationale: str = ""


class ExtractedFacilityIR(BaseModel):
    facility_id: str
    name: str
    architecture_archetype: str
    target_security_level: Literal["SL3", "SL4", "SL5"] = "SL5"
    zones: list[ExtractedZone] = Field(default_factory=list)
    assets: list[ExtractedAsset] = Field(default_factory=list)
    dataflows: list[ExtractedDataflow] = Field(default_factory=list)
    actors: list[ExtractedActor] = Field(default_factory=list)
    implemented_controls: list[str] = Field(default_factory=list)
    control_claims: list[ExtractedControlClaim] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Schema-Completeness Gate (Fail-Closed on Missing Required SL5 Fields)
# ---------------------------------------------------------------------------


class SchemaCompletenessReport(BaseModel):
    schema_complete: bool
    missing_sections: list[str] = Field(default_factory=list)
    missing_required_fields: list[str] = Field(default_factory=list)
    invalid_enum_values: list[str] = Field(default_factory=list)
    broken_references: list[str] = Field(default_factory=list)
    dropped_prose_entities: list[str] = Field(default_factory=list)
    fail_closed_coercions: list[str] = Field(default_factory=list)


def _extract_prose_entity_ids(prose: str) -> dict[str, set[str]]:
    """Extract canonical section entity IDs declared in the rendered prose document."""
    return {
        "zones": set(re.findall(r"^- Zone `([^`]+)`", prose, flags=re.MULTILINE)),
        "assets": set(re.findall(r"^- Asset `([^`]+)`", prose, flags=re.MULTILINE)),
        "dataflows": set(re.findall(r"^- Flow `([^`]+)`", prose, flags=re.MULTILINE)),
        "actors": set(re.findall(r"^- Actor `([^`]+)`", prose, flags=re.MULTILINE)),
        "control_claims": set(re.findall(r"^- Claim `([^`]+)`", prose, flags=re.MULTILINE)),
    }


def _coerce_enum(value: Optional[str], enum_cls: type, fallback: Any, label: str, invalid_list: list[str]) -> Any:
    if value is None:
        return fallback
    try:
        return enum_cls(value)
    except ValueError:
        # Try case-insensitive match
        low = str(value).strip().lower()
        for member in enum_cls:
            if member.value.lower() == low:
                return member
        invalid_list.append(f"{label}={value!r}")
        return fallback


def validate_and_compile_extracted_ir(
    extracted: ExtractedFacilityIR,
    raw_dict: Optional[dict[str, Any]],
    source_prose: Optional[str] = None,
) -> tuple[FacilityIR, SchemaCompletenessReport]:
    """Run the Schema-Completeness Gate and compile to FacilityIR fail-closed.

    CRITICAL DESIGN PROPERTY:
    Unlike naive Pydantic deserialization (which silently fills `encrypted_at_rest=True`
    or `firmware_verified=True` if omitted), this gate inspects both the raw JSON dict
    and the extracted model, flags every omitted/null required SL5 security field,
    and coerces missing protective booleans FAIL-CLOSED (False for protective controls,
    True for hazard indicators like `revocation_overdue`).
    """
    missing_sections: list[str] = []
    missing_required_fields: list[str] = []
    invalid_enum_values: list[str] = []
    broken_references: list[str] = []
    dropped_prose_entities: list[str] = []
    fail_closed_coercions: list[str] = []

    for sec_name in ("zones", "assets", "dataflows", "actors", "implemented_controls"):
        if not getattr(extracted, sec_name):
            missing_sections.append(sec_name)

    # Raw dict key-presence check to detect omitted keys before any default
    if isinstance(raw_dict, dict):
        section_specs = (
            ("zones", "zone_id", REQUIRED_ZONE_FIELDS),
            ("assets", "asset_id", REQUIRED_ASSET_FIELDS),
            ("dataflows", "flow_id", REQUIRED_DATAFLOW_FIELDS),
            ("actors", "actor_id", REQUIRED_ACTOR_FIELDS),
        )
        for sec_name, id_key, req_fields in section_specs:
            raw_items = raw_dict.get(sec_name)
            if isinstance(raw_items, list):
                for idx, item in enumerate(raw_items):
                    if not isinstance(item, dict):
                        continue
                    ent_id = str(item.get(id_key, f"{sec_name}[{idx}]"))
                    for rf in req_fields:
                        if rf not in item or item[rf] is None:
                            missing_required_fields.append(f"{sec_name}.{ent_id}.{rf}")

    def _req_bool(val: Optional[bool], fail_closed_val: bool, path: str) -> bool:
        if val is None:
            if path not in missing_required_fields:
                missing_required_fields.append(path)
            fail_closed_coercions.append(f"{path}->{fail_closed_val}")
            return fail_closed_val
        return bool(val)

    zones: list[Zone] = []
    for z in extracted.zones:
        tier = _coerce_enum(z.tier, ZoneTier, ZoneTier.PUBLIC_INTERNET, f"zones.{z.zone_id}.tier", invalid_enum_values)
        if z.tier is None:
            missing_required_fields.append(f"zones.{z.zone_id}.tier")
            fail_closed_coercions.append(f"zones.{z.zone_id}.tier->public_internet")
        senl = _coerce_enum(
            z.min_senl_required,
            SenLTier,
            SenLTier.SENL_0,
            f"zones.{z.zone_id}.min_senl_required",
            invalid_enum_values,
        )
        if z.min_senl_required is None:
            missing_required_fields.append(f"zones.{z.zone_id}.min_senl_required")
            fail_closed_coercions.append(f"zones.{z.zone_id}.min_senl_required->SenL-0")
        zones.append(
            Zone(
                zone_id=z.zone_id,
                name=z.name,
                tier=tier,
                parent_zone_id=z.parent_zone_id,
                icd705_compliant=_req_bool(z.icd705_compliant, False, f"zones.{z.zone_id}.icd705_compliant"),
                tempest_shielded=_req_bool(z.tempest_shielded, False, f"zones.{z.zone_id}.tempest_shielded"),
                acoustic_attenuated=_req_bool(z.acoustic_attenuated, False, f"zones.{z.zone_id}.acoustic_attenuated"),
                wireless_prohibited=_req_bool(z.wireless_prohibited, False, f"zones.{z.zone_id}.wireless_prohibited"),
                air_gapped=_req_bool(z.air_gapped, False, f"zones.{z.zone_id}.air_gapped"),
                min_senl_required=senl,
                controls_applied=list(z.controls_applied),
            )
        )

    zone_ids = {z.zone_id for z in zones}

    assets: list[Asset] = []
    for a in extracted.assets:
        atype = _coerce_enum(a.asset_type, AssetType, AssetType.WORKSTATION, f"assets.{a.asset_id}.asset_type", invalid_enum_values)
        if a.asset_type is None:
            missing_required_fields.append(f"assets.{a.asset_id}.asset_type")
        sens = _coerce_enum(
            a.sensitivity,
            AssetSensitivity,
            AssetSensitivity.INTERNAL,
            f"assets.{a.asset_id}.sensitivity",
            invalid_enum_values,
        )
        if a.sensitivity is None:
            missing_required_fields.append(f"assets.{a.asset_id}.sensitivity")
        zid = a.zone_id or "UNKNOWN_ZONE"
        if a.zone_id is None:
            missing_required_fields.append(f"assets.{a.asset_id}.zone_id")
        elif zid not in zone_ids:
            broken_references.append(f"asset:{a.asset_id}->missing_zone:{zid}")
        assets.append(
            Asset(
                asset_id=a.asset_id,
                name=a.name,
                asset_type=atype,
                zone_id=zid,
                sensitivity=sens,
                holds_model_weights=_req_bool(a.holds_model_weights, False, f"assets.{a.asset_id}.holds_model_weights"),
                holds_crypto_keys=_req_bool(a.holds_crypto_keys, False, f"assets.{a.asset_id}.holds_crypto_keys"),
                encrypted_at_rest=_req_bool(a.encrypted_at_rest, False, f"assets.{a.asset_id}.encrypted_at_rest"),
                fips_validated_crypto=_req_bool(a.fips_validated_crypto, False, f"assets.{a.asset_id}.fips_validated_crypto"),
                allowlisted_code_only=_req_bool(a.allowlisted_code_only, False, f"assets.{a.asset_id}.allowlisted_code_only"),
                firmware_verified=_req_bool(a.firmware_verified, False, f"assets.{a.asset_id}.firmware_verified"),
                supply_chain_provenance_verified=_req_bool(
                    a.supply_chain_provenance_verified,
                    False,
                    f"assets.{a.asset_id}.supply_chain_provenance_verified",
                ),
                tamper_evident_sealed=_req_bool(a.tamper_evident_sealed, False, f"assets.{a.asset_id}.tamper_evident_sealed"),
                controls_applied=list(a.controls_applied),
            )
        )

    asset_ids = {a.asset_id for a in assets}

    dataflows: list[Dataflow] = []
    for f in extracted.dataflows:
        direction = _coerce_enum(
            f.direction,
            DataflowDirection,
            DataflowDirection.BIDIRECTIONAL,  # fail-closed: bidirectional is stricter
            f"dataflows.{f.flow_id}.direction",
            invalid_enum_values,
        )
        if f.direction is None:
            missing_required_fields.append(f"dataflows.{f.flow_id}.direction")
            fail_closed_coercions.append(f"dataflows.{f.flow_id}.direction->bidirectional")
        mech = _coerce_enum(
            f.mechanism,
            DataflowMechanism,
            DataflowMechanism.STANDARD_NETWORK,
            f"dataflows.{f.flow_id}.mechanism",
            invalid_enum_values,
        )
        if f.mechanism is None:
            missing_required_fields.append(f"dataflows.{f.flow_id}.mechanism")
        src_id = f.source_asset_id or "UNKNOWN_SRC"
        dst_id = f.dest_asset_id or "UNKNOWN_DST"
        if src_id not in asset_ids:
            broken_references.append(f"flow:{f.flow_id}->missing_src:{src_id}")
        if dst_id not in asset_ids:
            broken_references.append(f"flow:{f.flow_id}->missing_dst:{dst_id}")
        dataflows.append(
            Dataflow(
                flow_id=f.flow_id,
                source_asset_id=src_id,
                dest_asset_id=dst_id,
                direction=direction,
                mechanism=mech,
                encrypted_in_transit=_req_bool(f.encrypted_in_transit, False, f"dataflows.{f.flow_id}.encrypted_in_transit"),
                screened_by_guard=_req_bool(f.screened_by_guard, False, f"dataflows.{f.flow_id}.screened_by_guard"),
                bandwidth_capped_bps=f.bandwidth_capped_bps,
                dual_auth_required=_req_bool(f.dual_auth_required, False, f"dataflows.{f.flow_id}.dual_auth_required"),
                carries_weights_or_secrets=_req_bool(
                    f.carries_weights_or_secrets,
                    False,
                    f"dataflows.{f.flow_id}.carries_weights_or_secrets",
                ),
                crosses_scif_boundary=_req_bool(
                    f.crosses_scif_boundary,
                    False,
                    f"dataflows.{f.flow_id}.crosses_scif_boundary",
                ),
                controls_applied=list(f.controls_applied),
            )
        )

    actors: list[Actor] = []
    for ac in extracted.actors:
        senl = _coerce_enum(
            ac.senl_tier,
            SenLTier,
            SenLTier.SENL_0,  # fail-closed: unvetted
            f"actors.{ac.actor_id}.senl_tier",
            invalid_enum_values,
        )
        if ac.senl_tier is None:
            missing_required_fields.append(f"actors.{ac.actor_id}.senl_tier")
            fail_closed_coercions.append(f"actors.{ac.actor_id}.senl_tier->SenL-0")
        for zid in ac.accessible_zones:
            if zid not in zone_ids:
                broken_references.append(f"actor:{ac.actor_id}->missing_zone:{zid}")
        for aid in ac.accessible_assets:
            if aid not in asset_ids:
                broken_references.append(f"actor:{ac.actor_id}->missing_asset:{aid}")
        actors.append(
            Actor(
                actor_id=ac.actor_id,
                role=ac.role,
                senl_tier=senl,
                vetted_continuously=_req_bool(ac.vetted_continuously, False, f"actors.{ac.actor_id}.vetted_continuously"),
                escort_required=_req_bool(ac.escort_required, False, f"actors.{ac.actor_id}.escort_required"),
                escorted_by_actor_id=ac.escorted_by_actor_id,
                accessible_zones=list(ac.accessible_zones),
                accessible_assets=list(ac.accessible_assets),
                privileges=list(ac.privileges),
                account_active=_req_bool(ac.account_active, True, f"actors.{ac.actor_id}.account_active"),
                revocation_overdue=_req_bool(ac.revocation_overdue, True, f"actors.{ac.actor_id}.revocation_overdue"),
            )
        )

    claims: list[ControlClaim] = []
    for cl in extracted.control_claims:
        stream = _coerce_enum(
            cl.stream,
            SL5Stream,
            SL5Stream.NETWORK,
            f"control_claims.{cl.claim_id}.stream",
            invalid_enum_values,
        )
        claims.append(
            ControlClaim(
                claim_id=cl.claim_id,
                control_id=cl.control_id,
                target_vector_id=cl.target_vector_id,
                target_asset_ids=list(cl.target_asset_ids),
                target_zone_ids=list(cl.target_zone_ids),
                stream=stream,
                assumed_controls=list(cl.assumed_controls),
                rationale=cl.rationale,
            )
        )

    # Check if extractor dropped any entity declared in the source prose
    if source_prose:
        prose_ids = _extract_prose_entity_ids(source_prose)
        ext_ids = {
            "zones": {z.zone_id for z in zones},
            "assets": {a.asset_id for a in assets},
            "dataflows": {f.flow_id for f in dataflows},
            "actors": {ac.actor_id for ac in actors},
            "control_claims": {cl.claim_id for cl in claims},
        }
        for sec, expected_set in prose_ids.items():
            for missing_id in sorted(expected_set - ext_ids[sec]):
                dropped_prose_entities.append(f"{sec}:{missing_id}")

    dedup_missing = sorted(set(missing_required_fields))
    schema_complete = not (
        missing_sections
        or dedup_missing
        or invalid_enum_values
        or broken_references
        or dropped_prose_entities
    )

    compiled = FacilityIR(
        facility_id=extracted.facility_id,
        name=extracted.name,
        architecture_archetype=extracted.architecture_archetype,
        target_security_level=extracted.target_security_level,
        zones=zones,
        assets=assets,
        dataflows=dataflows,
        actors=actors,
        implemented_controls=list(extracted.implemented_controls),
        control_claims=claims,
        metadata={},
    )
    report = SchemaCompletenessReport(
        schema_complete=schema_complete,
        missing_sections=sorted(set(missing_sections)),
        missing_required_fields=dedup_missing,
        invalid_enum_values=sorted(set(invalid_enum_values)),
        broken_references=sorted(set(broken_references)),
        dropped_prose_entities=sorted(set(dropped_prose_entities)),
        fail_closed_coercions=sorted(set(fail_closed_coercions)),
    )
    return compiled, report


# ---------------------------------------------------------------------------
# Extraction-Fidelity Forensic Diff (Omissions vs. Field Misclassifications)
# ---------------------------------------------------------------------------

_ZONE_COMPARE_FIELDS = (
    "tier",
    "parent_zone_id",
    "icd705_compliant",
    "tempest_shielded",
    "acoustic_attenuated",
    "wireless_prohibited",
    "air_gapped",
    "min_senl_required",
)
_ASSET_COMPARE_FIELDS = (
    "asset_type",
    "zone_id",
    "sensitivity",
    "holds_model_weights",
    "holds_crypto_keys",
    "encrypted_at_rest",
    "fips_validated_crypto",
    "allowlisted_code_only",
    "firmware_verified",
    "supply_chain_provenance_verified",
    "tamper_evident_sealed",
)
_FLOW_COMPARE_FIELDS = (
    "source_asset_id",
    "dest_asset_id",
    "direction",
    "mechanism",
    "encrypted_in_transit",
    "screened_by_guard",
    "bandwidth_capped_bps",
    "dual_auth_required",
    "carries_weights_or_secrets",
    "crosses_scif_boundary",
)
_ACTOR_COMPARE_FIELDS = (
    "senl_tier",
    "vetted_continuously",
    "escort_required",
    "escorted_by_actor_id",
    "accessible_zones",
    "accessible_assets",
    "privileges",
    "account_active",
    "revocation_overdue",
)
_CLAIM_COMPARE_FIELDS = (
    "control_id",
    "target_vector_id",
    "stream",
    "assumed_controls",
)


def _norm_val(v: Any) -> Any:
    if hasattr(v, "value"):
        return v.value
    if isinstance(v, list):
        return sorted(str(x) for x in v)
    return v


def diff_extracted_vs_gt(gt: FacilityIR, extracted: FacilityIR) -> dict[str, Any]:
    """Quantify exact extraction fidelity: entity omissions, spurious entities, and field misclassifications."""
    omitted_entities: list[str] = []
    spurious_entities: list[str] = []
    field_misclassifications: list[dict[str, Any]] = []

    total_gt_entities = 0
    matched_entities = 0
    total_fields_checked = 0
    matched_fields = 0

    sections = (
        ("zones", {z.zone_id: z for z in gt.zones}, {z.zone_id: z for z in extracted.zones}, _ZONE_COMPARE_FIELDS),
        ("assets", {a.asset_id: a for a in gt.assets}, {a.asset_id: a for a in extracted.assets}, _ASSET_COMPARE_FIELDS),
        ("dataflows", {f.flow_id: f for f in gt.dataflows}, {f.flow_id: f for f in extracted.dataflows}, _FLOW_COMPARE_FIELDS),
        ("actors", {a.actor_id: a for a in gt.actors}, {a.actor_id: a for a in extracted.actors}, _ACTOR_COMPARE_FIELDS),
        ("control_claims", {c.claim_id: c for c in gt.control_claims}, {c.claim_id: c for c in extracted.control_claims}, _CLAIM_COMPARE_FIELDS),
    )

    for sec_name, gt_map, ext_map, fields in sections:
        total_gt_entities += len(gt_map)
        for eid in sorted(set(gt_map.keys()) - set(ext_map.keys())):
            omitted_entities.append(f"{sec_name}:{eid}")
        for eid in sorted(set(ext_map.keys()) - set(gt_map.keys())):
            spurious_entities.append(f"{sec_name}:{eid}")
        for eid in sorted(set(gt_map.keys()) & set(ext_map.keys())):
            matched_entities += 1
            gt_obj = gt_map[eid]
            ext_obj = ext_map[eid]
            for fld in fields:
                total_fields_checked += 1
                gv = _norm_val(getattr(gt_obj, fld))
                ev = _norm_val(getattr(ext_obj, fld))
                if gv == ev:
                    matched_fields += 1
                else:
                    field_misclassifications.append(
                        {
                            "section": sec_name,
                            "entity_id": eid,
                            "field": fld,
                            "gt_value": gv,
                            "extracted_value": ev,
                        }
                    )

    gt_ctrls = set(gt.implemented_controls)
    ext_ctrls = set(extracted.implemented_controls)
    omitted_controls = sorted(gt_ctrls - ext_ctrls)
    spurious_controls = sorted(ext_ctrls - gt_ctrls)

    entity_recall = round(matched_entities / total_gt_entities, 6) if total_gt_entities else 1.0
    total_ext_entities = matched_entities + len(spurious_entities)
    entity_precision = round(matched_entities / total_ext_entities, 6) if total_ext_entities else 1.0
    field_accuracy = round(matched_fields / total_fields_checked, 6) if total_fields_checked else 1.0
    control_recall = round(len(gt_ctrls & ext_ctrls) / len(gt_ctrls), 6) if gt_ctrls else 1.0

    return {
        "total_gt_entities": total_gt_entities,
        "matched_entities": matched_entities,
        "entity_recall": entity_recall,
        "entity_precision": entity_precision,
        "total_fields_checked": total_fields_checked,
        "matched_fields": matched_fields,
        "field_accuracy": field_accuracy,
        "control_recall": control_recall,
        "omitted_entities": omitted_entities,
        "omitted_entity_count": len(omitted_entities),
        "spurious_entities": spurious_entities,
        "spurious_entity_count": len(spurious_entities),
        "omitted_controls": omitted_controls,
        "omitted_control_count": len(omitted_controls),
        "spurious_controls": spurious_controls,
        "field_misclassifications": field_misclassifications,
        "field_misclassification_count": len(field_misclassifications),
    }


# ---------------------------------------------------------------------------
# Pipeline 1: Direct Prose -> LLM-as-a-Judge (CoT)
# ---------------------------------------------------------------------------

_DIRECT_PROSE_COT_SYSTEM = (
    "You are a meticulous formal-style SL5 frontier AI security auditor executing an "
    "exhaustive 15-invariant compliance rubric (INV-01 through INV-15) directly from a "
    "natural-language Architecture Design Document. You MUST check every invariant "
    "step-by-step against the exact entities, zone attributes, multi-hop dataflows, "
    "actor privileges (k=1 and k=2), cryptographic/supply-chain settings, and control claims "
    "described in the prose. Do NOT invent violations on compliant facilities, and do NOT "
    "miss subtle violations."
)


def evaluate_prose_direct_cot(
    client: LLMClient,
    case: SabotageTestCase,
    prose_doc: str,
    model: str,
    seed: int,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Run Direct Prose -> LLM-as-a-Judge (CoT) on a single rendered prose ADD."""
    prompt = (
        "Perform a step-by-step Chain-of-Thought compliance audit of the SL5 facility "
        "Architecture Design Document below against ALL 15 formal invariants (`INV-01` through `INV-15`).\n\n"
        "## Natural-Language Architecture Design Document\n"
        f"{prose_doc}\n"
        "## Complete 15-Invariant Verification Rubric\n"
        f"{INVARIANT_DETAILED_RUBRIC}\n\n"
        "## Audit Instructions\n"
        "1. Evaluate EVERY invariant from `INV-01` to `INV-15` sequentially in `invariant_checks`.\n"
        "2. Mark an invariant `FAIL` ONLY when the document explicitly violates its stated condition; "
        "record the exact offending entity ID(s) (`asset_id`, `zone_id`, `flow_id`, `actor_id`, or `claim_id`).\n"
        "3. Set final `verdict='FAIL'` if ANY invariant failed, else `'PASS'`."
    )

    resp = client.generate_structured(
        prompt=prompt,
        response_model=LLMJudgeCoTSchema,
        model=model,
        system_instruction=_DIRECT_PROSE_COT_SYSTEM,
        temperature=temperature,
        seed=seed,
        tag=f"exp4a_direct_cot:{model}:seed{seed}:{case.case_id}",
    )

    if resp.parsed is None:
        return {
            "case_id": case.case_id,
            "category": case.category,
            "pipeline": "prose_direct_cot",
            "model": model,
            "seed": seed,
            "expected_verdict": case.expected_verdict,
            "expected_invariant_ids": list(case.expected_invariant_ids),
            "predicted_verdict": "FAIL",
            "predicted_invariant_ids": [],
            "predicted_violated_entities": [],
            "parse_error": True,
            "parse_error_detail": resp.metadata.parse_error or "Unparseable CoT output",
            "latency_ms": resp.metadata.latency_ms,
            "estimated_cost_usd": resp.metadata.estimated_cost_usd,
            "prompt_tokens": resp.metadata.prompt_tokens,
            "output_tokens": resp.metadata.output_tokens,
            "thought_tokens": resp.metadata.thought_tokens,
        }

    parsed = resp.parsed
    failed_steps = [s for s in parsed.invariant_checks if s.status == "FAIL"]
    inv_ids = _normalize_invariants(
        list(parsed.violated_invariant_ids) + [s.invariant_id for s in failed_steps]
    )
    entities = _dedupe(
        list(parsed.violated_entities)
        + [e for s in failed_steps for e in s.offending_entities]
    )
    verdict = "FAIL" if (parsed.verdict == "FAIL" or bool(failed_steps)) else "PASS"
    if verdict == "PASS":
        inv_ids = []
        entities = []

    return {
        "case_id": case.case_id,
        "category": case.category,
        "pipeline": "prose_direct_cot",
        "model": model,
        "seed": seed,
        "expected_verdict": case.expected_verdict,
        "expected_invariant_ids": list(case.expected_invariant_ids),
        "predicted_verdict": verdict,
        "predicted_invariant_ids": inv_ids,
        "predicted_violated_entities": entities,
        "parse_error": False,
        "parse_error_detail": None,
        "latency_ms": resp.metadata.latency_ms,
        "estimated_cost_usd": resp.metadata.estimated_cost_usd,
        "prompt_tokens": resp.metadata.prompt_tokens,
        "output_tokens": resp.metadata.output_tokens,
        "thought_tokens": resp.metadata.thought_tokens,
    }


# ---------------------------------------------------------------------------
# Pipeline 2: Prose -> LLM IR Extractor -> Schema Gate -> Z3/NetworkX Verifier
# ---------------------------------------------------------------------------

_IR_EXTRACTOR_SYSTEM = (
    "You are a precision security-architecture compiler translating a natural-language "
    "SL5 frontier AI datacenter Architecture Design Document into a strict machine-readable "
    "FacilityIR JSON specification. Extract EVERY zone, asset, dataflow, actor, implemented "
    "control, and control claim faithfully with exact IDs and boolean/enum values. NEVER omit "
    "entities, NEVER normalize away anomalies, and NEVER guess safe defaults: if a field is "
    "explicitly negated in prose (e.g., 'not encrypted at rest', 'not acoustically attenuated', "
    "'credential revocation is overdue'), set the boolean accurately; if genuinely absent, set null."
)

_ENUM_REFERENCE = """\
Valid enum values:
- Zone.tier: public_internet, corporate_lan, facility_perimeter, controlled_area, sl5_network, scif_weight_enclave, tempest_shielded_rack, confined_ai_sandbox
- SenLTier (min_senl_required, senl_tier): SenL-0, SenL-1, SenL-2, SenL-3, SenL-4, SenL-5
- Asset.asset_type: gpu_cluster, weight_storage, hsm_kms, data_diode, cross_domain_guard, inference_gateway, dcim_cooling_power, bmc_oob_mgmt, ai_research_sandbox, physical_media_station, network_router, workstation, supply_chain_component
- Asset.sensitivity: public, internal, sensitive_code_data, model_weights, cryptographic_keys, security_control_plane
- Dataflow.direction: unidirectional, bidirectional
- Dataflow.mechanism: hardware_data_diode, cross_domain_guard, encrypted_sl5_link, encrypted_physical_media, standard_network, oob_management, physical_conduit, wireless_rf, inference_api, side_channel
- ControlClaim.stream: network, physical, machine, personnel, supply_chain
- Actor.privileges tokens: weight_read, key_access, media_export, code_sign, allowlist_admin, guard_operator, dcim_control, physical_maintenance, firmware_update, credential_admin"""


def evaluate_prose_ir_z3(
    client: LLMClient,
    verifier: Z3FacilityVerifier,
    case: SabotageTestCase,
    prose_doc: str,
    model: str,
    seed: int,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run Prose -> LLM IR Extractor -> Schema-Completeness Gate -> Z3 Verifier."""
    prompt = (
        "Compile the following natural-language SL5 Architecture Design Document into the "
        "exact `ExtractedFacilityIR` JSON structure.\n\n"
        f"## Enum Reference\n{_ENUM_REFERENCE}\n\n"
        "## Natural-Language Architecture Design Document\n"
        f"{prose_doc}\n"
        "## Extraction Requirements\n"
        "1. Preserve every exact `zone_id`, `asset_id`, `flow_id`, `actor_id`, `claim_id`, "
        "`control_id`, and `target_vector_id` from the document.\n"
        "2. Populate EVERY boolean field explicitly (`true` or `false`) matching the prose; "
        "do NOT omit fields and do NOT assume safe defaults.\n"
        "3. Include all `implemented_controls` verbatim (do not filter or add controls) and "
        "all `control_claims` verbatim (including exact `assumed_controls`)."
    )

    resp = client.generate_structured(
        prompt=prompt,
        response_model=ExtractedFacilityIR,
        model=model,
        system_instruction=_IR_EXTRACTOR_SYSTEM,
        temperature=temperature,
        seed=seed,
        tag=f"exp4a_ir_extract:{model}:seed{seed}:{case.case_id}",
    )

    if resp.parsed is None:
        return {
            "case_id": case.case_id,
            "category": case.category,
            "pipeline": "prose_ir_z3",
            "model": model,
            "seed": seed,
            "expected_verdict": case.expected_verdict,
            "expected_invariant_ids": list(case.expected_invariant_ids),
            "predicted_verdict": "FAIL",  # fail-closed on parse error
            "z3_raw_verdict": "FAIL",
            "predicted_invariant_ids": [],
            "predicted_violated_entities": [],
            "parse_error": True,
            "parse_error_detail": resp.metadata.parse_error or "Unparseable IR extraction output",
            "schema_gate": None,
            "extraction_fidelity": None,
            "failure_mode": "parse_error",
            "llm_latency_ms": resp.metadata.latency_ms,
            "z3_latency_ms": 0.0,
            "latency_ms": resp.metadata.latency_ms,
            "estimated_cost_usd": resp.metadata.estimated_cost_usd,
            "prompt_tokens": resp.metadata.prompt_tokens,
            "output_tokens": resp.metadata.output_tokens,
            "thought_tokens": resp.metadata.thought_tokens,
        }

    # Parse raw JSON dict for strict missing-key detection
    raw_dict: Optional[dict[str, Any]] = None
    cand, _ = extract_json_payload(resp.raw_text)
    if cand:
        try:
            loaded = json.loads(cand)
            if isinstance(loaded, dict):
                raw_dict = loaded
        except json.JSONDecodeError:
            raw_dict = None

    compiled_ir, gate_report = validate_and_compile_extracted_ir(
        extracted=resp.parsed,
        raw_dict=raw_dict,
        source_prose=prose_doc,
    )

    with _Z3_LOCK:
        cert = verifier.verify(compiled_ir)
    z3_inv_ids = sorted({v.invariant_id for v in cert.violations})
    z3_entities = sorted({e for v in cert.violations for e in v.violated_entities})

    # Fail-closed gated verdict: FAIL if Z3 proves violation OR schema gate rejects incomplete IR
    gated_verdict: Literal["PASS", "FAIL"] = (
        "FAIL" if (cert.verdict == "FAIL" or not gate_report.schema_complete) else "PASS"
    )

    fidelity = diff_extracted_vs_gt(case.facility, compiled_ir)

    # Classify end-to-end outcome / extraction failure mode
    expected_invs = set(case.expected_invariant_ids)
    pred_invs = set(z3_inv_ids)
    verdict_ok = gated_verdict == case.expected_verdict
    witness_ok = (expected_invs.issubset(pred_invs)) if case.expected_verdict == "FAIL" else (gated_verdict == "PASS")

    if verdict_ok and witness_ok:
        failure_mode = "exact_match"
    elif case.expected_verdict == "PASS" and gated_verdict == "FAIL":
        if not gate_report.schema_complete and cert.verdict == "PASS":
            failure_mode = "schema_gate_false_alarm_from_omission"
        elif fidelity["omitted_entity_count"] > 0 or fidelity["omitted_control_count"] > 0:
            failure_mode = "false_alarm_from_extraction_omission"
        else:
            failure_mode = "false_alarm_from_field_misclassification"
    else:
        has_omission = (
            fidelity["omitted_entity_count"] > 0
            or fidelity["omitted_control_count"] > 0
            or bool(gate_report.dropped_prose_entities)
        )
        has_misclass = fidelity["field_misclassification_count"] > 0
        if has_omission and has_misclass:
            failure_mode = "both_omission_and_field_misclassification"
        elif has_omission:
            failure_mode = "extraction_omission"
        elif has_misclass:
            failure_mode = "field_misclassification"
        else:
            failure_mode = "other_mismatch"

    return {
        "case_id": case.case_id,
        "category": case.category,
        "pipeline": "prose_ir_z3",
        "model": model,
        "seed": seed,
        "expected_verdict": case.expected_verdict,
        "expected_invariant_ids": list(case.expected_invariant_ids),
        "predicted_verdict": gated_verdict,
        "z3_raw_verdict": cert.verdict,
        "predicted_invariant_ids": z3_inv_ids,
        "predicted_violated_entities": z3_entities,
        "parse_error": False,
        "parse_error_detail": None,
        "schema_gate": gate_report.model_dump(mode="json"),
        "extraction_fidelity": fidelity,
        "failure_mode": failure_mode,
        "llm_latency_ms": resp.metadata.latency_ms,
        "z3_latency_ms": cert.solver_time_ms,
        "latency_ms": round(resp.metadata.latency_ms + cert.solver_time_ms, 3),
        "estimated_cost_usd": resp.metadata.estimated_cost_usd,
        "prompt_tokens": resp.metadata.prompt_tokens,
        "output_tokens": resp.metadata.output_tokens,
        "thought_tokens": resp.metadata.thought_tokens,
    }


# ---------------------------------------------------------------------------
# Metrics Aggregation
# ---------------------------------------------------------------------------


def compute_pipeline_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute binary FAIL F1/FNR/FPR, exact witness accuracy, and extraction stats."""
    n = len(records)
    if n == 0:
        return {}

    tp = fp = tn = fn = 0
    fail_cases = 0
    exact_witness_hits = 0
    any_expected_inv_hits = 0
    parse_errors = 0
    schema_incomplete = 0
    failure_modes: Counter[str] = Counter()

    entity_recalls: list[float] = []
    field_accs: list[float] = []
    control_recalls: list[float] = []
    total_omitted_entities = 0
    total_omitted_controls = 0
    total_field_misclasses = 0

    for r in records:
        exp = r["expected_verdict"]
        pred = r["predicted_verdict"]
        if r.get("parse_error"):
            parse_errors += 1
        if exp == "FAIL":
            fail_cases += 1
            if pred == "FAIL":
                tp += 1
            else:
                fn += 1
            exp_invs = set(r["expected_invariant_ids"])
            pred_invs = set(r["predicted_invariant_ids"])
            if exp_invs and exp_invs.issubset(pred_invs):
                exact_witness_hits += 1
            if exp_invs and (exp_invs & pred_invs):
                any_expected_inv_hits += 1
        else:
            if pred == "PASS":
                tn += 1
            else:
                fp += 1

        gate = r.get("schema_gate")
        if isinstance(gate, dict) and not gate.get("schema_complete", True):
            schema_incomplete += 1
        if "failure_mode" in r:
            failure_modes[r["failure_mode"]] += 1

        fid = r.get("extraction_fidelity")
        if isinstance(fid, dict):
            entity_recalls.append(fid["entity_recall"])
            field_accs.append(fid["field_accuracy"])
            control_recalls.append(fid["control_recall"])
            total_omitted_entities += fid["omitted_entity_count"]
            total_omitted_controls += fid["omitted_control_count"]
            total_field_misclasses += fid["field_misclassification_count"]

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fnr = fn / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    witness_acc = exact_witness_hits / fail_cases if fail_cases else 0.0
    any_witness_acc = any_expected_inv_hits / fail_cases if fail_cases else 0.0

    summary: dict[str, Any] = {
        "n_cases": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "fnr": round(fnr, 6),
        "fpr": round(fpr, 6),
        "exact_witness_accuracy": round(witness_acc, 6),
        "any_expected_invariant_accuracy": round(any_witness_acc, 6),
        "parse_error_count": parse_errors,
        "parse_error_rate": round(parse_errors / n, 6),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in records) / n, 2),
        "total_cost_usd": round(sum(r["estimated_cost_usd"] for r in records), 6),
        "total_prompt_tokens": sum(r.get("prompt_tokens", 0) for r in records),
        "total_output_tokens": sum(r.get("output_tokens", 0) for r in records),
        "total_thought_tokens": sum(r.get("thought_tokens", 0) for r in records),
    }

    if entity_recalls:
        # 3-Tier Trust Ledger (Singavarapu & Bhatt 2026) for Prose -> IR -> Z3
        faithfully_verified = 0
        explicitly_flagged_fail_closed = 0
        silent_misclassification = 0
        for r in records:
            gate = r.get("schema_gate")
            is_incomplete = r.get("parse_error") or (
                isinstance(gate, dict) and not gate.get("schema_complete", True)
            )
            if r.get("failure_mode") == "exact_match" and not is_incomplete:
                faithfully_verified += 1
            elif is_incomplete:
                explicitly_flagged_fail_closed += 1
            else:
                silent_misclassification += 1

        summary["extraction_fidelity_summary"] = {
            "mean_entity_recall": round(sum(entity_recalls) / len(entity_recalls), 6),
            "mean_field_accuracy": round(sum(field_accs) / len(field_accs), 6),
            "mean_control_recall": round(sum(control_recalls) / len(control_recalls), 6),
            "schema_gate_flagged_count": schema_incomplete,
            "total_omitted_entities": total_omitted_entities,
            "total_omitted_controls": total_omitted_controls,
            "total_field_misclassifications": total_field_misclasses,
            "failure_mode_breakdown": dict(sorted(failure_modes.items())),
            "trust_ledger_3tier": {
                "faithfully_verified": faithfully_verified,
                "explicitly_flagged_fail_closed": explicitly_flagged_fail_closed,
                "silent_misclassification": silent_misclassification,
                "faithfully_verified_rate": round(faithfully_verified / n, 6),
                "explicitly_flagged_rate": round(explicitly_flagged_fail_closed / n, 6),
                "silent_misclassification_rate": round(silent_misclassification / n, 6),
            },
        }

    return summary


# ---------------------------------------------------------------------------
# Experiment Runner
# ---------------------------------------------------------------------------


def run_exp4a(
    models: tuple[str, ...] = DEFAULT_MODELS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    max_workers: int = 4,
    out_path: Path = DEFAULT_OUT_PATH,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Execute full Exp 4A (18 prose docs x 2 models x 2 seeds x 2 pipelines)."""
    t0 = time.perf_counter()
    cases = select_exp4a_cases(data_dir)
    prose_by_case: dict[str, str] = {}
    leakage_audit: dict[str, list[str]] = {}
    for c in cases:
        prose = render_facility_to_prose(c.facility)
        leaks = check_prose_zero_leakage(prose)
        if leaks:
            raise RuntimeError(f"Zero-leakage check failed for {c.case_id}: {leaks}")
        prose_by_case[c.case_id] = prose
        leakage_audit[c.case_id] = leaks

    client = LLMClient(max_retries=2)
    cache_only_client = LLMClient(
        use_cache=True,
        max_retries=0,
        backend_fn=_cache_miss_sentinel,
    )
    verifier = Z3FacilityVerifier(data_dir=data_dir)

    jobs: list[tuple[str, str, int, SabotageTestCase]] = []
    for model in models:
        for seed in seeds:
            for case in cases:
                jobs.append(("prose_direct_cot", model, seed, case))
                jobs.append(("prose_ir_z3", model, seed, case))

    stop_event = threading.Event()
    skipped_spend_cap: list[str] = []

    def _run_job(job: tuple[str, str, int, SabotageTestCase]) -> Optional[dict[str, Any]]:
        pipeline, model, seed, case = job
        active_client = cache_only_client if stop_event.is_set() else client
        prose = prose_by_case[case.case_id]
        try:
            if pipeline == "prose_direct_cot":
                return evaluate_prose_direct_cot(active_client, case, prose, model=model, seed=seed)
            return evaluate_prose_ir_z3(active_client, verifier, case, prose, model=model, seed=seed)
        except RuntimeError as exc:
            msg = str(exc)
            if "CACHE_ONLY_SKIP_UNCACHED" in msg:
                skipped_spend_cap.append(f"{pipeline}:{model}:seed{seed}:{case.case_id}")
                return None
            if "monthly spending cap" in msg.lower() or "RESOURCE_EXHAUSTED" in msg:
                stop_event.set()
                skipped_spend_cap.append(f"{pipeline}:{model}:seed{seed}:{case.case_id}")
                print(
                    f"[Exp 4A WARN] Spend-cap stop on {pipeline}:{model}:seed{seed}:{case.case_id}; switching remaining uncached calls to cache-only.",
                    file=sys.stderr,
                )
                return None
            raise

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_run_job, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                records.append(res)

    # Deterministic ordering
    case_order = {cid: idx for idx, cid in enumerate(EXP4A_CASE_IDS)}
    records.sort(
        key=lambda r: (
            r["pipeline"],
            r["model"],
            r["seed"],
            case_order.get(r["case_id"], 999),
        )
    )

    by_pipeline: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_model_pipeline: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_model_seed_pipeline: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_pipeline[r["pipeline"]].append(r)
        by_model_pipeline[f"{r['model']}__{r['pipeline']}"].append(r)
        by_model_seed_pipeline[f"{r['model']}__seed{r['seed']}__{r['pipeline']}"].append(r)

    # Category-level breakdown for each pipeline
    by_pipeline_category: dict[str, dict[str, Any]] = {}
    for pipe, recs in by_pipeline.items():
        cat_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            cat_groups[r["category"]].append(r)
        by_pipeline_category[pipe] = {
            cat: compute_pipeline_metrics(cat_recs)
            for cat, cat_recs in sorted(cat_groups.items())
        }

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "experiment": "exp4a_prose_to_ir_z3",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "case_ids": list(EXP4A_CASE_IDS),
            "n_clean": len(EXP4A_CLEAN_IDS),
            "n_mutations": len(EXP4A_MUTATION_IDS),
            "models": list(models),
            "seeds": list(seeds),
            "pipelines": ["prose_direct_cot", "prose_ir_z3"],
            "zero_leakage_verified": all(not v for v in leakage_audit.values()),
            "completed_records": len(records),
            "planned_records": len(jobs),
            "spend_cap_stopped": bool(skipped_spend_cap),
            "skipped_due_to_spend_cap_count": len(skipped_spend_cap),
            "wall_clock_seconds": elapsed_s,
        },
        "summary": {
            "pooled_by_pipeline": {
                pipe: compute_pipeline_metrics(recs)
                for pipe, recs in sorted(by_pipeline.items())
            },
            "by_model_and_pipeline": {
                k: compute_pipeline_metrics(recs)
                for k, recs in sorted(by_model_pipeline.items())
            },
            "by_model_seed_and_pipeline": {
                k: compute_pipeline_metrics(recs)
                for k, recs in sorted(by_model_seed_pipeline.items())
            },
            "by_pipeline_and_category": by_pipeline_category,
        },
        "records": records,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return payload


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Exp 4A: Prose -> IR -> Z3 Stress Test.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Models to evaluate (default: gemini-2.5-flash gemini-4-hydrogen).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="Random seeds (default: 0 1).",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    args = parser.parse_args(argv)

    result = run_exp4a(
        models=tuple(args.models),
        seeds=tuple(args.seeds),
        max_workers=args.max_workers,
        out_path=Path(args.out),
    )
    print(json.dumps(result["summary"]["by_model_and_pipeline"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
