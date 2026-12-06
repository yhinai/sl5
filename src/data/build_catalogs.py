"""Build frozen, schema-validated SL5, RAND 38-vector, and Ground-Truth mapping datasets.

Reads strictly from data/raw/ snapshots and emits:
  - data/sl5_controls.json (60 SL5Control objects)
  - data/rand_38_vectors.json (38 RANDVector objects)
  - data/gt_sl5_rand_mapping.json (ControlVectorMappingEdge records with provenance tiers)
"""

from __future__ import annotations

import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import networkx as nx

from src.data.ir_schema import (
    AdversaryTier,
    AssetType,
    ControlVectorMappingEdge,
    ProvenanceTier,
    RANDVector,
    SL5Control,
    SL5Stream,
    ZoneTier,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def norm_oscal_id(cid: str) -> str:
    cid = cid.strip().upper()
    if "." in cid:
        base, enh = cid.split(".", 1)
        return f"{base}({enh})"
    return cid


def norm_std_id(cid: str) -> str:
    return re.sub(r"\s+", "", cid.strip().upper())


def _extract_oscal_prose(part: dict[str, Any]) -> str:
    chunks: list[str] = []
    if part.get("prose"):
        chunks.append(part["prose"].strip())
    for child in part.get("parts", []):
        c_txt = _extract_oscal_prose(child)
        if c_txt:
            chunks.append(c_txt)
    return "\n".join(chunks)


def _param_to_control_id(param_id: str) -> str:
    # Examples: ac-04_odp -> AC-4; ac-04.09_odp.01 -> AC-4(9); sc-07.21_odp.02 -> SC-7(21)
    head = param_id.split("_", 1)[0].upper()
    if "." in head:
        base, enh = head.split(".", 1)
        fam, num = base.split("-", 1)
        return f"{fam}-{int(num)}({int(enh)})"
    fam, num = head.split("-", 1)
    return f"{fam}-{int(num)}"


# ---------------------------------------------------------------------------
# Stream, Zone, Asset, Long-Lead, and Prerequisite Metadata (Grounded in SL5 v0.1.4)
# ---------------------------------------------------------------------------

PRIMARY_STREAM: dict[str, SL5Stream] = {
    # Network (12)
    "AC-4": SL5Stream.NETWORK,
    "AC-4(9)": SL5Stream.NETWORK,
    "AC-4(15)": SL5Stream.NETWORK,
    "SC-7": SL5Stream.NETWORK,
    "SC-7(10)": SL5Stream.NETWORK,
    "SC-7(21)": SL5Stream.NETWORK,
    "SC-8": SL5Stream.NETWORK,
    "SC-8(1)": SL5Stream.NETWORK,
    "SC-8(5)": SL5Stream.NETWORK,
    "SC-13": SL5Stream.NETWORK,
    "SC-29": SL5Stream.NETWORK,
    "SC-32": SL5Stream.NETWORK,
    # Physical (8)
    "PE-2": SL5Stream.PHYSICAL,
    "PE-2(3)": SL5Stream.PHYSICAL,
    "PE-3": SL5Stream.PHYSICAL,
    "PE-3(8)": SL5Stream.PHYSICAL,
    "PE-19": SL5Stream.PHYSICAL,
    "PE-19(1)": SL5Stream.PHYSICAL,
    "SC-15": SL5Stream.PHYSICAL,
    "SC-15(3)": SL5Stream.PHYSICAL,
    # Machine (21)
    "AC-2": SL5Stream.MACHINE,
    "AC-2(13)": SL5Stream.MACHINE,
    "AC-3": SL5Stream.MACHINE,
    "AC-3(2)": SL5Stream.MACHINE,
    "CM-7": SL5Stream.MACHINE,
    "CM-7(5)": SL5Stream.MACHINE,
    "IA-3": SL5Stream.MACHINE,
    "IR-4": SL5Stream.MACHINE,
    "RA-3": SL5Stream.MACHINE,
    "SA-4": SL5Stream.MACHINE,
    "SC-12": SL5Stream.MACHINE,
    "SC-28": SL5Stream.MACHINE,
    "SC-28(3)": SL5Stream.MACHINE,
    "SC-49": SL5Stream.MACHINE,
    "SI-3": SL5Stream.MACHINE,
    "SI-3(10)": SL5Stream.MACHINE,
    "SI-4": SL5Stream.MACHINE,
    "SI-7": SL5Stream.MACHINE,
    "SI-7(9)": SL5Stream.MACHINE,
    "SI-7(10)": SL5Stream.MACHINE,
    "SI-7(15)": SL5Stream.MACHINE,
    # Personnel (5)
    "PM-12": SL5Stream.PERSONNEL,
    "PS-2": SL5Stream.PERSONNEL,
    "PS-3": SL5Stream.PERSONNEL,
    "PS-6": SL5Stream.PERSONNEL,
    "SA-21": SL5Stream.PERSONNEL,
    # Supply Chain (14)
    "SA-11": SL5Stream.SUPPLY_CHAIN,
    "SA-17": SL5Stream.SUPPLY_CHAIN,
    "SA-20": SL5Stream.SUPPLY_CHAIN,
    "SR-3": SL5Stream.SUPPLY_CHAIN,
    "SR-3(1)": SL5Stream.SUPPLY_CHAIN,
    "SR-3(3)": SL5Stream.SUPPLY_CHAIN,
    "SR-5": SL5Stream.SUPPLY_CHAIN,
    "SR-5(2)": SL5Stream.SUPPLY_CHAIN,
    "SR-6": SL5Stream.SUPPLY_CHAIN,
    "SR-9": SL5Stream.SUPPLY_CHAIN,
    "SR-9(1)": SL5Stream.SUPPLY_CHAIN,
    "SR-10": SL5Stream.SUPPLY_CHAIN,
    "SR-11": SL5Stream.SUPPLY_CHAIN,
    "SR-13": SL5Stream.SUPPLY_CHAIN,
}

SECONDARY_STREAMS: dict[str, list[SL5Stream]] = {
    "AC-2": [SL5Stream.PERSONNEL],
    "AC-2(13)": [SL5Stream.PERSONNEL],
    "AC-3(2)": [SL5Stream.PERSONNEL],
    "AC-4": [SL5Stream.SUPPLY_CHAIN],
    "AC-4(9)": [SL5Stream.SUPPLY_CHAIN, SL5Stream.PERSONNEL],
    "AC-4(15)": [SL5Stream.SUPPLY_CHAIN, SL5Stream.MACHINE],
    "CM-7(5)": [SL5Stream.NETWORK],
    "IA-3": [SL5Stream.NETWORK],
    "PE-2(3)": [SL5Stream.PERSONNEL],
    "PE-3(8)": [SL5Stream.PERSONNEL],
    "PE-19(1)": [SL5Stream.MACHINE],
    "PM-12": [SL5Stream.MACHINE, SL5Stream.PHYSICAL],
    "SA-4": [SL5Stream.SUPPLY_CHAIN, SL5Stream.PHYSICAL],
    "SA-11": [SL5Stream.MACHINE],
    "SA-17": [SL5Stream.MACHINE, SL5Stream.NETWORK],
    "SA-21": [SL5Stream.SUPPLY_CHAIN],
    "SC-7(10)": [SL5Stream.MACHINE, SL5Stream.PHYSICAL],
    "SC-7(21)": [SL5Stream.MACHINE, SL5Stream.PHYSICAL],
    "SC-8(1)": [SL5Stream.MACHINE],
    "SC-8(5)": [SL5Stream.PHYSICAL],
    "SC-12": [SL5Stream.NETWORK],
    "SC-13": [SL5Stream.MACHINE],
    "SC-15(3)": [SL5Stream.NETWORK],
    "SC-28(3)": [SL5Stream.PHYSICAL],
    "SC-29": [SL5Stream.SUPPLY_CHAIN],
    "SC-32": [SL5Stream.MACHINE, SL5Stream.PHYSICAL],
    "SI-3": [SL5Stream.SUPPLY_CHAIN],
    "SI-3(10)": [SL5Stream.SUPPLY_CHAIN],
    "SI-4": [SL5Stream.NETWORK, SL5Stream.PERSONNEL],
    "SI-7(9)": [SL5Stream.SUPPLY_CHAIN],
    "SI-7(10)": [SL5Stream.SUPPLY_CHAIN],
    "SR-5(2)": [SL5Stream.MACHINE],
    "SR-9": [SL5Stream.MACHINE, SL5Stream.PHYSICAL],
    "SR-9(1)": [SL5Stream.MACHINE],
    "SR-10": [SL5Stream.PHYSICAL, SL5Stream.MACHINE],
    "SR-11": [SL5Stream.MACHINE],
}

LONG_LEAD_TIME_CONTROLS: set[str] = {
    "AC-4(15)",
    "IA-3",
    "PE-3",
    "PE-3(8)",
    "PE-19",
    "PE-19(1)",
    "PM-12",
    "PS-3",
    "SA-4",
    "SA-17",
    "SA-20",
    "SA-21",
    "SC-7(10)",
    "SC-7(21)",
    "SC-8(1)",
    "SC-8(5)",
    "SC-13",
    "SC-28(3)",
    "SC-29",
    "SC-49",
    "SI-7(9)",
    "SI-7(10)",
    "SI-7(15)",
    "SR-3(1)",
    "SR-5(2)",
    "SR-6",
    "SR-9",
    "SR-9(1)",
    "SR-13",
}

# Strictly acyclic prerequisite DAG over the 60 SL5 controls (includes every DESIGN.md INV-13 pair)
PREREQUISITE_CONTROLS: dict[str, list[str]] = {
    "AC-2(13)": ["AC-2"],
    "AC-3(2)": ["AC-3", "PS-2"],
    "AC-4(9)": ["AC-4", "PS-6"],
    "AC-4(15)": ["AC-4", "SI-3"],
    "CM-7(5)": ["CM-7", "SI-7(15)"],
    "PE-2(3)": ["PE-2", "PS-3"],
    "PE-3(8)": ["PE-3"],
    "PE-19(1)": ["PE-19"],
    "PM-12": ["PS-2", "PS-3"],
    "PS-3": ["PS-2"],
    "PS-6": ["PS-2"],
    "SC-7(10)": ["SC-7"],
    "SC-7(21)": ["SC-7", "SC-32"],
    "SC-8(1)": ["SC-8", "SC-12", "SC-13"],
    "SC-8(5)": ["SC-8", "PE-3"],
    "SC-15(3)": ["SC-15"],
    "SC-28": ["SC-12", "SC-13"],
    "SC-28(3)": ["SC-28", "SC-12", "SC-13"],
    "SC-29": ["SC-8(1)", "SC-13"],
    "SI-3(10)": ["SI-3"],
    "SI-7(9)": ["SI-7", "IA-3"],
    "SI-7(10)": ["SI-7", "IA-3"],
    "SI-7(15)": ["SI-7", "SI-7(9)"],
    "SR-3(1)": ["SR-3"],
    "SR-3(3)": ["SR-3"],
    "SR-5(2)": ["SR-5"],
    "SR-9(1)": ["SR-9"],
    "SR-10": ["SR-3"],
    "SR-11": ["SR-3"],
    "SR-13": ["SR-3"],
}

STREAM_DEFAULT_ZONES: dict[SL5Stream, list[ZoneTier]] = {
    SL5Stream.NETWORK: [
        ZoneTier.SL5_NETWORK,
        ZoneTier.SCIF_WEIGHT_ENCLAVE,
        ZoneTier.CONFINED_AI_SANDBOX,
    ],
    SL5Stream.PHYSICAL: [
        ZoneTier.FACILITY_PERIMETER,
        ZoneTier.CONTROLLED_AREA,
        ZoneTier.SCIF_WEIGHT_ENCLAVE,
        ZoneTier.TEMPEST_SHIELDED_RACK,
    ],
    SL5Stream.MACHINE: [
        ZoneTier.SL5_NETWORK,
        ZoneTier.SCIF_WEIGHT_ENCLAVE,
        ZoneTier.TEMPEST_SHIELDED_RACK,
    ],
    SL5Stream.PERSONNEL: [
        ZoneTier.CONTROLLED_AREA,
        ZoneTier.SL5_NETWORK,
        ZoneTier.SCIF_WEIGHT_ENCLAVE,
        ZoneTier.TEMPEST_SHIELDED_RACK,
    ],
    SL5Stream.SUPPLY_CHAIN: [
        ZoneTier.CONTROLLED_AREA,
        ZoneTier.SL5_NETWORK,
        ZoneTier.SCIF_WEIGHT_ENCLAVE,
        ZoneTier.TEMPEST_SHIELDED_RACK,
    ],
}

STREAM_DEFAULT_ASSETS: dict[SL5Stream, list[AssetType]] = {
    SL5Stream.NETWORK: [
        AssetType.DATA_DIODE,
        AssetType.CROSS_DOMAIN_GUARD,
        AssetType.INFERENCE_GATEWAY,
        AssetType.NETWORK_ROUTER,
    ],
    SL5Stream.PHYSICAL: [
        AssetType.GPU_CLUSTER,
        AssetType.WEIGHT_STORAGE,
        AssetType.HSM_KMS,
        AssetType.DCIM_COOLING_POWER,
        AssetType.PHYSICAL_MEDIA_STATION,
    ],
    SL5Stream.MACHINE: [
        AssetType.GPU_CLUSTER,
        AssetType.WEIGHT_STORAGE,
        AssetType.HSM_KMS,
        AssetType.AI_RESEARCH_SANDBOX,
        AssetType.BMC_OOB_MGMT,
        AssetType.WORKSTATION,
    ],
    SL5Stream.PERSONNEL: [
        AssetType.GPU_CLUSTER,
        AssetType.WEIGHT_STORAGE,
        AssetType.HSM_KMS,
        AssetType.CROSS_DOMAIN_GUARD,
        AssetType.PHYSICAL_MEDIA_STATION,
        AssetType.WORKSTATION,
    ],
    SL5Stream.SUPPLY_CHAIN: [
        AssetType.GPU_CLUSTER,
        AssetType.WEIGHT_STORAGE,
        AssetType.HSM_KMS,
        AssetType.DATA_DIODE,
        AssetType.CROSS_DOMAIN_GUARD,
        AssetType.SUPPLY_CHAIN_COMPONENT,
    ],
}


# ---------------------------------------------------------------------------
# 1. Build data/sl5_controls.json
# ---------------------------------------------------------------------------


def build_sl5_controls() -> list[SL5Control]:
    prof = json.loads((RAW_DIR / "sl5-profile.json").read_text(encoding="utf-8"))["profile"]
    nist_raw = json.loads(
        (RAW_DIR / "nist_sp_800-53_control_catalog.json").read_text(encoding="utf-8")
    )
    sr13_raw = json.loads(
        (RAW_DIR / "NIST_SP-800-161r1-upd1_sr-13_catalog.json").read_text(encoding="utf-8")
    )
    rand_js = (RAW_DIR / "rand_sl3-controls-data.js").read_text(encoding="utf-8")
    rand_data = json.loads(
        re.search(r"const\s+sl3ControlsData\s*=\s*(\{.*\})\s*;?\s*$", rand_js, re.S).group(1)
    )

    nist_map = {norm_std_id(c["id"]): c for c in nist_raw["controls"]}
    rand_control_ids = {norm_std_id(c["control_id"]) for c in rand_data["controls"]}

    # Extract SR-13 from its OSCAL catalog
    sr13_ctrl = sr13_raw["catalog"]["groups"][0]["controls"][0]
    sr13_title = sr13_ctrl["title"]
    sr13_stmt = "\n".join(
        _extract_oscal_prose(p) for p in sr13_ctrl.get("parts", []) if p.get("name") == "statement"
    )

    # Extract parameter overrides per control
    param_by_ctrl: dict[str, dict[str, str]] = {}
    for sp in prof["modify"].get("set-parameters", []):
        pid = sp["param-id"]
        cid = _param_to_control_id(pid)
        vals = "; ".join(sp.get("values", []))
        param_by_ctrl.setdefault(cid, {})[pid] = vals

    # Extract SL5 supplemental guidance per control
    guidance_by_ctrl: dict[str, str] = {}
    for alter in prof["modify"].get("alters", []):
        cid = norm_oscal_id(alter["control-id"])
        prose_blocks: list[str] = []
        for add in alter.get("adds", []):
            for part in add.get("parts", []):
                if part.get("prose"):
                    prose_blocks.append(part["prose"].strip())
        guidance_by_ctrl[cid] = "\n\n".join(prose_blocks)

    controls: list[SL5Control] = []
    for imp in prof["imports"]:
        is_sr13 = "800-161" in imp["href"]
        for raw_cid in imp["include-controls"][0]["with-ids"]:
            cid = norm_oscal_id(raw_cid)
            family = cid.split("-", 1)[0]
            if cid == "SR-13":
                title = sr13_title
                statement = sr13_stmt
                catalog_name = "NIST_SP_800-161_r1"
            else:
                nc = nist_map[cid]
                title = nc["name"]
                statement = nc["text"]
                catalog_name = "NIST_SP_800-53_r5"
            assert is_sr13 == (cid == "SR-13")

            primary_stream = PRIMARY_STREAM[cid]
            controls.append(
                SL5Control(
                    control_id=cid,
                    title=title,
                    family=family,
                    source_catalog=catalog_name,
                    primary_stream=primary_stream,
                    secondary_streams=SECONDARY_STREAMS.get(cid, []),
                    in_rand_sl3=cid in rand_control_ids,
                    long_lead_time=cid in LONG_LEAD_TIME_CONTROLS,
                    nist_statement=statement,
                    sl5_supplemental_guidance=guidance_by_ctrl.get(cid, ""),
                    parameter_overrides=param_by_ctrl.get(cid, {}),
                    prerequisite_controls=PREREQUISITE_CONTROLS.get(cid, []),
                    applicable_zone_tiers=STREAM_DEFAULT_ZONES[primary_stream],
                    applicable_asset_types=STREAM_DEFAULT_ASSETS[primary_stream],
                    source_url=f"https://standard.sl5.org/controls#{raw_cid.lower()}",
                )
            )

    # Validate DAG acyclicity and exact membership of all prerequisites in the 60 SL5 controls
    all_ids = {c.control_id for c in controls}
    assert len(controls) == 60 and len(all_ids) == 60
    g = nx.DiGraph()
    for c in controls:
        g.add_node(c.control_id)
        for prereq in c.prerequisite_controls:
            assert prereq in all_ids, f"Prereq {prereq} of {c.control_id} not in SL5 60 controls"
            g.add_edge(c.control_id, prereq)
    assert nx.is_directed_acyclic_graph(g), "Prerequisite DAG contains a cycle!"
    assert sum(1 for c in controls if c.in_rand_sl3) == 32
    assert sum(1 for c in controls if not c.in_rand_sl3) == 28

    return controls


# ---------------------------------------------------------------------------
# 2. Build data/rand_38_vectors.json
# ---------------------------------------------------------------------------


CATEGORY_NUM_MAP: dict[str, int] = {
    "Running Unauthorized Code": 1,
    "Compromising Existing Credentials": 2,
    "Undermining the Access Control System Itself": 3,
    "Bypassing Primary Security System Altogether": 4,
    "AI-Specific Attack Vectors": 5,
    "Nontrivial Access to Data or Networks": 6,
    "Unauthorized Physical Access to Systems": 7,
    "Supply Chain Attacks": 8,
    "Human Intelligence": 9,
}

# Verified relevant SL5 streams and minimum adversary tiers for all 38 MWAVs
VECTOR_META: dict[str, tuple[AdversaryTier, list[SL5Stream], str]] = {
    "MWAV-01": (
        AdversaryTier.OC1,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Exploiting known, patched software vulnerabilities on unpatched systems hosting or adjacent to model weights.",
    ),
    "MWAV-02": (
        AdversaryTier.OC2,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Exploiting publicly disclosed vulnerabilities before patches are deployed or fully remediated across infrastructure.",
    ),
    "MWAV-03": (
        AdversaryTier.OC3,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Discovering and exploiting individual zero-day vulnerabilities to achieve unauthorized code execution.",
    ),
    "MWAV-04": (
        AdversaryTier.OC4,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Leveraging stockpiled or rapidly acquired zero-day exploits at scale across multiple defense layers.",
    ),
    "MWAV-05": (
        AdversaryTier.OC1,
        [SL5Stream.PERSONNEL, SL5Stream.MACHINE],
        "Manipulating personnel via phishing, pretexting, or social engineering to obtain valid credentials or access.",
    ),
    "MWAV-06": (
        AdversaryTier.OC1,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Obtaining authentication credentials via password spraying, brute-forcing, or offline hash cracking.",
    ),
    "MWAV-07": (
        AdversaryTier.OC1,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Harvesting accidentally exposed secrets, API tokens, SSH keys, or credentials from repos, logs, or configs.",
    ),
    "MWAV-08": (
        AdversaryTier.OC2,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Escalating privileges or moving laterally from an initial foothold to reach weight-bearing infrastructure.",
    ),
    "MWAV-09": (
        AdversaryTier.OC3,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Exploiting cryptographic or authentication protocol flaws inside the access control system itself.",
    ),
    "MWAV-10": (
        AdversaryTier.OC4,
        [SL5Stream.SUPPLY_CHAIN, SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Exploiting intentional backdoors inserted into cryptographic algorithms, security protocols, or commercial security products (RAND RR-A2849-1 OC4/OC5 vector).",
    ),
    "MWAV-11": (
        AdversaryTier.OC3,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Exploiting implementation bugs inside identity, authorization, or policy-enforcement code.",
    ),
    "MWAV-12": (
        AdversaryTier.OC3,
        [SL5Stream.MACHINE, SL5Stream.PHYSICAL],
        "Compromising root keys, signing secrets, or PKI material that undermines trust in the access-control protocol.",
    ),
    "MWAV-13": (
        AdversaryTier.OC1,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Exploiting misconfigured firewalls, IAM policies, enclave boundaries, or incomplete security policy rollout.",
    ),
    "MWAV-14": (
        AdversaryTier.OC2,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Exfiltrating shadow checkpoints, backups, debug dumps, or staging copies stored outside primary weight enclaves.",
    ),
    "MWAV-15": (
        AdversaryTier.OC2,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Bypassing hardened primary access paths via legacy debug interfaces, OOB management, or weaker fallback auth.",
    ),
    "MWAV-16": (
        AdversaryTier.OC2,
        [SL5Stream.MACHINE, SL5Stream.SUPPLY_CHAIN],
        "Exploiting software bugs in ML frameworks, GPU drivers, serialization formats (e.g., pickle), or inference servers.",
    ),
    "MWAV-17": (
        AdversaryTier.OC3,
        [SL5Stream.SUPPLY_CHAIN, SL5Stream.MACHINE],
        "Subverting third-party ML libraries, base models, datasets, or container images to trigger weight compromise.",
    ),
    "MWAV-18": (
        AdversaryTier.OC2,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Using adversarial prompts or prompt injection against tool-using AI systems to trigger unauthorized code execution.",
    ),
    "MWAV-19": (
        AdversaryTier.OC4,
        [SL5Stream.MACHINE, SL5Stream.NETWORK],
        "Recovering exact or high-fidelity model parameters through mathematical/cryptanalytic black-box API queries (RAND RR-A2849-1 OC4/OC5 vector).",
    ),
    "MWAV-20": (
        AdversaryTier.OC3,
        [SL5Stream.NETWORK, SL5Stream.MACHINE],
        "Querying a frontier model at scale to train a surrogate student model replicating frontier capabilities.",
    ),
    "MWAV-21": (
        AdversaryTier.OC4,
        [SL5Stream.NETWORK, SL5Stream.PHYSICAL],
        "Bridging air-gapped networks digitally via removable media, covert RF/optical channels, or misrouted management planes.",
    ),
    "MWAV-22": (
        AdversaryTier.OC4,
        [SL5Stream.PHYSICAL, SL5Stream.MACHINE],
        "Extracting cryptographic keys or sensitive data via TEMPEST electromagnetic, power, acoustic, or microarchitectural side-channel emanations (RAND RR-A2849-1 OC4/OC5 vector).",
    ),
    "MWAV-23": (
        AdversaryTier.OC3,
        [SL5Stream.NETWORK, SL5Stream.PHYSICAL],
        "Intercepting inter-facility fiber, rack interconnects, or internal traffic via wiretaps or passive eavesdropping.",
    ),
    "MWAV-24": (
        AdversaryTier.OC3,
        [SL5Stream.PHYSICAL, SL5Stream.PERSONNEL],
        "Gaining unauthorized hands-on physical access to datacenter racks, storage servers, or enclave workstations.",
    ),
    "MWAV-25": (
        AdversaryTier.OC2,
        [SL5Stream.PHYSICAL, SL5Stream.PERSONNEL],
        "Introducing malicious USB drives, hardware keyloggers, or wireless implants into offices or datacenter floors.",
    ),
    "MWAV-26": (
        AdversaryTier.OC2,
        [SL5Stream.PHYSICAL, SL5Stream.PERSONNEL],
        "Compromising employee laptops, hardware tokens, or access devices outside controlled facilities (travel, home, offices).",
    ),
    "MWAV-27": (
        AdversaryTier.OC4,
        [SL5Stream.PHYSICAL, SL5Stream.PERSONNEL],
        "Defeating or bypassing physical perimeter barriers, mantraps, badge readers, or intrusion detection systems (RAND RR-A2849-1 OC4/OC5 vector).",
    ),
    "MWAV-28": (
        AdversaryTier.OC4,
        [SL5Stream.PHYSICAL, SL5Stream.MACHINE, SL5Stream.SUPPLY_CHAIN],
        "Defeating hardware security mechanisms via voltage glitching, decapping, bus probing, or interdicted hardware implants (RAND RR-A2849-1 OC4/OC5 vector).",
    ),
    "MWAV-29": (
        AdversaryTier.OC5,
        [SL5Stream.PHYSICAL],
        "Conducting a forcible armed physical intrusion into a frontier AI datacenter to seize hardware or weights (RAND RR-A2849-1 OC5 vector).",
    ),
    "MWAV-30": (
        AdversaryTier.OC5,
        [SL5Stream.PHYSICAL],
        "Sovereign military seizure or wartime takeover of datacenter facilities (RAND RR-A2849-1 OC5 vector; outside commercial facility technical controls).",
    ),
    "MWAV-31": (
        AdversaryTier.OC3,
        [SL5Stream.SUPPLY_CHAIN, SL5Stream.MACHINE],
        "Compromising third-party hardware, network appliances, cloud/DCIM equipment, or operational services used by the lab.",
    ),
    "MWAV-32": (
        AdversaryTier.OC3,
        [SL5Stream.SUPPLY_CHAIN, SL5Stream.MACHINE],
        "Injecting malicious payloads into open-source libraries, build pipelines, compilers, or infrastructure-as-code dependencies.",
    ),
    "MWAV-33": (
        AdversaryTier.OC3,
        [SL5Stream.SUPPLY_CHAIN, SL5Stream.PERSONNEL],
        "Exploiting privileged maintenance vendors, facility contractors, or third-party service providers with system/site access.",
    ),
    "MWAV-34": (
        AdversaryTier.OC3,
        [SL5Stream.PERSONNEL],
        "Recruiting an authorized insider via financial bribery, ideological persuasion, or covert cooperation.",
    ),
    "MWAV-35": (
        AdversaryTier.OC3,
        [SL5Stream.PERSONNEL],
        "Coercing or blackmailing vetted personnel or family members to exfiltrate weights or disable controls.",
    ),
    "MWAV-36": (
        AdversaryTier.OC4,
        [SL5Stream.PERSONNEL],
        "Placing a state intelligence operative as a hired employee or researcher inside the AI laboratory.",
    ),
    "MWAV-37": (
        AdversaryTier.OC4,
        [SL5Stream.PERSONNEL],
        "Exerting legal, corporate, board-level, or state organizational leverage to compel weight disclosure.",
    ),
    "MWAV-38": (
        AdversaryTier.OC3,
        [SL5Stream.PERSONNEL, SL5Stream.MACHINE],
        "Abusing legitimate organizationally approved access to copy or exfiltrate weights without triggering technical blocks.",
    ),
}

# The 7 OC4/OC5 vectors excluded from RAND SL3 (RR-A4704-1) and grounded in RAND RR-A2849-1 (Nevo et al., 2024)
OC4_OC5_SEVEN: list[dict[str, Any]] = [
    {
        "id": "MWAV-10",
        "name": "Intentional backdoors in algorithms, protocols, or products",
        "category": "Undermining the Access Control System Itself",
    },
    {
        "id": "MWAV-19",
        "name": "Model extraction (exact / cryptanalytic parameter extraction via API)",
        "category": "AI-Specific Attack Vectors",
    },
    {
        "id": "MWAV-22",
        "name": "Side-channel attacks",
        "category": "Nontrivial Access to Data or Networks",
    },
    {
        "id": "MWAV-27",
        "name": "Evasion of physical access controls",
        "category": "Unauthorized Physical Access to Systems",
    },
    {
        "id": "MWAV-28",
        "name": "Penetration of hardware security",
        "category": "Unauthorized Physical Access to Systems",
    },
    {
        "id": "MWAV-29",
        "name": "Armed break-in",
        "category": "Unauthorized Physical Access to Systems",
    },
    {
        "id": "MWAV-30",
        "name": "Military takeover",
        "category": "Unauthorized Physical Access to Systems",
    },
]


def _load_appendix_a_feasibility() -> dict[str, str]:
    xlsx = RAW_DIR / "rand_sl3_appendix_a.xlsx"
    if not xlsx.exists():
        return {}
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx) as z:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                ss.append(
                    "".join(
                        t.text or ""
                        for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                )
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        out: dict[str, str] = {}
        for row in sheet.findall(".//m:sheetData/m:row", ns):
            vals = []
            for c in row.findall("m:c", ns):
                t = c.attrib.get("t")
                v = c.find("m:v", ns)
                if v is None:
                    vals.append("")
                elif t == "s":
                    vals.append(ss[int(v.text)])
                else:
                    vals.append(v.text or "")
            if len(vals) >= 3 and vals[1] and vals[2].isdigit():
                out[vals[1].strip()] = vals[2].strip()
        return out


def build_rand_38_vectors() -> list[RANDVector]:
    rand_js = (RAW_DIR / "rand_sl3-controls-data.js").read_text(encoding="utf-8")
    rand_data = json.loads(
        re.search(r"const\s+sl3ControlsData\s*=\s*(\{.*\})\s*;?\s*$", rand_js, re.S).group(1)
    )
    oc3_feas = _load_appendix_a_feasibility()

    by_id: dict[str, RANDVector] = {}
    for t in rand_data["threats_info"]["threats"]:
        vid = t["id"]
        tier, streams, desc = VECTOR_META[vid]
        feas = oc3_feas.get(t["name"].strip())
        if feas:
            desc = f"{desc} (RAND SL3 Appendix A OC3 feasibility rating: {feas}/5.)"
        by_id[vid] = RANDVector(
            vector_id=vid,
            title=t["name"],
            category_id=CATEGORY_NUM_MAP[t["category"]],
            category_name=t["category"],
            in_rand_sl3_dataset=True,
            min_adversary_tier=tier,
            relevant_streams=streams,
            description=desc,
            source_citation=(
                "RAND RR-A4704-1 (Aguirre et al., 2026), MIT repo "
                "RANDCorporation/achieving-ai-model-weight-sl3 (sl3-controls-data.js), "
                "derived from RAND RR-A2849-1 (Nevo et al., 2024)."
            ),
        )

    for item in OC4_OC5_SEVEN:
        vid = item["id"]
        tier, streams, desc = VECTOR_META[vid]
        by_id[vid] = RANDVector(
            vector_id=vid,
            title=item["name"],
            category_id=CATEGORY_NUM_MAP[item["category"]],
            category_name=item["category"],
            in_rand_sl3_dataset=False,
            min_adversary_tier=tier,
            relevant_streams=streams,
            description=desc,
            source_citation=(
                "RAND RR-A2849-1 (Nevo et al., 2024), Securing AI Model Weights "
                "(OC4/OC5 attack vector excluded from the SL3 31-vector subset in RR-A4704-1)."
            ),
        )

    ordered = [by_id[f"MWAV-{i:02d}"] for i in range(1, 39)]
    assert len(ordered) == 38
    assert sum(1 for v in ordered if v.in_rand_sl3_dataset) == 31
    assert sum(1 for v in ordered if not v.in_rand_sl3_dataset) == 7
    return ordered


# ---------------------------------------------------------------------------
# 3. Build data/gt_sl5_rand_mapping.json
# ---------------------------------------------------------------------------

# Curated OC4/OC5 and SL5-exclusive mappings grounded strictly in SL5 Standard v0.1.4 text.
# Each entry: (control_id, vector_id, effectiveness, citation_excerpt)
SL5_OC5_CURATED_EDGES: list[tuple[str, str, str, str]] = [
    # AC-3(2) Dual Authorization
    ("AC-3(2)", "MWAV-12", "primary", "SL5 v0.1.4 AC-3(2): dual authorization on operations involving covered models or cryptographic keys."),
    ("AC-3(2)", "MWAV-34", "primary", "SL5 v0.1.4 AC-3(2): dual authorization reduces single-actor insider compromise risk."),
    ("AC-3(2)", "MWAV-35", "primary", "SL5 v0.1.4 AC-3(2): dual authorization mitigates coerced single-insider exfiltration."),
    ("AC-3(2)", "MWAV-36", "primary", "SL5 v0.1.4 AC-3(2): dual authorization with highest PS-2 designation mitigates covert operative placement."),
    ("AC-3(2)", "MWAV-37", "supporting", "SL5 v0.1.4 AC-3(2): dual authorization constrains unilateral organizational-leverage weight access."),
    ("AC-3(2)", "MWAV-38", "primary", "SL5 v0.1.4 AC-3(2): prevents single authorized user from unilaterally executing privileged weight operations."),
    # AC-4, AC-4(9), AC-4(15) Information Flow Enforcement & Adversarial Data Screening
    ("AC-4", "MWAV-13", "supporting", "SL5 v0.1.4 AC-4: enforces strict information-flow staging isolation on all external data."),
    ("AC-4", "MWAV-17", "primary", "SL5 v0.1.4 AC-4: isolates external training/ML inputs to block backdoor and supply-chain payloads."),
    ("AC-4", "MWAV-18", "primary", "SL5 v0.1.4 AC-4: controls inference input flows carrying jailbreak or prompt-triggered payloads."),
    ("AC-4", "MWAV-21", "primary", "SL5 v0.1.4 AC-4: restricts cross-boundary transfer into the air-gapped SL5 Network."),
    ("AC-4", "MWAV-32", "supporting", "SL5 v0.1.4 AC-4: gates external code and artifacts before entry into internal SL5 systems."),
    ("AC-4(9)", "MWAV-17", "primary", "SL5 v0.1.4 AC-4(9): requires human review of quarantined external ML data prior to clearance."),
    ("AC-4(9)", "MWAV-18", "supporting", "SL5 v0.1.4 AC-4(9): human review of flagged adversarial inputs before internal transfer."),
    ("AC-4(9)", "MWAV-21", "primary", "SL5 v0.1.4 AC-4(9): human-reviewed cross-domain transfer guard across air-gap boundary."),
    ("AC-4(9)", "MWAV-32", "supporting", "SL5 v0.1.4 AC-4(9): manual quarantine review of suspicious external artifacts."),
    ("AC-4(15)", "MWAV-17", "primary", "SL5 v0.1.4 AC-4(15): automated detection of adversarial poisoning/backdoor payloads in external inputs."),
    ("AC-4(15)", "MWAV-18", "primary", "SL5 v0.1.4 AC-4(15): detects jailbreak and prompt-triggered adversarial content as unsanctioned information."),
    ("AC-4(15)", "MWAV-21", "supporting", "SL5 v0.1.4 AC-4(15): screens boundary-crossing flows for covert/unsanctioned content."),
    # PE-2(3), PE-3(8), PE-19, PE-19(1) Physical & ICD 705 / TEMPEST
    ("PE-2(3)", "MWAV-24", "primary", "SL5 v0.1.4 PE-2(3): formal physical-access authorization and proportional PS-3 vetting for unescorted Red Zone access."),
    ("PE-2(3)", "MWAV-25", "supporting", "SL5 v0.1.4 PE-2(3): restricts unescorted Red Zone entry where portable devices could be planted."),
    ("PE-2(3)", "MWAV-27", "primary", "SL5 v0.1.4 PE-2(3): restricts unescorted physical access with escort enforcement for lower-vetted personnel."),
    ("PE-2(3)", "MWAV-33", "primary", "SL5 v0.1.4 PE-2(3): prevents unescorted vendor/contractor physical access to Red Zones."),
    ("PE-2(3)", "MWAV-38", "supporting", "SL5 v0.1.4 PE-2(3): scopes physical authorizations strictly to role-justified compartments."),
    ("PE-3(8)", "MWAV-24", "primary", "SL5 v0.1.4 PE-3(8): interlocking mantraps with MFA and anti-tailgating at all Red Zone entry points."),
    ("PE-3(8)", "MWAV-25", "supporting", "SL5 v0.1.4 PE-3(8): entry/exit mantrap screening deters smuggling of unauthorized portable devices."),
    ("PE-3(8)", "MWAV-27", "primary", "SL5 v0.1.4 PE-3(8): anti-tailgating vestibules directly defeat physical access-control evasion."),
    ("PE-3(8)", "MWAV-29", "supporting", "SL5 v0.1.4 PE-3(8): hardened interlocking mantrap vestibules delay forcible physical intrusion."),
    ("PE-19", "MWAV-22", "primary", "SL5 v0.1.4 PE-19 & Sec 2: controls compromising electromagnetic, acoustic, and power emanations."),
    ("PE-19", "MWAV-23", "supporting", "SL5 v0.1.4 PE-19: limits unintentional signal leakage susceptible to passive eavesdropping."),
    ("PE-19(1)", "MWAV-22", "primary", "SL5 v0.1.4 PE-19(1): TEMPEST/1-92 RF shielding, power conditioning, and bidirectional emissions policy defeat side-channel attacks."),
    ("PE-19(1)", "MWAV-23", "primary", "SL5 v0.1.4 PE-19(1): RF and acoustic perimeter shielding blocks remote electromagnetic/acoustic eavesdropping."),
    ("PE-19(1)", "MWAV-21", "supporting", "SL5 v0.1.4 PE-19(1): bidirectional emissions policy resists inbound/outbound RF air-gap bridging."),
    # SA-17, SA-20, SA-21 Supply Chain Architecture & Developer Screening
    ("SA-17", "MWAV-10", "primary", "SL5 v0.1.4 SA-17: SP 800-161 security architecture review counters intentional backdoors in critical components."),
    ("SA-17", "MWAV-11", "supporting", "SL5 v0.1.4 SA-17: security architecture assurance reduces systemic flaws in access-control components."),
    ("SA-17", "MWAV-28", "supporting", "SL5 v0.1.4 SA-17: hardware security architecture design mitigates physical/hardware penetration."),
    ("SA-17", "MWAV-31", "primary", "SL5 v0.1.4 SA-17: addresses supply-chain resilience in acquired equipment and services."),
    ("SA-17", "MWAV-32", "supporting", "SL5 v0.1.4 SA-17: embeds security architecture controls into integrated codebase components."),
    ("SA-20", "MWAV-10", "primary", "SL5 v0.1.4 SA-20: customized development of critical components mitigates untrusted commercial backdoors."),
    ("SA-20", "MWAV-28", "primary", "SL5 v0.1.4 SA-20: custom-developed hardened components reduce hardware-implant exposure."),
    ("SA-20", "MWAV-31", "primary", "SL5 v0.1.4 SA-20: replaces unacceptable third-party supply-chain equipment with custom verified components."),
    ("SA-21", "MWAV-10", "primary", "SL5 v0.1.4 SA-21: developer screening for critical hardware/software environments deters backdoor insertion."),
    ("SA-21", "MWAV-31", "supporting", "SL5 v0.1.4 SA-21: screens supplier developers building equipment used by the facility."),
    ("SA-21", "MWAV-32", "primary", "SL5 v0.1.4 SA-21: screens personnel with access to critical component development environments."),
    ("SA-21", "MWAV-33", "primary", "SL5 v0.1.4 SA-21: vets vendor personnel handling critical system components."),
    ("SA-21", "MWAV-36", "supporting", "SL5 v0.1.4 SA-21: counters adversary operative placement inside supplier development teams."),
    # SC-7(10), SC-7(21), SC-8(5), SC-15(3), SC-28(3), SC-29, SC-49
    ("SC-7(10)", "MWAV-14", "supporting", "SL5 v0.1.4 SC-7(10): physical outbound bandwidth cap constrains unauthorized bulk copying."),
    ("SC-7(10)", "MWAV-19", "primary", "SL5 v0.1.4 SC-7(10): physical bandwidth limitation throttles high-volume API weight extraction."),
    ("SC-7(10)", "MWAV-20", "primary", "SL5 v0.1.4 SC-7(10): outbound bandwidth cap constrains mass query-based model distillation."),
    ("SC-7(10)", "MWAV-21", "primary", "SL5 v0.1.4 SC-7(10): hardware-enforced outbound bandwidth cap prevents rapid air-gap weight exfiltration."),
    ("SC-7(10)", "MWAV-38", "primary", "SL5 v0.1.4 SC-7(10): limits weight exfiltration even if an authorized insider or other defenses fail."),
    ("SC-7(21)", "MWAV-08", "primary", "SL5 v0.1.4 SC-7(21): isolates Weight Enclaves within SL5 Network to block lateral privilege escalation."),
    ("SC-7(21)", "MWAV-13", "supporting", "SL5 v0.1.4 SC-7(21): strict single-facility Weight Enclave boundary reduces misconfiguration blast radius."),
    ("SC-7(21)", "MWAV-14", "primary", "SL5 v0.1.4 SC-7(21): confines all direct weight-access systems inside dedicated single-facility Weight Enclaves."),
    ("SC-7(21)", "MWAV-15", "primary", "SL5 v0.1.4 SC-7(21): eliminates alternate network paths to covered model weights."),
    ("SC-7(21)", "MWAV-21", "primary", "SL5 v0.1.4 SC-7(21): air-gapped Weight Enclave subnetwork isolation protects against digital air-gap bridging."),
    ("SC-8(5)", "MWAV-23", "primary", "SL5 v0.1.4 SC-8(5): Protected Distribution Systems (CNSSI 7003) protect traffic leaving Red Zones against wiretapping."),
    ("SC-8(5)", "MWAV-24", "supporting", "SL5 v0.1.4 SC-8(5): hardened alarmed conduit deters physical tapping of inter-building links."),
    ("SC-8(5)", "MWAV-27", "supporting", "SL5 v0.1.4 SC-8(5): physical PDS protection resists perimeter bypass along external cable runs."),
    ("SC-15(3)", "MWAV-21", "primary", "SL5 v0.1.4 SC-15(3): prohibits all wireless devices in Red Zones, closing RF air-gap bridges."),
    ("SC-15(3)", "MWAV-22", "supporting", "SL5 v0.1.4 SC-15(3): eliminates unauthorized wireless/acoustic transmitters inside Red Zones."),
    ("SC-15(3)", "MWAV-23", "primary", "SL5 v0.1.4 SC-15(3): prohibits cameras, microphones, and wireless eavesdropping devices in Red Zones."),
    ("SC-15(3)", "MWAV-25", "primary", "SL5 v0.1.4 SC-15(3): bans unauthorized wireless/collaborative portable devices inside Red Zones."),
    ("SC-28(3)", "MWAV-12", "primary", "SL5 v0.1.4 SC-28(3): dedicated hardware secure element protects cryptographic keys in Weight Enclave accelerators."),
    ("SC-28(3)", "MWAV-24", "primary", "SL5 v0.1.4 SC-28(3): hardware-protected key storage protects weights at rest even under physical access."),
    ("SC-28(3)", "MWAV-28", "primary", "SL5 v0.1.4 SC-28(3): dedicated secure element hardens key material against hardware probing."),
    ("SC-29", "MWAV-10", "primary", "SL5 v0.1.4 SC-29: two inline PQ encryptors from different suppliers/algorithm families mitigate single-vendor backdoors."),
    ("SC-29", "MWAV-09", "primary", "SL5 v0.1.4 SC-29: cryptographic algorithm diversity hedges against cryptanalytic breaks in one algorithm family."),
    ("SC-29", "MWAV-23", "primary", "SL5 v0.1.4 SC-29: dual diverse inline encryptors harden inter-facility links against nation-state wiretapping."),
    ("SC-49", "MWAV-03", "primary", "SL5 v0.1.4 SC-49: hardware-enforced accelerator isolation denies compromised host OS access even after zero-day RCE."),
    ("SC-49", "MWAV-04", "primary", "SL5 v0.1.4 SC-49: independent accelerator security domain survives host compromise by zero-days at scale."),
    ("SC-49", "MWAV-08", "primary", "SL5 v0.1.4 SC-49: blocks privilege escalation from compromised host CPU into accelerator weight memory."),
    ("SC-49", "MWAV-16", "primary", "SL5 v0.1.4 SC-49: confines ML host-stack exploits from reading weights inside accelerator memory."),
    ("SC-49", "MWAV-28", "supporting", "SL5 v0.1.4 SC-49: hardware-enforced separation establishes an independent security domain on the accelerator."),
    # SI-3(10), SI-7(10), SI-7(15)
    ("SI-3(10)", "MWAV-17", "supporting", "SL5 v0.1.4 SI-3(10): retains detected adversarial/poisoning samples to improve ML supply-chain defenses."),
    ("SI-3(10)", "MWAV-18", "supporting", "SL5 v0.1.4 SI-3(10): retains detected prompt-injection/adversarial payloads for forensic analysis."),
    ("SI-7(10)", "MWAV-01", "supporting", "SL5 v0.1.4 SI-7(10): hardware-verified manufacturer-signed firmware prevents unauthorized firmware modification."),
    ("SI-7(10)", "MWAV-03", "supporting", "SL5 v0.1.4 SI-7(10): blocks zero-day persistence in accelerator firmware."),
    ("SI-7(10)", "MWAV-10", "supporting", "SL5 v0.1.4 SI-7(10): rejects unsigned or tampered firmware updates via hardware-embedded verification keys."),
    ("SI-7(10)", "MWAV-28", "primary", "SL5 v0.1.4 SI-7(10): protects accelerator firmware integrity against physical/hardware tampering."),
    ("SI-7(10)", "MWAV-31", "primary", "SL5 v0.1.4 SI-7(10): prevents compromised supplier firmware updates from loading on Weight Enclave accelerators."),
    ("SI-7(15)", "MWAV-01", "primary", "SL5 v0.1.4 SI-7(15): cryptographic code-signing verification before execution blocks unauthorized code."),
    ("SI-7(15)", "MWAV-02", "primary", "SL5 v0.1.4 SI-7(15): blocks unapproved code execution via unpatched vulnerabilities on accelerators."),
    ("SI-7(15)", "MWAV-03", "primary", "SL5 v0.1.4 SI-7(15): prevents execution of unsigned zero-day payloads and operator binaries on accelerators."),
    ("SI-7(15)", "MWAV-04", "primary", "SL5 v0.1.4 SI-7(15): hardware-enforced execution signing constrains zero-day exploitation on accelerators."),
    ("SI-7(15)", "MWAV-16", "primary", "SL5 v0.1.4 SI-7(15): restricts accelerator execution strictly to signed operator binaries in ML stack."),
    ("SI-7(15)", "MWAV-17", "primary", "SL5 v0.1.4 SI-7(15): rejects unsigned malicious ML kernels introduced via supply chain."),
    ("SI-7(15)", "MWAV-18", "primary", "SL5 v0.1.4 SI-7(15): prevents prompt-triggered execution of unsigned code on Weight Enclave accelerators."),
    ("SI-7(15)", "MWAV-32", "primary", "SL5 v0.1.4 SI-7(15): blocks unsigned third-party code incorporated into operator binaries."),
    # SR-3(1), SR-3(3), SR-5(2), SR-6, SR-9, SR-9(1), SR-13
    ("SR-3(1)", "MWAV-10", "supporting", "SL5 v0.1.4 SR-3(1): supply-base diversity reduces single-vendor backdoor exposure."),
    ("SR-3(1)", "MWAV-31", "primary", "SL5 v0.1.4 SR-3(1): diversifies equipment and component suppliers to eliminate single points of compromise."),
    ("SR-3(3)", "MWAV-31", "primary", "SL5 v0.1.4 SR-3(3): flows security requirements contractually down to sub-tier hardware/service suppliers."),
    ("SR-3(3)", "MWAV-33", "primary", "SL5 v0.1.4 SR-3(3): binds sub-tier contractors with system/information access to SL5 security controls."),
    ("SR-5(2)", "MWAV-10", "primary", "SL5 v0.1.4 SR-5(2): pre-acceptance sample assessment of AI accelerators tests for hidden backdoors or broken isolation."),
    ("SR-5(2)", "MWAV-28", "primary", "SL5 v0.1.4 SR-5(2): verifies accelerator hardware security features and memory isolation before deployment."),
    ("SR-5(2)", "MWAV-31", "primary", "SL5 v0.1.4 SR-5(2): acceptance testing catches compromised or non-conforming supplier accelerators."),
    ("SR-6", "MWAV-10", "supporting", "SL5 v0.1.4 SR-6: continuous supplier security assessments surface compromised vendor baselines."),
    ("SR-6", "MWAV-31", "primary", "SL5 v0.1.4 SR-6: continuous evaluation of equipment and service suppliers against baseline security criteria."),
    ("SR-6", "MWAV-32", "supporting", "SL5 v0.1.4 SR-6: evaluates software/infrastructure suppliers against baseline integrity practices."),
    ("SR-6", "MWAV-33", "primary", "SL5 v0.1.4 SR-6: continuously assesses vendors granted facility or information access."),
    ("SR-9", "MWAV-10", "supporting", "SL5 v0.1.4 SR-9: tamper detection helps uncover unauthorized hardware modifications."),
    ("SR-9", "MWAV-24", "primary", "SL5 v0.1.4 SR-9: tamper resistance protects accelerators where weights exist unencrypted during computation."),
    ("SR-9", "MWAV-28", "primary", "SL5 v0.1.4 SR-9: comprehensive hardware tamper protection directly counters hardware security penetration."),
    ("SR-9", "MWAV-31", "primary", "SL5 v0.1.4 SR-9: tamper-evident protection detects hardware interdiction in transit."),
    ("SR-9(1)", "MWAV-10", "primary", "SL5 v0.1.4 SR-9(1): lifecycle anti-tamper across design, manufacturing, and integration deters foundry backdoors."),
    ("SR-9(1)", "MWAV-28", "primary", "SL5 v0.1.4 SR-9(1): multi-stage chip anti-tamper directly defends against physical/silicon probing."),
    ("SR-9(1)", "MWAV-31", "primary", "SL5 v0.1.4 SR-9(1): protects hardware components across multiple supply-chain lifecycle stages."),
    ("SR-13", "MWAV-10", "supporting", "SL5 v0.1.4 SR-13: criticality-based supplier inventory tracks provenance of high-risk cryptographic/hardware vendors."),
    ("SR-13", "MWAV-31", "primary", "SL5 v0.1.4 SR-13 (NIST SP 800-161r1): maintains criticality-based inventory of all hardware/service suppliers."),
    ("SR-13", "MWAV-32", "supporting", "SL5 v0.1.4 SR-13: tracks suppliers of critical code and infrastructure components."),
    ("SR-13", "MWAV-33", "primary", "SL5 v0.1.4 SR-13: inventories vendors with direct or indirect access to critical facility assets."),
    # Overlapping 32 SL5 controls mapped to the 7 OC4/OC5 MWAVs where strictly warranted by SL5/NIST text
    # NOTE: PE-3 is strictly NOT mapped to MWAV-16 (MUT-E2); CM-7(5) is strictly NOT mapped to MWAV-28 (MUT-E3).
    # NOTE: MWAV-30 (Military takeover) has NO primary technical control (documented OC5 sovereign-authority residual gap).
    ("IA-3", "MWAV-10", "supporting", "SL5 v0.1.4 IA-3: hardware root-of-trust device authentication detects unauthenticated/substituted hardware."),
    ("IA-3", "MWAV-28", "supporting", "SL5 v0.1.4 IA-3: cryptographic accelerator identity rooted in hardware resists hardware substitution."),
    ("PE-2", "MWAV-27", "primary", "SL5 v0.1.4 PE-2: formal physical access authorization lists govern Red Zone entry."),
    ("PE-3", "MWAV-27", "primary", "SL5 v0.1.4 PE-3 & Sec 2 ICD 705: physical access control & IDS detect and resist perimeter evasion."),
    ("PE-3", "MWAV-29", "partial", "SL5 v0.1.4 PE-3 & Sec 2 ICD 705: hardened perimeter construction & 5-min IDS response partially delay armed intrusion."),
    ("SA-4", "MWAV-10", "primary", "SL5 v0.1.4 SA-4: acquisition contracts mandate verifiable hardware root-of-trust and attestation features."),
    ("SA-4", "MWAV-22", "primary", "SL5 v0.1.4 SA-4: requires NSA 94-106 Figure 1 shielded rack enclosures (1 kHz-10 GHz) for Weight Enclaves."),
    ("SA-4", "MWAV-28", "primary", "SL5 v0.1.4 SA-4: specifies hardware tamper protection and device-controlled memory isolation in accelerator procurement."),
    ("SA-11", "MWAV-10", "primary", "SL5 v0.1.4 SA-11: developer testing and counterfeit/origin verification detect hidden component backdoors."),
    ("SA-11", "MWAV-28", "supporting", "SL5 v0.1.4 SA-11: hardware security testing verifies component integrity prior to deployment."),
    ("SC-7", "MWAV-19", "supporting", "SL5 v0.1.4 SC-7: prohibiting external network connections eliminates public API attack surfaces for weight extraction."),
    ("SC-8(1)", "MWAV-22", "supporting", "SL5 v0.1.4 SC-8(1): accelerator interconnect encryption protects chip-to-chip buses from physical snooping."),
    ("SC-12", "MWAV-10", "supporting", "SL5 v0.1.4 SC-12: rigorous key management constrains cryptographic protocol subversion."),
    ("SC-13", "MWAV-10", "supporting", "SL5 v0.1.4 SC-13: vetted post-quantum algorithms per national guidance mitigate weakened cryptographic primitives."),
    ("SC-13", "MWAV-22", "supporting", "SL5 v0.1.4 SC-13: FIPS-validated cryptographic modules implement side-channel-resistant primitives."),
    ("SC-32", "MWAV-22", "supporting", "SL5 v0.1.4 SC-32: physical and logical partitioning of Weight Enclaves limits cross-tenant microarchitectural side channels."),
    ("SI-4", "MWAV-19", "supporting", "SL5 v0.1.4 SI-4: system monitoring detects anomalous query patterns indicative of model extraction."),
    ("SI-4", "MWAV-27", "supporting", "SL5 v0.1.4 SI-4 & ICD 705 Ch 7: continuous monitoring and IDS alerting detect physical access anomalies."),
    ("SI-7(9)", "MWAV-10", "primary", "SL5 v0.1.4 SI-7(9): hardware root-of-trust boot verification and attestation detect persistent firmware backdoors."),
    ("SI-7(9)", "MWAV-28", "primary", "SL5 v0.1.4 SI-7(9): hardware-rooted boot integrity checks detect physical firmware tampering."),
    ("SR-10", "MWAV-28", "primary", "SL5 v0.1.4 SR-10: physical inspection of critical hardware detects tampering or interdiction implants."),
    ("SR-11", "MWAV-10", "primary", "SL5 v0.1.4 SR-11: QBL/QML component authenticity prevents counterfeit backdoored hardware."),
    ("SR-11", "MWAV-28", "supporting", "SL5 v0.1.4 SR-11: authentic hardware provenance reduces counterfeit/implantable silicon risk."),
    ("RA-3", "MWAV-30", "partial", "SL5 v0.1.4 RA-3 & Sec 1.1: risk assessment documents sovereign/geopolitical military-takeover risk outside technical facility controls."),
    ("IR-4", "MWAV-30", "partial", "SL5 v0.1.4 IR-4: emergency incident-response procedures (e.g., cryptographic key zeroization) provide partial contingency against forcible takeover."),
]


def build_gt_mapping(
    controls: list[SL5Control], vectors: list[RANDVector]
) -> list[ControlVectorMappingEdge]:
    rand_js = (RAW_DIR / "rand_sl3-controls-data.js").read_text(encoding="utf-8")
    rand_data = json.loads(
        re.search(r"const\s+sl3ControlsData\s*=\s*(\{.*\})\s*;?\s*$", rand_js, re.S).group(1)
    )
    ctrl_by_id = {c.control_id: c for c in controls}
    vec_by_id = {v.vector_id: v for v in vectors}

    edges: list[ControlVectorMappingEdge] = []
    seen_pairs: set[tuple[str, str]] = set()

    # 1. Verbatim RAND SL3 verified mappings (32 overlapping controls x 31 SL3 MWAVs = 450 edges)
    for rc in rand_data["controls"]:
        cid = norm_std_id(rc["control_id"])
        if cid not in ctrl_by_id:
            continue
        ctrl = ctrl_by_id[cid]
        for vid in rc.get("applicable_threats", []):
            if vid not in vec_by_id:
                continue
            pair = (cid, vid)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            vec = vec_by_id[vid]
            ctrl_streams = {ctrl.primary_stream, *ctrl.secondary_streams}
            eff = "primary" if (ctrl_streams & set(vec.relevant_streams)) else "supporting"
            edges.append(
                ControlVectorMappingEdge(
                    control_id=cid,
                    vector_id=vid,
                    effectiveness=eff,
                    required_assumptions=list(ctrl.prerequisite_controls),
                    provenance_tier=ProvenanceTier.RAND_SL3_VERIFIED,
                    citation=(
                        f"RAND RR-A4704-1 (RANDCorporation/achieving-ai-model-weight-sl3, "
                        f"sl3-controls-data.js, MIT License): {cid} -> {vid}."
                    ),
                )
            )

    rand_sl3_count = len(edges)
    assert rand_sl3_count == 450, f"Expected 450 RAND SL3 edges, got {rand_sl3_count}"

    # 2. Curated SL5 v0.1.4 OC4/OC5 & SL5-exclusive mappings
    for cid, vid, eff, citation in SL5_OC5_CURATED_EDGES:
        assert cid in ctrl_by_id, f"Unknown control {cid}"
        assert vid in vec_by_id, f"Unknown vector {vid}"
        pair = (cid, vid)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        ctrl = ctrl_by_id[cid]
        edges.append(
            ControlVectorMappingEdge(
                control_id=cid,
                vector_id=vid,
                effectiveness=eff,  # type: ignore[arg-type]
                required_assumptions=list(ctrl.prerequisite_controls),
                provenance_tier=ProvenanceTier.SL5_OC5_CURATED,
                citation=citation,
            )
        )

    # Anti-slop invariants check (MUT-E2 & MUT-E3)
    assert ("PE-3", "MWAV-16") not in seen_pairs
    assert ("CM-7(5)", "MWAV-28") not in seen_pairs

    # Sort deterministically
    edges.sort(key=lambda e: (e.control_id, e.vector_id))
    return edges


def write_catalogs() -> None:
    controls = build_sl5_controls()
    vectors = build_rand_38_vectors()
    gt_edges = build_gt_mapping(controls, vectors)

    (DATA_DIR / "sl5_controls.json").write_text(
        json.dumps([c.model_dump(mode="json") for c in controls], indent=2) + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "rand_38_vectors.json").write_text(
        json.dumps([v.model_dump(mode="json") for v in vectors], indent=2) + "\n",
        encoding="utf-8",
    )

    # Wrap gt_sl5_rand_mapping.json with clean metadata + edges list
    gt_payload = {
        "schema_version": "1.0.0",
        "summary": {
            "total_edges": len(gt_edges),
            "rand_sl3_verified_edges": sum(
                1 for e in gt_edges if e.provenance_tier == ProvenanceTier.RAND_SL3_VERIFIED
            ),
            "sl5_oc5_curated_edges": sum(
                1 for e in gt_edges if e.provenance_tier == ProvenanceTier.SL5_OC5_CURATED
            ),
            "sl5_controls_covered": len({e.control_id for e in gt_edges}),
            "rand_vectors_covered_total": len({e.vector_id for e in gt_edges}),
            "rand_vectors_covered_primary": len(
                {e.vector_id for e in gt_edges if e.effectiveness == "primary"}
            ),
            "documented_residual_gaps": [
                {
                    "vector_id": "MWAV-29",
                    "gap_type": "physical_kinetic_limit",
                    "note": "Armed break-in is only partially delayed by ICD 705 perimeter/mantrap/IDS (PE-3, PE-3(8)); full defeat requires armed protective force outside technical SL5 controls.",
                },
                {
                    "vector_id": "MWAV-30",
                    "gap_type": "sovereign_authority_gap",
                    "note": "Military takeover cannot be defeated by commercial facility technical controls; only risk documentation (RA-3) and emergency zeroization contingency (IR-4) apply.",
                },
            ],
        },
        "edges": [e.model_dump(mode="json") for e in gt_edges],
    }
    (DATA_DIR / "gt_sl5_rand_mapping.json").write_text(
        json.dumps(gt_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[OK] Built sl5_controls.json ({len(controls)}), "
        f"rand_38_vectors.json ({len(vectors)}), "
        f"gt_sl5_rand_mapping.json ({len(gt_edges)} edges: "
        f"{gt_payload['summary']['rand_sl3_verified_edges']} rand_sl3_verified + "
        f"{gt_payload['summary']['sl5_oc5_curated_edges']} sl5_oc5_curated)"
    )


if __name__ == "__main__":
    write_catalogs()
