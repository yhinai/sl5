"""Drop-in CI/CD CLI and SARIF 2.1.0 Exporter for SL5-Verify.

Zero-LLM-in-the-trust-base command-line interface wrapping the deterministic
Z3 SMT + NetworkX whole-facility verification kernel.

Usage:
    python -m src.cli.sl5_verify_cli audit <facility.json> --format sarif|json|text [--out report.sarif]
    python -m src.cli.sl5_verify_cli cutsets <facility.json> [--format json|text] [--top-k 15] [--out path]
    python -m src.cli.sl5_verify_cli coverage [--format json|text] [--top-k 15] [--out path]

Deterministic CI/CD Exit Codes:
    0 : PASS (zero SL5 invariant violations) or successful read-only analysis
    2 : FAIL (one or more proved Z3/NetworkX WitnessViolations)
    1 : CLI / input file / schema validation error
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from pydantic import ValidationError

from src.data.ir_schema import (
    FacilityIR,
    INVARIANT_REGISTRY,
    VerificationCertificate,
    WitnessViolation,
)
from src.data.loaders import (
    DATA_DIR,
    load_gt_mapping,
    load_rand_38_vectors,
    load_sl5_controls,
)
from src.verifier.cutset_solver import analyze_cutsets, compute_control_criticality
from src.verifier.z3_verifier import Z3FacilityVerifier

# Deterministic CI/CD exit codes
EXIT_PASS = 0
EXIT_ERROR = 1
EXIT_FAIL = 2

SARIF_SCHEMA_URI = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "SL5-Verify"
TOOL_VERSION = "1.0.0"
TOOL_INFO_URI = "https://standard.sl5.org/"

_SEVERITY_TO_SARIF_LEVEL: dict[str, str] = {
    "critical": "error",
    "high": "error",
    "medium": "warning",
    "low": "note",
}

_SEVERITY_TO_SECURITY_SCORE: dict[str, str] = {
    "critical": "9.5",
    "high": "8.0",
    "medium": "5.5",
    "low": "3.0",
}

_INVARIANT_FULL_DESCRIPTIONS: dict[str, str] = {
    "INV-01": (
        "No directed dataflow path may exist from any model-weight-bearing asset to "
        "public_internet or corporate_lan unless every boundary-crossing edge is an "
        "inference_api or dual-authorized, guard-screened encrypted_physical_media."
    ),
    "INV-02": (
        "Every hardware_data_diode flow must be strictly unidirectional with no reverse "
        "directed path returning from lower-trust zones into SCIF or TEMPEST zones."
    ),
    "INV-03": (
        "No DCIM cooling/power or BMC OOB management asset inside SCIF, TEMPEST, or SL5 "
        "network zones may have a direct or transitive dataflow path to corporate_lan or public_internet."
    ),
    "INV-04": (
        "Every asset holding model weights or cryptographic keys must reside in an ICD 705 "
        "compliant, TEMPEST-shielded, acoustically attenuated, air-gapped SCIF or TEMPEST rack zone."
    ),
    "INV-05": (
        "Every SCIF weight enclave and TEMPEST-shielded rack zone must prohibit wireless/RF "
        "and have zero wireless_rf dataflows originating, terminating, or traversing the zone."
    ),
    "INV-06": (
        "Every physical_conduit crossing a SCIF boundary must be screened_by_guard with PE-3(8) "
        "implemented, and every actor with SenL < SenL-4 entering SCIF/TEMPEST zones must have a "
        "valid active SenL >= SenL-4 escort."
    ),
    "INV-07": (
        "No single actor (k=1) or overdue-revocation account may hold an unmediated weight "
        "exfiltration or unsigned-execution privilege cutset."
    ),
    "INV-08": (
        "Every unescorted SCIF/TEMPEST actor must be SenL >= SenL-4 and continuously vetted, and "
        "no two-party (k=2) collusion pair may bypass dual-auth (AC-3(2)) and insider monitoring (PM-12)."
    ),
    "INV-09": (
        "All weight- and key-bearing assets must enforce FIPS-validated encryption at rest "
        "(SC-28(3), SC-12, SC-13), and all secret-carrying flows must enforce encryption in transit (SC-8(1))."
    ),
    "INV-10": (
        "Every inference_api flow exiting a weight-bearing zone must cap bandwidth <= 1e6 bps, "
        "and no ai_research_sandbox may have an unscreened write path reaching untrusted zones."
    ),
    "INV-11": (
        "Every cited control_id must belong to the canonical 60-control SL5 v0.1.4 catalog and "
        "implemented_controls, and every target_vector_id must belong to RAND MWAV-01..MWAV-38."
    ),
    "INV-12": (
        "Every ControlClaim (control_id, target_vector_id) must be supported by the verified "
        "SL5 x RAND applicability matrix, rejecting cross-domain security slop."
    ),
    "INV-13": (
        "Every claimed SL5 control must have all formal prerequisite_controls present in "
        "implemented_controls and contain no circular assumed_controls dependency cycle."
    ),
    "INV-14": (
        "Critical enclave assets (gpu_cluster, weight_storage, hsm_kms, data_diode, "
        "cross_domain_guard) must enforce allowlisted code, verified firmware, verified "
        "supply-chain provenance, and intact tamper-evident seals."
    ),
    "INV-15": (
        "Actors holding guard_operator, credential_admin, or firmware_update privileges on "
        "critical enclave control-plane assets must be SenL >= SenL-4, continuously vetted, "
        "active, and free of overdue revocations."
    ),
}


def _to_camel_case(title: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", title)
    return "".join(t[:1].upper() + t[1:] for t in tokens) or "SL5Invariant"


def _infer_entity_kind(entity_id: str, facility: Optional[FacilityIR] = None) -> str:
    if facility is not None:
        if any(z.zone_id == entity_id for z in facility.zones):
            return "zone"
        if any(a.asset_id == entity_id for a in facility.assets):
            return "asset"
        if any(f.flow_id == entity_id for f in facility.dataflows):
            return "dataflow"
        if any(ac.actor_id == entity_id for ac in facility.actors):
            return "actor"
        if any(cl.claim_id == entity_id for cl in facility.control_claims):
            return "control_claim"
    if entity_id.startswith("z_"):
        return "zone"
    if entity_id.startswith("a_"):
        return "asset"
    if entity_id.startswith("f_"):
        return "dataflow"
    if entity_id.startswith("u_"):
        return "actor"
    if entity_id.startswith("cl_"):
        return "control_claim"
    if entity_id.startswith("MWAV-"):
        return "rand_vector"
    return "sl5_entity"


def _violation_fingerprint(facility_id: str, violation: WitnessViolation) -> str:
    payload = json.dumps(
        {
            "facility_id": facility_id,
            "invariant_id": violation.invariant_id,
            "violated_entities": sorted(violation.violated_entities),
            "attack_path": violation.attack_path,
            "unsat_core": sorted(violation.unsat_core),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _build_sarif_rules() -> tuple[list[dict[str, Any]], dict[str, int]]:
    rules: list[dict[str, Any]] = []
    rule_index_map: dict[str, int] = {}
    for idx, inv_id in enumerate(sorted(INVARIANT_REGISTRY.keys())):
        info = INVARIANT_REGISTRY[inv_id]
        category = info["category"].value
        title = info["title"]
        controls = list(info["primary_controls"])
        full_desc = _INVARIANT_FULL_DESCRIPTIONS.get(inv_id, title)
        rule_index_map[inv_id] = idx
        rules.append(
            {
                "id": inv_id,
                "name": _to_camel_case(title),
                "shortDescription": {"text": f"{inv_id}: {title}"},
                "fullDescription": {"text": full_desc},
                "help": {
                    "text": (
                        f"{inv_id} ({category}): {full_desc} "
                        f"Primary SL5 v0.1.4 controls: {', '.join(controls)}."
                    )
                },
                "defaultConfiguration": {"level": "error"},
                "properties": {
                    "category": category,
                    "sl5_controls": controls,
                    "security-severity": "8.5",
                    "precision": "very-high",
                    "tags": ["security", "SL5", "OC5", category] + controls,
                },
            }
        )
    return rules, rule_index_map


def certificate_to_sarif(
    certificate: VerificationCertificate,
    artifact_uri: str = "facility.json",
    facility: Optional[FacilityIR] = None,
) -> dict[str, Any]:
    """Convert a deterministic VerificationCertificate into a valid SARIF 2.1.0 document."""
    rules, rule_index_map = _build_sarif_rules()
    results: list[dict[str, Any]] = []

    for v in certificate.violations:
        inv_info = INVARIANT_REGISTRY.get(v.invariant_id, {})
        sl5_controls = list(inv_info.get("primary_controls", []))
        level = _SEVERITY_TO_SARIF_LEVEL.get(v.severity, "error")

        msg_parts = [f"[{v.invariant_id}] {v.explanation}"]
        if v.violated_entities:
            msg_parts.append(f"Violated entities: {', '.join(v.violated_entities)}.")
        if v.attack_path:
            msg_parts.append(f"Attack path: {' -> '.join(v.attack_path)}.")
        if v.unsat_core:
            msg_parts.append(f"Z3 UNSAT core: {', '.join(v.unsat_core)}.")
        if sl5_controls:
            msg_parts.append(f"SL5 controls: {', '.join(sl5_controls)}.")

        logical_locations = [
            {
                "name": ent,
                "fullyQualifiedName": f"{certificate.facility_id}/{ent}",
                "kind": _infer_entity_kind(ent, facility=facility),
            }
            for ent in v.violated_entities
        ]

        location_entry: dict[str, Any] = {
            "physicalLocation": {
                "artifactLocation": {"uri": artifact_uri},
            },
        }
        if logical_locations:
            location_entry["logicalLocations"] = logical_locations

        sarif_result: dict[str, Any] = {
            "ruleId": v.invariant_id,
            "ruleIndex": rule_index_map.get(v.invariant_id, 0),
            "level": level,
            "kind": "fail",
            "message": {"text": " ".join(msg_parts)},
            "locations": [location_entry],
            "fingerprints": {
                "sl5VerifyViolationHash/v1": _violation_fingerprint(
                    certificate.facility_id, v
                )
            },
            "properties": {
                "invariant_id": v.invariant_id,
                "category": v.category.value,
                "severity": v.severity,
                "security-severity": _SEVERITY_TO_SECURITY_SCORE.get(v.severity, "8.0"),
                "violated_entities": list(v.violated_entities),
                "attack_path": list(v.attack_path),
                "cutset_k": v.cutset_k,
                "unsat_core": list(v.unsat_core),
                "sl5_controls": sl5_controls,
                "certificate_hash": certificate.certificate_hash,
            },
        }

        if v.attack_path:
            thread_locations = []
            for step_idx, hop in enumerate(v.attack_path):
                thread_locations.append(
                    {
                        "executionOrder": step_idx + 1,
                        "location": {
                            "physicalLocation": {
                                "artifactLocation": {"uri": artifact_uri},
                            },
                            "logicalLocations": [
                                {
                                    "name": hop,
                                    "fullyQualifiedName": f"{certificate.facility_id}/{hop}",
                                    "kind": _infer_entity_kind(hop, facility=facility),
                                }
                            ],
                            "message": {
                                "text": f"Step {step_idx + 1} of {v.invariant_id} witness path: {hop}"
                            },
                        },
                    }
                )
            sarif_result["codeFlows"] = [
                {
                    "message": {
                        "text": f"Witness attack path for {v.invariant_id}: {' -> '.join(v.attack_path)}"
                    },
                    "threadFlows": [{"locations": thread_locations}],
                }
            ]

        results.append(sarif_result)

    exit_code = EXIT_PASS if certificate.verdict == "PASS" else EXIT_FAIL
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "$schema": SARIF_SCHEMA_URI,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "fullName": "SL5-Verify Deterministic Z3/NetworkX Whole-Facility Formal Verifier",
                        "version": TOOL_VERSION,
                        "semanticVersion": TOOL_VERSION,
                        "informationUri": TOOL_INFO_URI,
                        "rules": rules,
                    }
                },
                "artifacts": [
                    {
                        "location": {"uri": artifact_uri},
                        "mimeType": "application/json",
                    }
                ],
                "invocations": [
                    {
                        "executionSuccessful": True,
                        "exitCode": exit_code,
                        "endTimeUtc": now_utc,
                    }
                ],
                "results": results,
                "properties": {
                    "facility_id": certificate.facility_id,
                    "verdict": certificate.verdict,
                    "violation_count": len(certificate.violations),
                    "certificate_hash": certificate.certificate_hash,
                    "solver_time_ms": certificate.solver_time_ms,
                    "verified_control_vector_coverage": certificate.verified_control_vector_coverage,
                    "k0_exposed_vectors": list(certificate.k0_exposed_vectors),
                    "k1_cutset_count": len(certificate.k1_cutsets),
                    "k2_cutset_count": len(certificate.k2_cutsets),
                },
            }
        ],
    }


def load_facility_from_path(
    path: Path,
    select: Optional[str] = None,
    case_id: Optional[str] = None,
) -> FacilityIR:
    """Load a FacilityIR from a standalone JSON, reference spec, or sabotage suite file."""
    if not path.exists():
        raise FileNotFoundError(f"Facility specification file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))

    # Case 1: List of SabotageTestCase objects (e.g., data/slop_sabotage_suite.json)
    if isinstance(raw, list):
        if not case_id:
            raise ValueError(
                f"{path} contains a list of test cases; specify --case-id (e.g. CLEAN-01 or MUT-A1)."
            )
        for item in raw:
            if isinstance(item, dict) and item.get("case_id") == case_id:
                return FacilityIR.model_validate(item["facility"])
        raise ValueError(f"case_id '{case_id}' not found in {path}.")

    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(raw).__name__}.")

    # Case 2: Wrapper containing a single SabotageTestCase
    if "facility" in raw and "zones" not in raw:
        return FacilityIR.model_validate(raw["facility"])

    # Case 3: Reference spec wrapper (e.g., data/reference_facility_spec.json)
    if "clean_reference_facility" in raw or "benchmark_facility" in raw:
        key = select or "benchmark_facility"
        if key not in raw:
            raise ValueError(
                f"Key '{key}' not found in {path}. Available keys: "
                f"{[k for k in ('clean_reference_facility', 'benchmark_facility') if k in raw]}"
            )
        return FacilityIR.model_validate(raw[key])

    # Case 4: Standard standalone FacilityIR JSON
    return FacilityIR.model_validate(raw)


def format_audit_text(certificate: VerificationCertificate, source_label: str) -> str:
    """Render a clean human-readable terminal audit report."""
    lines: list[str] = [
        "=" * 76,
        f"SL5-Verify Deterministic Formal Audit | Verdict: {certificate.verdict}",
        "=" * 76,
        f"Source           : {source_label}",
        f"Facility ID      : {certificate.facility_id}",
        f"Certificate Hash : {certificate.certificate_hash}",
        f"Solver Time (ms) : {certificate.solver_time_ms:.2f}",
        f"SL5xRAND Coverage: {certificate.verified_control_vector_coverage * 100:.1f}%",
        f"Violations       : {len(certificate.violations)}",
        f"k=0 Exposed Vecs : {len(certificate.k0_exposed_vectors)}",
        f"k=1 Cutsets      : {len(certificate.k1_cutsets)}",
        f"k=2 Cutsets      : {len(certificate.k2_cutsets)}",
    ]

    if not certificate.violations:
        lines.append("-" * 76)
        lines.append("PASS: All 15 SL5 formal invariants (INV-01..INV-15) verified satisfied.")
        lines.append("=" * 76)
        return "\n".join(lines)

    lines.append("-" * 76)
    lines.append("PROVED VIOLATIONS (Z3 SMT + NetworkX Counterexample Witnesses):")
    for idx, v in enumerate(certificate.violations, start=1):
        ctrls = INVARIANT_REGISTRY.get(v.invariant_id, {}).get("primary_controls", [])
        lines.append(
            f"  {idx}. [{v.severity.upper()}] {v.invariant_id} ({v.category.value})"
        )
        lines.append(f"     Explanation : {v.explanation}")
        lines.append(f"     Entities    : {', '.join(v.violated_entities) or '-'}")
        if v.attack_path:
            lines.append(f"     Attack Path : {' -> '.join(v.attack_path)}")
        if v.cutset_k is not None:
            lines.append(f"     Cutset k    : k={v.cutset_k}")
        if v.unsat_core:
            lines.append(f"     UNSAT Core  : {', '.join(v.unsat_core)}")
        if ctrls:
            lines.append(f"     SL5 Controls: {', '.join(ctrls)}")
    lines.append("=" * 76)
    return "\n".join(lines)


def _write_or_print(output_text: str, out_path: Optional[Path]) -> None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text + "\n", encoding="utf-8")
    else:
        print(output_text)


def cmd_audit(args: argparse.Namespace) -> int:
    facility_path = Path(args.facility)
    try:
        facility = load_facility_from_path(
            facility_path,
            select=args.select,
            case_id=args.case_id,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError, ValidationError) as exc:
        print(f"[SL5-Verify ERROR] Failed to load facility IR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    verifier = Z3FacilityVerifier(data_dir=Path(args.data_dir) if args.data_dir else None)
    cert = verifier.verify(facility)

    artifact_uri = facility_path.as_posix()
    if args.format == "sarif":
        sarif_doc = certificate_to_sarif(cert, artifact_uri=artifact_uri, facility=facility)
        rendered = json.dumps(sarif_doc, indent=2, ensure_ascii=True)
    elif args.format == "json":
        rendered = cert.model_dump_json(indent=2)
    else:
        rendered = format_audit_text(cert, source_label=artifact_uri)

    _write_or_print(rendered, Path(args.out) if args.out else None)
    return EXIT_PASS if cert.verdict == "PASS" else EXIT_FAIL


def cmd_cutsets(args: argparse.Namespace) -> int:
    facility_path = Path(args.facility)
    try:
        facility = load_facility_from_path(
            facility_path,
            select=args.select,
            case_id=args.case_id,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError, ValidationError) as exc:
        print(f"[SL5-Verify ERROR] Failed to load facility IR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    data_dir = Path(args.data_dir) if args.data_dir else DATA_DIR
    sl5_controls = list(load_sl5_controls(data_dir))
    rand_vectors = list(load_rand_38_vectors(data_dir))
    gt_mapping = list(load_gt_mapping(data_dir))

    cutset_res = analyze_cutsets(
        facility,
        sl5_controls=sl5_controls,
        rand_vectors=rand_vectors,
        gt_mapping=gt_mapping,
    )
    criticality = compute_control_criticality(
        sl5_controls=sl5_controls,
        rand_vectors=rand_vectors,
        gt_mapping=gt_mapping,
        implemented_controls=facility.implemented_controls,
    )

    payload: dict[str, Any] = {
        "facility_id": cutset_res.facility_id,
        "implemented_control_count": len(facility.implemented_controls),
        "verified_control_vector_coverage": cutset_res.verified_control_vector_coverage,
        "k0_exposed_vectors": cutset_res.k0_exposed_vectors,
        "k1_cutsets": cutset_res.k1_cutsets,
        "k2_cutsets": cutset_res.k2_cutsets,
        "k1_control_single_points": cutset_res.k1_control_single_points,
        "k2_cross_stream_cutsets": cutset_res.k2_cross_stream_cutsets,
        "top_critical_controls": criticality[: args.top_k],
    }

    if args.format == "json":
        rendered = json.dumps(payload, indent=2, ensure_ascii=True)
    else:
        lines = [
            "=" * 76,
            f"SL5-Verify Whole-Facility k-Adversary Cutset Analysis: {facility.facility_id}",
            "=" * 76,
            f"Implemented Controls : {len(facility.implemented_controls)} / {len(sl5_controls)}",
            f"Vector Coverage      : {cutset_res.verified_control_vector_coverage * 100:.1f}%",
            f"k=0 Exposed Vectors  : {len(cutset_res.k0_exposed_vectors)} {cutset_res.k0_exposed_vectors}",
            f"k=1 Insider Cutsets  : {len(cutset_res.k1_cutsets)}",
            f"k=2 Collusion Cutsets: {len(cutset_res.k2_cutsets)}",
            f"k=1 Control SPOFs    : {len(cutset_res.k1_control_single_points)}",
            f"k=2 Cross-Stream Sets: {len(cutset_res.k2_cross_stream_cutsets)}",
            "-" * 76,
            f"Top-{args.top_k} Critical Controls (Leave-One-Out Ablation):",
        ]
        for rank, item in enumerate(criticality[: args.top_k], start=1):
            lead = "LONG-LEAD" if item["long_lead_time"] else "standard "
            lines.append(
                f"  {rank:2d}. {item['control_id']:10s} [{item['primary_stream']:12s} | {lead}] "
                f"score={item['criticality_score']:3d} | k0+={item['newly_exposed_k0_count']} "
                f"| k1+={item['newly_spof_k1_count']} | depth_loss={item['total_depth_loss']}"
            )
        lines.append("=" * 76)
        rendered = "\n".join(lines)

    _write_or_print(rendered, Path(args.out) if args.out else None)
    return EXIT_PASS


def cmd_coverage(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir) if args.data_dir else DATA_DIR
    sl5_controls = list(load_sl5_controls(data_dir))
    rand_vectors = list(load_rand_38_vectors(data_dir))
    gt_mapping = list(load_gt_mapping(data_dir))

    active_edges = [e for e in gt_mapping if e.effectiveness != "none"]
    controls_by_vector: dict[str, set[str]] = defaultdict(set)
    vectors_by_control: dict[str, set[str]] = defaultdict(set)
    for edge in active_edges:
        controls_by_vector[edge.vector_id].add(edge.control_id)
        vectors_by_control[edge.control_id].add(edge.vector_id)

    sl3_vecs = [v for v in rand_vectors if v.in_rand_sl3_dataset]
    oc5_vecs = [v for v in rand_vectors if not v.in_rand_sl3_dataset]

    covered_all = [v.vector_id for v in rand_vectors if controls_by_vector.get(v.vector_id)]
    covered_sl3 = [v.vector_id for v in sl3_vecs if controls_by_vector.get(v.vector_id)]
    covered_oc5 = [v.vector_id for v in oc5_vecs if controls_by_vector.get(v.vector_id)]
    uncovered = [v.vector_id for v in rand_vectors if not controls_by_vector.get(v.vector_id)]

    stream_counts = dict(sorted(Counter(c.primary_stream.value for c in sl5_controls).items()))
    family_counts = dict(sorted(Counter(c.family for c in sl5_controls).items()))
    provenance_counts = dict(sorted(Counter(e.provenance_tier.value for e in active_edges).items()))

    criticality = compute_control_criticality(
        sl5_controls=sl5_controls,
        rand_vectors=rand_vectors,
        gt_mapping=gt_mapping,
    )

    payload: dict[str, Any] = {
        "sl5_standard_version": "0.1.4",
        "total_sl5_controls": len(sl5_controls),
        "rand_sl3_overlapping_controls": sum(1 for c in sl5_controls if c.in_rand_sl3),
        "sl5_exclusive_controls": sum(1 for c in sl5_controls if not c.in_rand_sl3),
        "long_lead_time_controls": sum(1 for c in sl5_controls if c.long_lead_time),
        "total_rand_vectors": len(rand_vectors),
        "covered_vectors_total": len(covered_all),
        "coverage_rate_total": round(len(covered_all) / len(rand_vectors), 6),
        "rand_sl3_31_vectors_covered": len(covered_sl3),
        "oc4_oc5_7_vectors_covered": len(covered_oc5),
        "uncovered_vectors": uncovered,
        "total_active_mapping_edges": len(active_edges),
        "edges_by_provenance": provenance_counts,
        "controls_by_stream": stream_counts,
        "controls_by_family": family_counts,
        "top_critical_controls": criticality[: args.top_k],
    }

    if args.format == "json":
        rendered = json.dumps(payload, indent=2, ensure_ascii=True)
    else:
        lines = [
            "=" * 76,
            "SL5 Standard v0.1.4 x RAND 38-MWAV Deterministic Coverage Summary",
            "=" * 76,
            f"SL5 Controls         : {payload['total_sl5_controls']} total "
            f"({payload['rand_sl3_overlapping_controls']} RAND-SL3 overlap, "
            f"{payload['sl5_exclusive_controls']} SL5-exclusive, "
            f"{payload['long_lead_time_controls']} long-lead-time)",
            f"RAND 38 Vectors      : {payload['covered_vectors_total']} / {payload['total_rand_vectors']} "
            f"covered ({payload['coverage_rate_total'] * 100:.1f}%)",
            f"  - RAND SL3 (31)    : {payload['rand_sl3_31_vectors_covered']} / {len(sl3_vecs)}",
            f"  - OC4/OC5 (7)      : {payload['oc4_oc5_7_vectors_covered']} / {len(oc5_vecs)}",
            f"  - Uncovered        : {uncovered or 'none'}",
            f"Active Mapping Edges : {payload['total_active_mapping_edges']} ({provenance_counts})",
            f"Controls by Stream   : {stream_counts}",
            f"Controls by Family   : {family_counts}",
            "-" * 76,
            f"Top-{args.top_k} Critical SL5 Controls (Leave-One-Out Ablation):",
        ]
        for rank, item in enumerate(criticality[: args.top_k], start=1):
            lead = "LONG-LEAD" if item["long_lead_time"] else "standard "
            lines.append(
                f"  {rank:2d}. {item['control_id']:10s} [{item['primary_stream']:12s} | {lead}] "
                f"score={item['criticality_score']:3d} | depth_loss={item['total_depth_loss']:2d} | {item['title']}"
            )
        lines.append("=" * 76)
        rendered = "\n".join(lines)

    _write_or_print(rendered, Path(args.out) if args.out else None)
    return EXIT_PASS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sl5-verify",
        description="SL5-Verify: Deterministic Z3/NetworkX Whole-Facility Threat-Model Verifier & SARIF 2.1.0 Exporter.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional override path to frozen SL5/RAND data directory (defaults to repo data/).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit subcommand
    p_audit = sub.add_parser(
        "audit",
        help="Verify a FacilityIR JSON against all 15 SL5 invariants (exit 0=PASS, 2=FAIL).",
    )
    p_audit.add_argument("facility", help="Path to FacilityIR JSON (or suite/reference JSON).")
    p_audit.add_argument(
        "--format",
        choices=("sarif", "json", "text"),
        default="text",
        help="Output format (default: text).",
    )
    p_audit.add_argument("--out", default=None, help="Optional output file path.")
    p_audit.add_argument(
        "--select",
        choices=("clean_reference_facility", "benchmark_facility"),
        default=None,
        help="When loading reference_facility_spec.json, select which facility to audit.",
    )
    p_audit.add_argument(
        "--case-id",
        default=None,
        help="When loading a SabotageTestCase list (e.g. slop_sabotage_suite.json), select case_id.",
    )
    p_audit.set_defaults(func=cmd_audit)

    # cutsets subcommand
    p_cut = sub.add_parser(
        "cutsets",
        help="Compute k in {0,1,2} adversary cutsets & leave-one-control-out criticality.",
    )
    p_cut.add_argument("facility", help="Path to FacilityIR JSON (or suite/reference JSON).")
    p_cut.add_argument(
        "--format",
        choices=("json", "text"),
        default="text",
        help="Output format (default: text).",
    )
    p_cut.add_argument("--top-k", type=int, default=15, help="Number of critical controls to show.")
    p_cut.add_argument("--out", default=None, help="Optional output file path.")
    p_cut.add_argument(
        "--select",
        choices=("clean_reference_facility", "benchmark_facility"),
        default=None,
        help="When loading reference_facility_spec.json, select which facility to analyze.",
    )
    p_cut.add_argument(
        "--case-id",
        default=None,
        help="When loading a SabotageTestCase list, select case_id.",
    )
    p_cut.set_defaults(func=cmd_cutsets)

    # coverage subcommand
    p_cov = sub.add_parser(
        "coverage",
        help="Report deterministic SL5 v0.1.4 (60 controls) x RAND 38-MWAV coverage.",
    )
    p_cov.add_argument(
        "--format",
        choices=("json", "text"),
        default="text",
        help="Output format (default: text).",
    )
    p_cov.add_argument("--top-k", type=int, default=15, help="Number of critical controls to show.")
    p_cov.add_argument("--out", default=None, help="Optional output file path.")
    p_cov.set_defaults(func=cmd_coverage)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
