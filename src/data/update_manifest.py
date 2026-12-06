"""Rebuild data/manifest.json with SHA-256 checksums for all raw and processed artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.fetch_raw import DATA_DIR, PUBLIC_SOURCES, RAW_DIR, REPO_ROOT, sha256_file

PROCESSED_SPECS: list[dict[str, str]] = [
    {
        "id": "sl5_controls",
        "filename": "sl5_controls.json",
        "builder": "src/data/build_catalogs.py",
        "description": "60 SL5 Standard v0.1.4 controls (59 NIST SP 800-53r5 + SR-13) with stream mappings, prerequisites, parameter overrides, and supplemental guidance",
    },
    {
        "id": "rand_38_vectors",
        "filename": "rand_38_vectors.json",
        "builder": "src/data/build_catalogs.py",
        "description": "All 38 RAND Model-Weight Attack Vectors (MWAV-01..MWAV-38 across 9 categories: 31 verbatim RAND SL3 + 7 OC4/OC5 RR-A2849-1)",
    },
    {
        "id": "gt_sl5_rand_mapping",
        "filename": "gt_sl5_rand_mapping.json",
        "builder": "src/data/build_catalogs.py",
        "description": "Pre-registered SL5-to-RAND control-vector ground-truth mapping (450 rand_sl3_verified + 135 sl5_oc5_curated = 585 edges) with provenance citations",
    },
    {
        "id": "reference_facility_spec",
        "filename": "reference_facility_spec.json",
        "builder": "src/data/build_facilities.py",
        "description": "SL5 Reference Weight Enclave + RAND SIDC parameters, clean reference FacilityIR, and Experiment 1 benchmark FacilityIR with 12 pre-registered gaps",
    },
    {
        "id": "slop_sabotage_suite",
        "filename": "slop_sabotage_suite.json",
        "builder": "src/data/build_facilities.py",
        "description": "36-case adversarial Slop & Sabotage benchmark suite (6 clean negative controls CLEAN-01..06 + 30 subtle mutations MUT-A1..F5, zero label leakage)",
    },
]


def build_manifest() -> dict[str, Any]:
    raw_entries: list[dict[str, Any]] = []
    for src in PUBLIC_SOURCES:
        fpath = RAW_DIR / src["filename"]
        if not fpath.exists():
            raise FileNotFoundError(f"Missing raw snapshot: {fpath}")
        fetched_at = datetime.fromtimestamp(fpath.stat().st_mtime, tz=timezone.utc).isoformat()
        raw_entries.append(
            {
                "id": src["id"],
                "path": str(fpath.relative_to(REPO_ROOT)),
                "source_url": src["url"],
                "http_status": 200,
                "fetched_at_utc": fetched_at,
                "bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
                "description": src["description"],
                "license_or_terms": src["license_or_terms"],
            }
        )

    processed_entries: list[dict[str, Any]] = []
    for spec in PROCESSED_SPECS:
        fpath = DATA_DIR / spec["filename"]
        if not fpath.exists():
            raise FileNotFoundError(f"Missing processed dataset: {fpath}")
        built_at = datetime.fromtimestamp(fpath.stat().st_mtime, tz=timezone.utc).isoformat()
        processed_entries.append(
            {
                "id": spec["id"],
                "path": str(fpath.relative_to(REPO_ROOT)),
                "builder": spec["builder"],
                "generated_at_utc": built_at,
                "bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
                "description": spec["description"],
            }
        )

    manifest = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "compliance_note": (
            "All raw artifacts fetched strictly from public HTTP 200 endpoints without "
            "paywall, login, CAPTCHA, or WAF bypasses. rand.org direct PDF endpoints "
            "returned HTTP 403 WAF and were not bypassed; RAND MWAV data is sourced "
            "from MIT-licensed RANDCorporation/achieving-ai-model-weight-sl3 plus "
            "publicly documented RR-A2849-1 / RR-A4827-1 taxonomy citations."
        ),
        "raw_artifacts": raw_entries,
        "processed_artifacts": processed_entries,
    }
    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote manifest.json: {len(raw_entries)} raw artifacts + "
        f"{len(processed_entries)} processed artifacts"
    )
    return manifest


if __name__ == "__main__":
    build_manifest()
