"""Fetch and snapshot verified public SL5, NIST, and RAND data artifacts.

Strictly public HTTP endpoints only; no paywalls, logins, or WAF bypasses.
Records raw snapshots under data/raw/ and SHA-256 provenance in data/manifest.json.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

PUBLIC_SOURCES: list[dict[str, str]] = [
    {
        "id": "sl5_profile_oscal",
        "filename": "sl5-profile.json",
        "url": "https://standard.sl5.org/sl5-profile.json",
        "description": "SL5 Standard v0.1.4 official OSCAL 1.1.3 profile (60 controls, 26 parameter overrides, 43 supplemental guidance blocks)",
        "license_or_terms": "Public SL5 Standard (standard.sl5.org)",
    },
    {
        "id": "sl5_sr13_catalog",
        "filename": "NIST_SP-800-161r1-upd1_sr-13_catalog.json",
        "url": "https://standard.sl5.org/catalogs/NIST_SP-800-161r1-upd1_sr-13_catalog.json",
        "description": "SL5 companion NIST SP 800-161r1 SR-13 OSCAL catalog",
        "license_or_terms": "Public SL5 / NIST",
    },
    {
        "id": "sl5_standard_pdf",
        "filename": "SL5-Standard.pdf",
        "url": "https://standard.sl5.org/SL5-Standard.pdf",
        "description": "SL5 Standard v0.1.4 complete PDF (Threat Model, Security Architecture, ICD 705, 60 Controls)",
        "license_or_terms": "Public SL5 Standard",
    },
    {
        "id": "sl5_page_controls",
        "filename": "sl5_controls.html",
        "url": "https://standard.sl5.org/controls",
        "description": "SL5 Standard Controls web page (SSR HTML)",
        "license_or_terms": "Public SL5 Standard",
    },
    {
        "id": "sl5_page_security_architecture",
        "filename": "sl5_security_architecture.html",
        "url": "https://standard.sl5.org/security-architecture",
        "description": "SL5 Standard Security Architecture web page (SSR HTML)",
        "license_or_terms": "Public SL5 Standard",
    },
    {
        "id": "sl5_page_threat_model",
        "filename": "sl5_threat_model.html",
        "url": "https://standard.sl5.org/threat-model",
        "description": "SL5 Standard Threat Model web page (SSR HTML)",
        "license_or_terms": "Public SL5 Standard",
    },
    {
        "id": "sl5_page_icd705",
        "filename": "sl5_icd_705.html",
        "url": "https://standard.sl5.org/icd-705",
        "description": "SL5 Standard ICD 705 Physical Security Requirements web page (SSR HTML)",
        "license_or_terms": "Public SL5 Standard",
    },
    {
        "id": "sl5_page_open_questions",
        "filename": "sl5_open_questions.html",
        "url": "https://standard.sl5.org/open-questions",
        "description": "SL5 Standard Open Questions web page (SSR HTML)",
        "license_or_terms": "Public SL5 Standard",
    },
    {
        "id": "nist_800_53_rev5_il6_flattened",
        "filename": "nist_sp_800-53_control_catalog.json",
        "url": "https://raw.githubusercontent.com/securitylevel5/il6-control-catalog/main/nist_catalog/nist_sp_800-53_control_catalog.json",
        "description": "Pre-flattened NIST SP 800-53 Rev 5 control catalog from securitylevel5/il6-control-catalog (1,189 controls)",
        "license_or_terms": "Public / NIST / SL5 GitHub",
    },
    {
        "id": "rand_sl3_controls_data",
        "filename": "rand_sl3-controls-data.js",
        "url": "https://raw.githubusercontent.com/RANDCorporation/achieving-ai-model-weight-sl3/main/sl3-controls-data.js",
        "description": "RAND Corporation RR-A4704-1 SL3 dataset (31 MWAVs across 9 categories, 262 NIST controls, 3,361 control-to-threat mappings)",
        "license_or_terms": "MIT License (RANDCorporation/achieving-ai-model-weight-sl3)",
    },
    {
        "id": "rand_sl3_readme",
        "filename": "rand_sl3_README.md",
        "url": "https://raw.githubusercontent.com/RANDCorporation/achieving-ai-model-weight-sl3/main/README.md",
        "description": "RAND Corporation achieving-ai-model-weight-sl3 repository documentation",
        "license_or_terms": "MIT License",
    },
    {
        "id": "rand_sl3_appendix_a",
        "filename": "rand_sl3_appendix_a.xlsx",
        "url": "https://raw.githubusercontent.com/RANDCorporation/achieving-ai-model-weight-sl3/main/Appendix_A_MW-Standards-Threat-Model-20260616.xlsx",
        "description": "RAND RR-A4704-1 Appendix A spreadsheet (31 MWAVs with OC3 feasibility ratings and mitigating base control families)",
        "license_or_terms": "MIT License (RANDCorporation/achieving-ai-model-weight-sl3)",
    },
    {
        "id": "threagile_schema",
        "filename": "threagile_schema.json",
        "url": "https://raw.githubusercontent.com/Threagile/threagile/master/support/schema.json",
        "description": "Threagile Threat-Model-as-Code JSON Schema (software-only baseline reference)",
        "license_or_terms": "MIT License (Threagile/threagile)",
    },
    {
        "id": "threagile_technologies",
        "filename": "threagile_technologies.yaml",
        "url": "https://raw.githubusercontent.com/Threagile/threagile/master/pkg/types/technologies.yaml",
        "description": "Threagile canonical technology catalog including AI asset type (software-only baseline reference)",
        "license_or_terms": "MIT License (Threagile/threagile)",
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_all(force: bool = False) -> dict[str, Any]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "SL5-Verify-Research-Data-Fetcher/1.0 (Apart-SL5-Hackathon)"}
    raw_entries: list[dict[str, Any]] = []

    with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as client:
        for src in PUBLIC_SOURCES:
            dest = RAW_DIR / src["filename"]
            if dest.exists() and not force:
                content = dest.read_bytes()
                fetched_at = datetime.fromtimestamp(
                    dest.stat().st_mtime, tz=timezone.utc
                ).isoformat()
                status_code = 200
            else:
                resp = client.get(src["url"])
                resp.raise_for_status()
                content = resp.content
                dest.write_bytes(content)
                fetched_at = datetime.now(timezone.utc).isoformat()
                status_code = resp.status_code

            raw_entries.append(
                {
                    "id": src["id"],
                    "path": str(dest.relative_to(REPO_ROOT)),
                    "source_url": src["url"],
                    "http_status": status_code,
                    "fetched_at_utc": fetched_at,
                    "bytes": len(content),
                    "sha256": sha256_bytes(content),
                    "description": src["description"],
                    "license_or_terms": src["license_or_terms"],
                }
            )
            print(f"[OK] {src['id']}: {len(content):,} bytes -> {dest.name}")

    manifest_path = DATA_DIR / "manifest.json"
    manifest: dict[str, Any] = {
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
        "processed_artifacts": [],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    fetch_all(force=False)
