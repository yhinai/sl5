"""Fetch public external OOD baseline artifacts with SHA-256 manifest provenance.

Downloads:
1. Threagile (MIT License) schema, technologies catalog, and all 42 built-in risk
   rules from `https://github.com/Threagile/threagile` into `data/ood/threagile/`.
2. 2019 Trail of Bits / CNCF `Kubernetes Threat Model.pdf` (56 pp) from
   `kubernetes/sig-security` into `data/ood/k8s/`.
3. Writes `data/ood/manifest.json` containing URL, UTC fetch timestamp, byte size,
   and SHA-256 digest for every downloaded artifact.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
OOD_DATA_DIR = REPO_ROOT / "data" / "ood"
THREAGILE_DIR = OOD_DATA_DIR / "threagile"
THREAGILE_RULES_DIR = THREAGILE_DIR / "rules"
K8S_DIR = OOD_DATA_DIR / "k8s"
MANIFEST_PATH = OOD_DATA_DIR / "manifest.json"

THREAGILE_SCHEMA_URL = (
    "https://raw.githubusercontent.com/Threagile/threagile/master/support/schema.json"
)
THREAGILE_TECH_URL = (
    "https://raw.githubusercontent.com/Threagile/threagile/master/pkg/types/technologies.yaml"
)
THREAGILE_BUILTIN_API_URL = (
    "https://api.github.com/repos/Threagile/threagile/contents/pkg/risks/builtin"
)
K8S_THREAT_MODEL_PDF_URL = (
    "https://raw.githubusercontent.com/kubernetes/sig-security/main/"
    "sig-security-external-audit/security-audit-2019/findings/"
    "Kubernetes%20Threat%20Model.pdf"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(session: requests.Session, url: str, dest: Path) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    content = resp.content
    dest.write_bytes(content)
    return {
        "local_path": str(dest.relative_to(REPO_ROOT)),
        "url": url,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "size_bytes": len(content),
        "sha256": sha256_bytes(content),
    }


def fetch_all_ood_sources(force: bool = False) -> dict[str, Any]:
    """Fetch all Threagile and Kubernetes OOD artifacts and write data/ood/manifest.json."""
    OOD_DATA_DIR.mkdir(parents=True, exist_ok=True)
    THREAGILE_RULES_DIR.mkdir(parents=True, exist_ok=True)
    K8S_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "SL5-Verify-Research-Artifact-Fetcher/1.0"})

    entries: list[dict[str, Any]] = []

    # 1. Threagile schema & technologies catalog
    for url, dest in [
        (THREAGILE_SCHEMA_URL, THREAGILE_DIR / "schema.json"),
        (THREAGILE_TECH_URL, THREAGILE_DIR / "technologies.yaml"),
    ]:
        entries.append(_download_file(session, url, dest))

    # 2. Discover & fetch all 42 built-in Threagile risk rules (plus helpers.go if present)
    listing_resp = session.get(THREAGILE_BUILTIN_API_URL, timeout=60)
    listing_resp.raise_for_status()
    items = listing_resp.json()

    rule_files = sorted(
        [
            it
            for it in items
            if it.get("type") == "file"
            and (
                it["name"].endswith("_rule.go")
                or it["name"] in {"helpers.go", "all.go", "register.go"}
            )
        ],
        key=lambda x: x["name"],
    )

    for it in rule_files:
        dl_url = it["download_url"]
        dest = THREAGILE_RULES_DIR / it["name"]
        entries.append(_download_file(session, dl_url, dest))

    # 3. 2019 Trail of Bits / CNCF Kubernetes Threat Model PDF
    k8s_pdf_path = K8S_DIR / "Kubernetes_Threat_Model.pdf"
    entries.append(_download_file(session, K8S_THREAT_MODEL_PDF_URL, k8s_pdf_path))

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "threagile": {
                "repo": "https://github.com/Threagile/threagile",
                "license": "MIT",
                "rule_file_count": sum(
                    1 for e in entries if e["local_path"].endswith("_rule.go")
                ),
            },
            "kubernetes_2019_audit": {
                "repo": "https://github.com/kubernetes/sig-security",
                "document": "Trail of Bits / CNCF Kubernetes Threat Model (June 28, 2019)",
                "license": "Apache-2.0 / CNCF Public Audit Artifact",
            },
        },
        "files": entries,
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_ood_manifest(manifest_path: Path = MANIFEST_PATH) -> tuple[bool, list[str]]:
    """Verify every file listed in data/ood/manifest.json exists and matches its SHA-256."""
    errors: list[str] = []
    if not manifest_path.exists():
        return False, [f"Manifest not found: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest.get("files", []):
        rel = entry["local_path"]
        p = REPO_ROOT / rel
        if not p.exists():
            errors.append(f"Missing file: {rel}")
            continue
        actual_size = p.stat().st_size
        if actual_size != entry["size_bytes"]:
            errors.append(f"Size mismatch for {rel}: {actual_size} != {entry['size_bytes']}")
        actual_sha = sha256_file(p)
        if actual_sha != entry["sha256"]:
            errors.append(f"SHA-256 mismatch for {rel}: {actual_sha} != {entry['sha256']}")
    return len(errors) == 0, errors


if __name__ == "__main__":
    m = fetch_all_ood_sources()
    ok, errs = verify_ood_manifest()
    print(
        f"Fetched {len(m['files'])} files "
        f"(Threagile rules: {m['sources']['threagile']['rule_file_count']}). "
        f"Manifest verified: {ok}"
    )
    if errs:
        for err in errs:
            print("ERROR:", err)
        raise SystemExit(1)
