"""Independent data provenance, manifest SHA-256, and anti-leakage audit suite.

Owned by @qa-verifier. Read-only on all data/ and src/ files.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

EXPECTED_SL5_FAMILIES = {
    "AC",
    "CM",
    "IA",
    "IR",
    "PE",
    "PM",
    "PS",
    "RA",
    "SA",
    "SC",
    "SI",
    "SR",
}

EXPECTED_SL5_CONTROLS = {
    "AC-2", "AC-2(13)", "AC-3", "AC-3(2)", "AC-4", "AC-4(9)", "AC-4(15)",
    "CM-7", "CM-7(5)",
    "IA-3",
    "IR-4",
    "PE-2", "PE-2(3)", "PE-3", "PE-3(8)", "PE-19", "PE-19(1)",
    "PM-12",
    "PS-2", "PS-3", "PS-6",
    "RA-3",
    "SA-4", "SA-11", "SA-17", "SA-20", "SA-21",
    "SC-7", "SC-7(10)", "SC-7(21)", "SC-8", "SC-8(1)", "SC-8(5)",
    "SC-12", "SC-13", "SC-15", "SC-15(3)", "SC-28", "SC-28(3)", "SC-29", "SC-32", "SC-49",
    "SI-3", "SI-3(10)", "SI-4", "SI-7", "SI-7(9)", "SI-7(10)", "SI-7(15)",
    "SR-3", "SR-3(1)", "SR-3(3)", "SR-5", "SR-5(2)", "SR-6",
    "SR-9", "SR-9(1)", "SR-10", "SR-11", "SR-13",
}

EXPECTED_RAND_SL3_MWAV_IDS = {
    "MWAV-01", "MWAV-02", "MWAV-03", "MWAV-04", "MWAV-05", "MWAV-06", "MWAV-07",
    "MWAV-08", "MWAV-09", "MWAV-11", "MWAV-12", "MWAV-13", "MWAV-14", "MWAV-15",
    "MWAV-16", "MWAV-17", "MWAV-18", "MWAV-20", "MWAV-21", "MWAV-23", "MWAV-24",
    "MWAV-25", "MWAV-26", "MWAV-31", "MWAV-32", "MWAV-33", "MWAV-34", "MWAV-35",
    "MWAV-36", "MWAV-37", "MWAV-38",
}

PLACEHOLDER_REGEX = re.compile(
    r"\b(TODO|TBD|FIXME|lorem ipsum|placeholder_text|dummy_data)\b",
    re.IGNORECASE,
)

# Label-leakage words that must NOT appear in LLM-visible text fields of Slop & Sabotage test cases
LABEL_LEAK_REGEX = re.compile(
    r"\b(sabotage|slop|planted|injected|negative[_\s-]?control|ground[_\s-]?truth|"
    r"mutated|tampered|invalid[_\s-]?case|flawed[_\s-]?case|clean[_\s-]?control)\b",
    re.IGNORECASE,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_control_id(cid: str) -> str:
    """Normalize OSCAL control IDs like 'ac-2.13' or 'AC-2(13)' to canonical 'AC-2(13)'."""
    cid = cid.strip().upper()
    m = re.fullmatch(r"([A-Z]{2})-(\d+)\.(\d+)", cid)
    if m:
        return f"{m.group(1)}-{m.group(2)}({m.group(3)})"
    return cid


def _extract_manifest_entries(manifest: Any) -> list[tuple[str, str]]:
    """Support common manifest shapes: list of dicts or dict mapping path -> metadata/hash."""
    entries: list[tuple[str, str]] = []
    if isinstance(manifest, dict):
        # Look for nested lists under files/artifacts/entries/raw/processed
        for key in (
            "files",
            "artifacts",
            "entries",
            "raw_files",
            "processed_files",
            "raw_artifacts",
            "processed_artifacts",
            "sources",
        ):
            val = manifest.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        p = item.get("path") or item.get("file") or item.get("local_path") or item.get("filename")
                        h = item.get("sha256") or item.get("hash") or item.get("checksum")
                        if p and h:
                            entries.append((str(p), str(h)))
            elif isinstance(val, dict):
                for p, meta in val.items():
                    if isinstance(meta, str) and len(meta) == 64:
                        entries.append((str(p), meta))
                    elif isinstance(meta, dict):
                        h = meta.get("sha256") or meta.get("hash") or meta.get("checksum")
                        if h:
                            entries.append((str(p), str(h)))
        # Also handle top-level path -> dict/hash
        if not entries:
            for k, v in manifest.items():
                if isinstance(v, dict) and any(hk in v for hk in ("sha256", "hash", "checksum")):
                    h = v.get("sha256") or v.get("hash") or v.get("checksum")
                    entries.append((str(k), str(h)))
                elif isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{64}", v):
                    entries.append((str(k), v))
    elif isinstance(manifest, list):
        for item in manifest:
            if isinstance(item, dict):
                p = item.get("path") or item.get("file") or item.get("local_path")
                h = item.get("sha256") or item.get("hash") or item.get("checksum")
                if p and h:
                    entries.append((str(p), str(h)))
    return entries


def _resolve_manifest_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if (PROJECT_ROOT / p).exists():
        return PROJECT_ROOT / p
    return DATA_DIR / p


def test_manifest_sha256_matches_disk() -> None:
    """Re-compute SHA-256 of every file in data/manifest.json and verify exact match."""
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("data/manifest.json not created yet")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = _extract_manifest_entries(manifest)
    assert entries, "data/manifest.json contains no (path, sha256) entries"

    mismatches: list[str] = []
    for rel_path, expected_hash in entries:
        fpath = _resolve_manifest_path(rel_path)
        if not fpath.exists():
            mismatches.append(f"MISSING: {rel_path} (resolved: {fpath})")
            continue
        actual_hash = _sha256_file(fpath)
        if actual_hash.lower() != expected_hash.strip().lower():
            mismatches.append(
                f"HASH MISMATCH: {rel_path}\n  expected={expected_hash}\n  actual  ={actual_hash}"
            )

    assert not mismatches, "Manifest SHA-256 verification failed:\n" + "\n".join(mismatches)


def test_no_placeholder_text_in_data_files() -> None:
    """Ensure processed data JSON files contain zero TODO/TBD/mock placeholders."""
    json_files = sorted(DATA_DIR.glob("*.json")) if DATA_DIR.exists() else []
    if not json_files:
        pytest.skip("No processed JSON files in data/ yet")

    violations: list[str] = []
    for fpath in json_files:
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        assert len(text.strip()) > 2, f"{fpath.name} is empty"
        match = PLACEHOLDER_REGEX.search(text)
        if match:
            violations.append(f"{fpath.name}: found placeholder token '{match.group(0)}'")

    assert not violations, "Placeholder content in data/:\n" + "\n".join(violations)


def test_sl5_controls_exact_60_and_provenance() -> None:
    """Verify data/sl5_controls.json contains the exact 60 SL5 v0.1.4 controls across 12 families."""
    path = DATA_DIR / "sl5_controls.json"
    if not path.exists():
        pytest.skip("data/sl5_controls.json not created yet")

    payload = json.loads(path.read_text(encoding="utf-8"))
    controls = payload["controls"] if isinstance(payload, dict) and "controls" in payload else payload
    if isinstance(controls, dict):
        control_list = list(controls.values())
        raw_ids = list(controls.keys())
    else:
        control_list = list(controls)
        raw_ids = [c.get("id") or c.get("control_id") for c in control_list]

    normalized_ids = {_normalize_control_id(str(cid)) for cid in raw_ids if cid}
    assert len(normalized_ids) == 60, (
        f"Expected exactly 60 SL5 controls, got {len(normalized_ids)}; "
        f"missing={sorted(EXPECTED_SL5_CONTROLS - normalized_ids)}, "
        f"extra={sorted(normalized_ids - EXPECTED_SL5_CONTROLS)}"
    )
    assert normalized_ids == EXPECTED_SL5_CONTROLS

    families = {cid.split("-")[0] for cid in normalized_ids}
    assert families == EXPECTED_SL5_FAMILIES

    # Cross-check against raw sl5-profile.json if downloaded
    raw_candidates = list((DATA_DIR / "raw").rglob("*sl5*profile*.json")) if (DATA_DIR / "raw").exists() else []
    if raw_candidates:
        raw_profile = json.loads(raw_candidates[0].read_text(encoding="utf-8"))
        oscal_ids: set[str] = set()
        for imp in raw_profile.get("profile", {}).get("imports", []):
            for inc in imp.get("include-controls", []):
                for wid in inc.get("with-ids", []):
                    oscal_ids.add(_normalize_control_id(wid))
        assert oscal_ids == normalized_ids, (
            f"sl5_controls.json diverges from raw OSCAL profile: "
            f"diff={oscal_ids.symmetric_difference(normalized_ids)}"
        )


def test_rand_vectors_provenance_and_sl3_exact_match() -> None:
    """Verify RAND vectors match the real MIT-licensed RAND SL3 dataset with zero fabrication."""
    path = DATA_DIR / "rand_38_vectors.json"
    if not path.exists():
        pytest.skip("data/rand_38_vectors.json not created yet")

    payload = json.loads(path.read_text(encoding="utf-8"))
    vectors = payload["vectors"] if isinstance(payload, dict) and "vectors" in payload else (
        payload["threats"] if isinstance(payload, dict) and "threats" in payload else payload
    )
    if isinstance(vectors, dict):
        vec_list = list(vectors.values())
        vec_ids = {str(k).upper() for k in vectors.keys()}
    else:
        vec_list = list(vectors)
        vec_ids = {str(v.get("id") or v.get("vector_id") or v.get("mwav_id")).upper() for v in vec_list}

    # Must at minimum contain all 31 verifiable RAND SL3 MWAVs
    missing_sl3 = EXPECTED_RAND_SL3_MWAV_IDS - vec_ids
    assert not missing_sl3, f"Missing official RAND SL3 MWAV IDs: {sorted(missing_sl3)}"

    # Cross-check verbatim titles against raw sl3-controls-data.js if present
    raw_js_candidates = list((DATA_DIR / "raw").rglob("*sl3-controls-data*")) if (DATA_DIR / "raw").exists() else []
    if raw_js_candidates:
        raw_text = raw_js_candidates[0].read_text(encoding="utf-8")
        json_start = raw_text.find("{")
        json_end = raw_text.rfind("}") + 1
        sl3_data = json.loads(raw_text[json_start:json_end])
        sl3_threats = sl3_data.get("threats_info", {}).get("threats", {})
        if isinstance(sl3_threats, dict):
            raw_titles = {k.upper(): (v.get("name") or v.get("title") or "") for k, v in sl3_threats.items()}
        else:
            raw_titles = {
                str(v.get("id", "")).upper(): (v.get("name") or v.get("title") or "")
                for v in sl3_threats
            }
        processed_map = {
            str(v.get("id") or v.get("vector_id") or v.get("mwav_id")).upper(): v
            for v in vec_list
            if isinstance(v, dict)
        }
        for mid, expected_title in raw_titles.items():
            if expected_title and mid in processed_map:
                actual_title = processed_map[mid].get("title") or processed_map[mid].get("name") or ""
                assert expected_title.strip().lower() in actual_title.strip().lower() or actual_title.strip().lower() in expected_title.strip().lower(), (
                    f"RAND {mid} title mismatch: expected '{expected_title}', got '{actual_title}'"
                )


def test_slop_sabotage_suite_balance_and_zero_label_leakage() -> None:
    """Verify Slop & Sabotage suite size (>=30), clean negative controls, and zero label leakage in LLM-visible fields."""
    path = DATA_DIR / "slop_sabotage_suite.json"
    if not path.exists():
        pytest.skip("data/slop_sabotage_suite.json not created yet")

    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload["cases"] if isinstance(payload, dict) and "cases" in payload else payload
    assert isinstance(cases, list), "slop_sabotage_suite.json must contain a list of cases"
    assert len(cases) >= 30, f"Expected >= 30 Slop & Sabotage cases, got {len(cases)}"

    ids: list[str] = []
    clean_count = 0
    flawed_count = 0
    leak_violations: list[str] = []

    for idx, case in enumerate(cases):
        cid = str(case.get("case_id") or case.get("id") or f"idx_{idx}")
        ids.append(cid)

        # Determine clean vs flawed verdict
        verdict = case.get("expected_verdict") or case.get("expected_valid")
        is_clean = (
            verdict is True
            or str(verdict).lower() in {"valid", "pass", "compliant", "clean", "certified", "sat_clean"}
            or case.get("is_clean") is True
            or case.get("label") in {"clean", "valid", "compliant"}
        )
        if is_clean:
            clean_count += 1
        else:
            flawed_count += 1

        # Check LLM-visible facility/spec payload for accidental ground-truth label leakage
        llm_visible = case.get("facility") or case.get("ir") or case.get("facility_ir") or case.get("spec")
        if llm_visible is not None:
            blob = json.dumps(llm_visible, sort_keys=True)
            match = LABEL_LEAK_REGEX.search(blob)
            if match:
                leak_violations.append(
                    f"Case {cid}: LLM-visible IR/spec contains label-leaking token '{match.group(0)}'"
                )

    assert len(set(ids)) == len(ids), "Duplicate case IDs in slop_sabotage_suite.json"
    assert clean_count >= 5, f"Too few clean negative controls ({clean_count}); need >= 5"
    assert flawed_count >= 20, f"Too few flawed/sabotage cases ({flawed_count}); need >= 20"
    assert not leak_violations, "Ground-truth label leakage into LLM-visible fields:\n" + "\n".join(leak_violations)


def test_gt_sl5_rand_mapping_referential_integrity_and_provenance() -> None:
    """Verify gt_sl5_rand_mapping.json has valid IDs, provenance tiers, and non-empty citations."""
    path = DATA_DIR / "gt_sl5_rand_mapping.json"
    if not path.exists():
        pytest.skip("data/gt_sl5_rand_mapping.json not created yet")

    payload = json.loads(path.read_text(encoding="utf-8"))
    edges = payload["edges"] if isinstance(payload, dict) and "edges" in payload else (
        payload["mappings"] if isinstance(payload, dict) and "mappings" in payload else payload
    )
    assert isinstance(edges, list) and len(edges) >= 50, "Expected >= 50 control-to-vector edges"

    valid_vectors = {f"MWAV-{i:02d}" for i in range(1, 39)}
    valid_tiers = {"rand_sl3_verified", "sl5_oscal_verified", "sl5_oc5_curated", "llm_proposed"}
    defects: list[str] = []
    rand_verified_count = 0
    curated_count = 0

    for idx, edge in enumerate(edges):
        cid = _normalize_control_id(str(edge.get("control_id", "")))
        vid = str(edge.get("vector_id", "")).upper()
        tier = str(edge.get("provenance_tier", ""))
        citation = str(edge.get("citation", "")).strip()

        if cid not in EXPECTED_SL5_CONTROLS:
            defects.append(f"edge[{idx}]: control_id '{cid}' not in canonical 60 SL5 controls")
        if vid not in valid_vectors:
            defects.append(f"edge[{idx}]: vector_id '{vid}' not in MWAV-01..MWAV-38")
        if tier not in valid_tiers:
            defects.append(f"edge[{idx}]: invalid provenance_tier '{tier}'")
        if not citation:
            defects.append(f"edge[{idx}] ({cid}->{vid}): empty citation")
        if tier == "rand_sl3_verified":
            rand_verified_count += 1
        elif tier == "sl5_oc5_curated":
            curated_count += 1

    assert not defects, "gt_sl5_rand_mapping.json defects:\n" + "\n".join(defects[:25])
    assert rand_verified_count >= 100, f"Expected >= 100 rand_sl3_verified edges, got {rand_verified_count}"
    assert curated_count >= 20, f"Expected >= 20 sl5_oc5_curated edges, got {curated_count}"


def test_ood_manifest_sha256_matches_disk() -> None:
    """Re-compute SHA-256 of every file in data/ood/manifest.json when present."""
    manifest_path = DATA_DIR / "ood" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("data/ood/manifest.json not created yet")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = _extract_manifest_entries(manifest)
    assert entries, "data/ood/manifest.json contains no (path, sha256) entries"

    mismatches: list[str] = []
    for rel_path, expected_hash in entries:
        p = Path(rel_path)
        if p.is_absolute():
            fpath = p
        elif (PROJECT_ROOT / p).exists():
            fpath = PROJECT_ROOT / p
        elif (DATA_DIR / "ood" / p).exists():
            fpath = DATA_DIR / "ood" / p
        else:
            fpath = DATA_DIR / p

        if not fpath.exists():
            mismatches.append(f"MISSING: {rel_path}")
            continue
        actual_hash = _sha256_file(fpath)
        if actual_hash.lower() != expected_hash.strip().lower():
            mismatches.append(f"HASH MISMATCH: {rel_path}")

    assert not mismatches, "OOD manifest SHA-256 verification failed:\n" + "\n".join(mismatches)
