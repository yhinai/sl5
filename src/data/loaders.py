"""Deterministic loaders and integrity verifiers for frozen SL5-Verify datasets."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.data.ir_schema import (
    ControlVectorMappingEdge,
    FacilityIR,
    IdentifiedGap,
    RANDVector,
    SL5Control,
    SabotageTestCase,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=4)
def load_sl5_controls(data_dir: Path = DATA_DIR) -> tuple[SL5Control, ...]:
    raw = json.loads((data_dir / "sl5_controls.json").read_text(encoding="utf-8"))
    return tuple(SL5Control.model_validate(item) for item in raw)


@lru_cache(maxsize=4)
def load_rand_38_vectors(data_dir: Path = DATA_DIR) -> tuple[RANDVector, ...]:
    raw = json.loads((data_dir / "rand_38_vectors.json").read_text(encoding="utf-8"))
    return tuple(RANDVector.model_validate(item) for item in raw)


@lru_cache(maxsize=4)
def load_gt_mapping(data_dir: Path = DATA_DIR) -> tuple[ControlVectorMappingEdge, ...]:
    raw = json.loads((data_dir / "gt_sl5_rand_mapping.json").read_text(encoding="utf-8"))
    edges = raw["edges"] if isinstance(raw, dict) else raw
    return tuple(ControlVectorMappingEdge.model_validate(item) for item in edges)


def load_gt_mapping_summary(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    raw = json.loads((data_dir / "gt_sl5_rand_mapping.json").read_text(encoding="utf-8"))
    return dict(raw.get("summary", {}))


def load_reference_facility_spec(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    raw = json.loads((data_dir / "reference_facility_spec.json").read_text(encoding="utf-8"))
    return {
        "schema_version": raw["schema_version"],
        "architecture_parameters": raw["architecture_parameters"],
        "clean_reference_facility": FacilityIR.model_validate(raw["clean_reference_facility"]),
        "benchmark_facility": FacilityIR.model_validate(raw["benchmark_facility"]),
        "pre_registered_gaps": [
            IdentifiedGap.model_validate(g) for g in raw["pre_registered_gaps"]
        ],
    }


def load_clean_reference_facility(data_dir: Path = DATA_DIR) -> FacilityIR:
    return load_reference_facility_spec(data_dir)["clean_reference_facility"]


def load_benchmark_facility(data_dir: Path = DATA_DIR) -> FacilityIR:
    return load_reference_facility_spec(data_dir)["benchmark_facility"]


def load_pre_registered_gaps(data_dir: Path = DATA_DIR) -> list[IdentifiedGap]:
    return load_reference_facility_spec(data_dir)["pre_registered_gaps"]


@lru_cache(maxsize=4)
def load_slop_sabotage_suite(data_dir: Path = DATA_DIR) -> tuple[SabotageTestCase, ...]:
    raw = json.loads((data_dir / "slop_sabotage_suite.json").read_text(encoding="utf-8"))
    return tuple(SabotageTestCase.model_validate(item) for item in raw)


def get_sl5_control_map(data_dir: Path = DATA_DIR) -> dict[str, SL5Control]:
    return {c.control_id: c for c in load_sl5_controls(data_dir)}


def get_rand_vector_map(data_dir: Path = DATA_DIR) -> dict[str, RANDVector]:
    return {v.vector_id: v for v in load_rand_38_vectors(data_dir)}


def get_valid_control_vector_pairs(data_dir: Path = DATA_DIR) -> set[tuple[str, str]]:
    return {
        (e.control_id, e.vector_id)
        for e in load_gt_mapping(data_dir)
        if e.effectiveness != "none"
    }


def load_manifest(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    return json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))


def verify_manifest_checksums(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Recompute SHA-256 for every artifact listed in manifest.json and check exact match."""
    manifest = load_manifest(data_dir)
    repo_root = data_dir.parent
    checked = 0
    mismatches: list[str] = []
    for section in ("raw_artifacts", "processed_artifacts"):
        for entry in manifest.get(section, []):
            rel = entry["path"]
            fpath = repo_root / rel
            if not fpath.exists():
                mismatches.append(f"MISSING: {rel}")
                continue
            actual = sha256_file(fpath)
            expected = entry["sha256"]
            if actual != expected:
                mismatches.append(f"HASH_MISMATCH: {rel} (expected {expected}, got {actual})")
            if fpath.stat().st_size != entry["bytes"]:
                mismatches.append(
                    f"SIZE_MISMATCH: {rel} (expected {entry['bytes']}, got {fpath.stat().st_size})"
                )
            checked += 1
    return {
        "ok": len(mismatches) == 0,
        "checked_count": checked,
        "mismatches": mismatches,
    }


__all__ = [
    "DATA_DIR",
    "sha256_file",
    "load_sl5_controls",
    "load_rand_38_vectors",
    "load_gt_mapping",
    "load_gt_mapping_summary",
    "load_reference_facility_spec",
    "load_clean_reference_facility",
    "load_benchmark_facility",
    "load_pre_registered_gaps",
    "load_slop_sabotage_suite",
    "get_sl5_control_map",
    "get_rand_vector_map",
    "get_valid_control_vector_pairs",
    "load_manifest",
    "verify_manifest_checksums",
]
