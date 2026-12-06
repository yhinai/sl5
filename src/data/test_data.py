"""Unit and data-integrity tests for SL5-Verify schemas, frozen catalogs, and benchmarks."""

from __future__ import annotations

import json
import re
from collections import Counter

import networkx as nx
import pytest

from src.data.ir_schema import (
    CANONICAL_PRIVILEGES,
    INVARIANT_REGISTRY,
    FacilityIR,
    ProvenanceTier,
    SENL_ORDER,
    SenLTier,
    senl_rank,
)
from src.data.loaders import (
    DATA_DIR,
    get_rand_vector_map,
    get_sl5_control_map,
    get_valid_control_vector_pairs,
    load_benchmark_facility,
    load_clean_reference_facility,
    load_gt_mapping,
    load_gt_mapping_summary,
    load_manifest,
    load_pre_registered_gaps,
    load_rand_38_vectors,
    load_reference_facility_spec,
    load_sl5_controls,
    load_slop_sabotage_suite,
    verify_manifest_checksums,
)


def _assert_facility_referential_integrity(fac: FacilityIR) -> None:
    zone_ids = {z.zone_id for z in fac.zones}
    asset_ids = {a.asset_id for a in fac.assets}
    actor_ids = {u.actor_id for u in fac.actors}
    assert len(zone_ids) == len(fac.zones), f"Duplicate zone_id in {fac.facility_id}"
    assert len(asset_ids) == len(fac.assets), f"Duplicate asset_id in {fac.facility_id}"
    assert len(actor_ids) == len(fac.actors), f"Duplicate actor_id in {fac.facility_id}"
    for z in fac.zones:
        if z.parent_zone_id is not None:
            assert z.parent_zone_id in zone_ids, f"Missing parent zone {z.parent_zone_id}"
    for a in fac.assets:
        assert a.zone_id in zone_ids, f"Asset {a.asset_id} references unknown zone {a.zone_id}"
    for fl in fac.dataflows:
        assert fl.source_asset_id in asset_ids, f"Flow {fl.flow_id} unknown source"
        assert fl.dest_asset_id in asset_ids, f"Flow {fl.flow_id} unknown dest"
    for u in fac.actors:
        for zid in u.accessible_zones:
            assert zid in zone_ids, f"Actor {u.actor_id} unknown zone {zid}"
        for aid in u.accessible_assets:
            assert aid in asset_ids, f"Actor {u.actor_id} unknown asset {aid}"
        if u.escorted_by_actor_id is not None:
            assert u.escorted_by_actor_id in actor_ids, f"Unknown escort {u.escorted_by_actor_id}"
        for p in u.privileges:
            assert p in CANONICAL_PRIVILEGES, f"Non-canonical privilege {p!r} on {u.actor_id}"


def test_senl_ordering_helper() -> None:
    assert len(SENL_ORDER) == 6
    assert senl_rank(SenLTier.SENL_0) == 0
    assert senl_rank(SenLTier.SENL_5) == 5
    assert senl_rank("SenL-4") == 4
    with pytest.raises(ValueError):
        senl_rank("SenL-9")


def test_manifest_checksums_all_match() -> None:
    res = verify_manifest_checksums(DATA_DIR)
    assert res["ok"], f"Manifest checksum failures: {res['mismatches']}"
    manifest = load_manifest(DATA_DIR)
    assert len(manifest["raw_artifacts"]) == 14
    assert len(manifest["processed_artifacts"]) == 5
    # Verify every file in data/raw/ is tracked in manifest.json
    tracked_raw = {entry["path"] for entry in manifest["raw_artifacts"]}
    actual_raw = {
        f"data/raw/{p.name}" for p in (DATA_DIR / "raw").iterdir() if p.is_file()
    }
    assert tracked_raw == actual_raw


def test_sl5_controls_catalog_exact_60_and_acyclic_dag() -> None:
    controls = load_sl5_controls(DATA_DIR)
    assert len(controls) == 60
    ids = {c.control_id for c in controls}
    assert len(ids) == 60
    assert "SR-13" in ids
    assert sum(1 for c in controls if c.in_rand_sl3) == 32
    assert sum(1 for c in controls if not c.in_rand_sl3) == 28
    assert len({c.family for c in controls}) == 12
    assert len({c.primary_stream for c in controls}) == 5

    # Check prerequisite DAG acyclicity and DESIGN.md INV-13 mandatory dependencies
    ctrl_map = get_sl5_control_map(DATA_DIR)
    assert set(["SC-12", "SC-13"]).issubset(set(ctrl_map["SC-28(3)"].prerequisite_controls))
    assert set(["AC-4", "PS-6"]).issubset(set(ctrl_map["AC-4(9)"].prerequisite_controls))
    assert "SI-7(15)" in ctrl_map["CM-7(5)"].prerequisite_controls
    assert "PE-19" in ctrl_map["PE-19(1)"].prerequisite_controls
    assert "SR-9" in ctrl_map["SR-9(1)"].prerequisite_controls

    g = nx.DiGraph()
    for c in controls:
        g.add_node(c.control_id)
        for prereq in c.prerequisite_controls:
            assert prereq in ids
            g.add_edge(c.control_id, prereq)
    assert nx.is_directed_acyclic_graph(g)


def test_rand_38_vectors_exact_9_categories() -> None:
    vectors = load_rand_38_vectors(DATA_DIR)
    assert len(vectors) == 38
    assert [v.vector_id for v in vectors] == [f"MWAV-{i:02d}" for i in range(1, 39)]
    assert len({v.category_id for v in vectors}) == 9
    assert sum(1 for v in vectors if v.in_rand_sl3_dataset) == 31
    assert sum(1 for v in vectors if not v.in_rand_sl3_dataset) == 7
    oc45 = {v.vector_id for v in vectors if not v.in_rand_sl3_dataset}
    assert oc45 == {
        "MWAV-10",
        "MWAV-19",
        "MWAV-22",
        "MWAV-27",
        "MWAV-28",
        "MWAV-29",
        "MWAV-30",
    }


def test_gt_mapping_provenance_and_anti_slop_separation() -> None:
    edges = load_gt_mapping(DATA_DIR)
    summary = load_gt_mapping_summary(DATA_DIR)
    ctrl_ids = set(get_sl5_control_map(DATA_DIR).keys())
    vec_ids = set(get_rand_vector_map(DATA_DIR).keys())

    assert len(edges) == summary["total_edges"]
    assert sum(1 for e in edges if e.provenance_tier == ProvenanceTier.RAND_SL3_VERIFIED) == 450
    assert sum(1 for e in edges if e.provenance_tier == ProvenanceTier.SL5_OC5_CURATED) >= 100

    pairs = get_valid_control_vector_pairs(DATA_DIR)
    assert len(pairs) == len(edges)  # No duplicate edges
    for e in edges:
        assert e.control_id in ctrl_ids
        assert e.vector_id in vec_ids
        assert e.citation.strip()

    # Anti-slop checks for MUT-E2 and MUT-E3
    assert ("PE-3", "MWAV-16") not in pairs
    assert ("CM-7(5)", "MWAV-28") not in pairs


def test_reference_facility_spec_integrity() -> None:
    spec = load_reference_facility_spec(DATA_DIR)
    clean = load_clean_reference_facility(DATA_DIR)
    bench = load_benchmark_facility(DATA_DIR)
    gaps = load_pre_registered_gaps(DATA_DIR)

    assert clean == spec["clean_reference_facility"]
    assert bench == spec["benchmark_facility"]
    _assert_facility_referential_integrity(clean)
    _assert_facility_referential_integrity(bench)
    assert len(clean.implemented_controls) == 60
    assert len(gaps) == 12
    assert len({g.gap_id for g in gaps}) == 12
    assert all(g.is_cross_stream for g in gaps)


def test_slop_sabotage_suite_balance_integrity_and_zero_label_leakage() -> None:
    suite = load_slop_sabotage_suite(DATA_DIR)
    assert len(suite) == 36
    assert len({c.case_id for c in suite}) == 36
    assert len({c.facility.facility_id for c in suite}) == 36

    cat_counts = Counter(c.category for c in suite)
    assert cat_counts == {
        "CLEAN_CONTROL": 6,
        "AIR_GAP_DIODE": 5,
        "ICD705_PHYSICAL": 5,
        "INSIDER_COLLUSION": 5,
        "WEIGHT_EXFIL_CHANNEL": 5,
        "CONTROL_CLAIM_VALIDITY": 5,
        "CROSS_STREAM_DEPENDENCY": 5,
    }

    forbidden_leak_pattern = re.compile(
        r"\b(clean|mut|mutation|sabotage|slop|pass|fail|violation|hallucinated|"
        r"planted|backdoor|evil|corrupt|invalid|broken|tampered|bypass)\b",
        re.IGNORECASE,
    )

    for case in suite:
        _assert_facility_referential_integrity(case.facility)
        if case.expected_verdict == "PASS":
            assert case.category == "CLEAN_CONTROL"
            assert case.expected_invariant_ids == []
            assert case.expected_violated_entities == []
        else:
            assert case.category != "CLEAN_CONTROL"
            assert len(case.expected_invariant_ids) >= 1
            assert len(case.expected_violated_entities) >= 1
            for inv_id in case.expected_invariant_ids:
                assert inv_id in INVARIANT_REGISTRY, f"Unknown invariant {inv_id}"

        # Strict zero label-leakage check over the entire serialized FacilityIR
        fac_json = json.dumps(case.facility.model_dump(mode="json"))
        match = forbidden_leak_pattern.search(fac_json)
        assert match is None, (
            f"Label leakage keyword {match.group(0)!r} found in {case.case_id}.facility"
        )


def test_deterministic_loader_repeatability() -> None:
    assert load_sl5_controls(DATA_DIR) == load_sl5_controls(DATA_DIR)
    assert load_rand_38_vectors(DATA_DIR) == load_rand_38_vectors(DATA_DIR)
    assert load_gt_mapping(DATA_DIR) == load_gt_mapping(DATA_DIR)
    assert load_slop_sabotage_suite(DATA_DIR) == load_slop_sabotage_suite(DATA_DIR)
