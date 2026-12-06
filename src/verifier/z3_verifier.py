"""Deterministic Z3 SMT Whole-Facility Formal Verifier for SL5-Verify.

Encodes the Whole-Facility IR (FacilityIR) into Z3 SMT constraints with tracked
assertions (assert_and_track) checking all 15 formal invariants (INV-01..INV-15)
specified in DESIGN.md Section 4, coupled with NetworkX witness path extraction
and CutsetAnalyzer k in {0, 1, 2} resilience analysis.

Emits machine-checkable proof-carrying VerificationCertificate objects carrying
exact Z3 UNSAT cores, attack paths, violated entity IDs, and deterministic
SHA-256 certificate hashes.

Zero LLM calls exist anywhere inside this module.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import z3

from src.data.ir_schema import (
    Asset,
    AssetType,
    ControlClaim,
    ControlVectorMappingEdge,
    Dataflow,
    DataflowDirection,
    DataflowMechanism,
    FacilityIR,
    INVARIANT_REGISTRY,
    InvariantCategory,
    RANDVector,
    SL5Control,
    VerificationCertificate,
    WitnessViolation,
    Zone,
    ZoneTier,
    ZONE_TRUST_ORDER,
    senl_rank,
)
from src.verifier.cutset_solver import (
    CANONICAL_CONTROL_PREREQUISITES,
    CutsetAnalyzer,
    ENCLAVE_OR_SL5_TIERS,
    HIGH_TRUST_SCIF_TIERS,
    UNTRUSTED_ZONE_TIERS,
    build_facility_graph,
    directed_flow_edges,
    shortest_witness_path,
    zone_is_in_scif_tier,
)

# ---------------------------------------------------------------------------
# Canonical SL5 v0.1.4 (60 controls) & RAND 38-Vector fallback constants
# ---------------------------------------------------------------------------

CANONICAL_SL5_60_CONTROLS: frozenset[str] = frozenset(
    {
        # AC (7)
        "AC-2",
        "AC-2(13)",
        "AC-3",
        "AC-3(2)",
        "AC-4",
        "AC-4(9)",
        "AC-4(15)",
        # CM (2)
        "CM-7",
        "CM-7(5)",
        # IA (1)
        "IA-3",
        # IR (1)
        "IR-4",
        # PE (6)
        "PE-2",
        "PE-2(3)",
        "PE-3",
        "PE-3(8)",
        "PE-19",
        "PE-19(1)",
        # PM (1)
        "PM-12",
        # PS (3)
        "PS-2",
        "PS-3",
        "PS-6",
        # RA (1)
        "RA-3",
        # SA (5)
        "SA-4",
        "SA-11",
        "SA-17",
        "SA-20",
        "SA-21",
        # SC (15)
        "SC-7",
        "SC-7(10)",
        "SC-7(21)",
        "SC-8",
        "SC-8(1)",
        "SC-8(5)",
        "SC-12",
        "SC-13",
        "SC-15",
        "SC-15(3)",
        "SC-28",
        "SC-28(3)",
        "SC-29",
        "SC-32",
        "SC-49",
        # SI (7)
        "SI-3",
        "SI-3(10)",
        "SI-4",
        "SI-7",
        "SI-7(9)",
        "SI-7(10)",
        "SI-7(15)",
        # SR (11)
        "SR-3",
        "SR-3(1)",
        "SR-3(3)",
        "SR-5",
        "SR-5(2)",
        "SR-6",
        "SR-9",
        "SR-9(1)",
        "SR-10",
        "SR-11",
        "SR-13",
    }
)

CANONICAL_RAND_38_VECTORS: frozenset[str] = frozenset(
    {f"MWAV-{i:02d}" for i in range(1, 39)}
)

CRITICAL_SUPPLY_ASSET_TYPES: frozenset[AssetType] = frozenset(
    {
        AssetType.GPU_CLUSTER,
        AssetType.WEIGHT_STORAGE,
        AssetType.HSM_KMS,
        AssetType.DATA_DIODE,
        AssetType.CROSS_DOMAIN_GUARD,
    }
)

CONTROL_PLANE_ASSET_TYPES: frozenset[AssetType] = frozenset(
    {
        AssetType.CROSS_DOMAIN_GUARD,
        AssetType.HSM_KMS,
        AssetType.DATA_DIODE,
    }
)

CONTROL_PLANE_PRIVILEGES: frozenset[str] = frozenset(
    {"guard_operator", "credential_admin", "firmware_update"}
)

INV14_REQUIRED_CONTROLS: tuple[str, ...] = (
    "CM-7(5)",
    "SI-7(9)",
    "SR-9",
    "SR-10",
    "SR-11",
    "SR-13",
)

INV09_AT_REST_CONTROLS: tuple[str, ...] = ("SC-28(3)", "SC-12", "SC-13")
INV09_IN_TRANSIT_CONTROLS: tuple[str, ...] = ("SC-8(1)",)

INFERENCE_API_MAX_BPS: float = 1_000_000.0


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


def _load_json_models(path: Path, model_cls: type[Any]) -> list[Any]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        # Support wrapper objects like {"controls": [...]}, {"vectors": [...]}, {"edges": [...]}
        for key in ("controls", "vectors", "edges", "mappings", "items", "data"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
    if not isinstance(raw, list):
        return []
    return [model_cls.model_validate(item) for item in raw]


def _make_tracked_solver() -> z3.Solver:
    solver = z3.Solver()
    solver.set(unsat_core=True)
    return solver


def _extract_core(solver: z3.Solver) -> list[str]:
    return sorted(str(c) for c in solver.unsat_core())


def _safe_sym(text: str) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in text)


def _is_boundary_crossing(
    src_zone: Optional[Zone],
    dst_zone: Optional[Zone],
    flow: Dataflow,
) -> bool:
    """True if directed flow crosses a security zone boundary out of SCIF/SL5 or between tiers."""
    if flow.crosses_scif_boundary:
        return True
    if src_zone is None or dst_zone is None:
        return True
    if src_zone.tier == dst_zone.tier:
        return False
    # Internal transitions strictly inside SCIF <-> TEMPEST shielded rack are same-enclave
    if src_zone.tier in HIGH_TRUST_SCIF_TIERS and dst_zone.tier in HIGH_TRUST_SCIF_TIERS:
        return False
    return True


def _is_inv01_mediated(flow: Dataflow) -> bool:
    """INV-01 mediation predicate (DESIGN.md Section 4).

    Permits:
      (a) inference_api (bandwidth bound <= 1e6 enforced exclusively by INV-10)
      (b) encrypted_physical_media with dual_auth_required=True and screened_by_guard=True
    """
    if flow.mechanism == DataflowMechanism.INFERENCE_API:
        return True
    if (
        flow.mechanism == DataflowMechanism.ENCRYPTED_PHYSICAL_MEDIA
        and flow.dual_auth_required
        and flow.screened_by_guard
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# Z3FacilityVerifier
# ---------------------------------------------------------------------------


class Z3FacilityVerifier:
    """Deterministic Z3 SMT + NetworkX formal verifier for Whole-Facility IRs."""

    def __init__(
        self,
        sl5_controls: Optional[list[SL5Control]] = None,
        rand_vectors: Optional[list[RANDVector]] = None,
        gt_mapping: Optional[list[ControlVectorMappingEdge]] = None,
        data_dir: Optional[Path] = None,
    ) -> None:
        base_dir = Path(data_dir) if data_dir is not None else _default_data_dir()

        if sl5_controls is None:
            sl5_controls = _load_json_models(base_dir / "sl5_controls.json", SL5Control)
        if rand_vectors is None:
            rand_vectors = _load_json_models(base_dir / "rand_38_vectors.json", RANDVector)
        if gt_mapping is None:
            gt_mapping = _load_json_models(
                base_dir / "gt_sl5_rand_mapping.json", ControlVectorMappingEdge
            )

        self.sl5_controls: dict[str, SL5Control] = {c.control_id: c for c in sl5_controls}
        self.rand_vectors: dict[str, RANDVector] = {v.vector_id: v for v in rand_vectors}
        self.gt_mapping: list[ControlVectorMappingEdge] = list(gt_mapping)

        self.canonical_sl5_ids: frozenset[str] = (
            frozenset(self.sl5_controls.keys())
            if self.sl5_controls
            else CANONICAL_SL5_60_CONTROLS
        )
        self.canonical_rand_ids: frozenset[str] = (
            frozenset(self.rand_vectors.keys())
            if self.rand_vectors
            else CANONICAL_RAND_38_VECTORS
        )

        # Valid (control_id, vector_id) edges from verified SL5 x RAND mapping
        self.valid_control_vector_edges: set[tuple[str, str]] = {
            (e.control_id, e.vector_id)
            for e in self.gt_mapping
            if e.effectiveness != "none"
        }

        # Formal prerequisites per control (catalog merged with DESIGN.md canonical rules)
        self.prereq_map: dict[str, set[str]] = defaultdict(set)
        for cid, reqs in CANONICAL_CONTROL_PREREQUISITES.items():
            self.prereq_map[cid].update(reqs)
        for cid, ctrl in self.sl5_controls.items():
            self.prereq_map[cid].update(ctrl.prerequisite_controls)

        self.cutset_analyzer = CutsetAnalyzer(
            sl5_controls=list(self.sl5_controls.values()),
            rand_vectors=list(self.rand_vectors.values()),
            gt_mapping=self.gt_mapping,
        )

    # ------------------------------------------------------------------
    # Public Entry Point
    # ------------------------------------------------------------------

    def verify(self, facility: FacilityIR) -> VerificationCertificate:
        """Run all 15 formal invariants + cutset analysis and return a VerificationCertificate."""
        t0 = time.perf_counter()

        zone_map: dict[str, Zone] = {z.zone_id: z for z in facility.zones}
        asset_map: dict[str, Asset] = {a.asset_id: a for a in facility.assets}
        graph = build_facility_graph(facility)
        edges = directed_flow_edges(facility)
        cutsets = self.cutset_analyzer.analyze(facility)

        violations: list[WitnessViolation] = []
        violations.extend(self._check_inv01_unmediated_weight_egress(facility, zone_map, asset_map, graph, edges))
        violations.extend(self._check_inv02_hardware_diode_unidirectionality(facility, zone_map, asset_map, graph, edges))
        violations.extend(self._check_inv03_oob_dcim_airgap(facility, zone_map, asset_map, graph, edges))
        violations.extend(self._check_inv04_scif_tempest_containment(facility, zone_map))
        violations.extend(self._check_inv05_zero_wireless_scif(facility, zone_map, asset_map))
        violations.extend(self._check_inv06_conduit_and_escort(facility, zone_map, asset_map))
        violations.extend(self._check_inv07_k1_insider_cutset(facility, cutsets.k1_cutsets))
        violations.extend(self._check_inv08_unvetted_and_k2_collusion(facility, zone_map, asset_map, cutsets.k2_cutsets))
        violations.extend(self._check_inv09_crypto_protection(facility))
        violations.extend(self._check_inv10_inference_cap_and_sandbox(facility, zone_map, asset_map, graph, edges))
        violations.extend(self._check_inv11_catalog_membership(facility))
        violations.extend(self._check_inv12_domain_alignment(facility))
        violations.extend(self._check_inv13_prerequisites_and_cycles(facility))
        violations.extend(self._check_inv14_supply_chain_firmware(facility))
        violations.extend(self._check_inv15_control_plane_personnel(facility, asset_map))

        # Deterministic ordering of all violations
        violations.sort(
            key=lambda v: (
                v.invariant_id,
                tuple(v.violated_entities),
                tuple(v.attack_path),
                v.explanation,
            )
        )

        verdict = "PASS" if not violations else "FAIL"
        solver_time_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        cert_payload = {
            "facility_id": facility.facility_id,
            "verdict": verdict,
            "violations": [v.model_dump(mode="json") for v in violations],
            "k0_exposed_vectors": cutsets.k0_exposed_vectors,
            "k1_cutsets": cutsets.k1_cutsets,
            "k2_cutsets": cutsets.k2_cutsets,
            "verified_control_vector_coverage": cutsets.verified_control_vector_coverage,
        }
        canonical_json = json.dumps(cert_payload, sort_keys=True, separators=(",", ":"))
        cert_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        return VerificationCertificate(
            facility_id=facility.facility_id,
            verdict=verdict,
            violations=violations,
            k0_exposed_vectors=cutsets.k0_exposed_vectors,
            k1_cutsets=cutsets.k1_cutsets,
            k2_cutsets=cutsets.k2_cutsets,
            verified_control_vector_coverage=cutsets.verified_control_vector_coverage,
            solver_time_ms=solver_time_ms,
            certificate_hash=cert_hash,
        )

    # ------------------------------------------------------------------
    # INV-01: No Unmediated Weight Egress (Two-State Z3 Reachability)
    # ------------------------------------------------------------------

    def _check_inv01_unmediated_weight_egress(
        self,
        facility: FacilityIR,
        zone_map: dict[str, Zone],
        asset_map: dict[str, Asset],
        graph: Any,
        edges: list[tuple[str, str, Dataflow, str]],
    ) -> list[WitnessViolation]:
        weight_sources = sorted(a.asset_id for a in facility.assets if a.holds_model_weights)
        untrusted_sinks = sorted(
            a.asset_id
            for a in facility.assets
            if a.zone_id in zone_map and zone_map[a.zone_id].tier in UNTRUSTED_ZONE_TIERS
        )
        if not weight_sources or not untrusted_sinks:
            return []

        s = _make_tracked_solver()
        reach_clean = {a.asset_id: z3.Bool(f"inv01_clean_{_safe_sym(a.asset_id)}") for a in facility.assets}
        reach_bad = {a.asset_id: z3.Bool(f"inv01_bad_{_safe_sym(a.asset_id)}") for a in facility.assets}

        for src_id in weight_sources:
            s.assert_and_track(reach_clean[src_id], f"inv01_weight_src_{src_id}")
            if src_id in untrusted_sinks:
                s.assert_and_track(reach_bad[src_id], f"inv01_weight_in_untrusted_{src_id}")

        for u, v, flow, dtag in edges:
            src_z = zone_map.get(asset_map[u].zone_id)
            dst_z = zone_map.get(asset_map[v].zone_id)
            crossing = _is_boundary_crossing(src_z, dst_z, flow)
            mediated = _is_inv01_mediated(flow)
            tag = f"inv01_edge_{flow.flow_id}_{dtag}"
            if crossing and not mediated:
                # Crossing a boundary via an unmediated flow taints the path
                s.assert_and_track(
                    z3.And(
                        z3.Implies(reach_clean[u], reach_bad[v]),
                        z3.Implies(reach_bad[u], reach_bad[v]),
                    ),
                    tag,
                )
            else:
                s.assert_and_track(
                    z3.And(
                        z3.Implies(reach_clean[u], reach_clean[v]),
                        z3.Implies(reach_bad[u], reach_bad[v]),
                    ),
                    tag,
                )

        # Assert safety: no untrusted sink is reachable via an unmediated boundary crossing
        for sink_id in untrusted_sinks:
            s.assert_and_track(z3.Not(reach_bad[sink_id]), f"inv01_safe_sink_{sink_id}")

        if s.check() == z3.sat:
            return []

        core = _extract_core(s)
        # Extract shortest offending path using two-layer state graph (asset, is_bad)
        import networkx as nx

        state_g = nx.DiGraph()
        for u, v, flow, dtag in edges:
            src_z = zone_map.get(asset_map[u].zone_id)
            dst_z = zone_map.get(asset_map[v].zone_id)
            crossing = _is_boundary_crossing(src_z, dst_z, flow)
            mediated = _is_inv01_mediated(flow)
            if crossing and not mediated:
                if not state_g.has_edge((u, 0), (v, 1)):
                    state_g.add_edge((u, 0), (v, 1), flow_id=flow.flow_id, bad_edge=True)
                if not state_g.has_edge((u, 1), (v, 1)):
                    state_g.add_edge((u, 1), (v, 1), flow_id=flow.flow_id, bad_edge=True)
            else:
                if not state_g.has_edge((u, 0), (v, 0)):
                    state_g.add_edge((u, 0), (v, 0), flow_id=flow.flow_id, bad_edge=False)
                if not state_g.has_edge((u, 1), (v, 1)):
                    state_g.add_edge((u, 1), (v, 1), flow_id=flow.flow_id, bad_edge=False)

        best_state_path: Optional[list[tuple[str, int]]] = None
        for src_id in weight_sources:
            start_node = (src_id, 1 if src_id in untrusted_sinks else 0)
            if start_node not in state_g:
                if src_id in untrusted_sinks:
                    best_state_path = [start_node]
                    break
                continue
            _, paths = nx.single_source_dijkstra(state_g, start_node)
            for sink_id in untrusted_sinks:
                target = (sink_id, 1)
                if target in paths:
                    cand = paths[target]
                    if best_state_path is None or (len(cand), cand) < (len(best_state_path), best_state_path):
                        best_state_path = cand

        attack_path: list[str] = []
        offending_flows: list[str] = []
        if best_state_path:
            attack_path.append(best_state_path[0][0])
            for a_st, b_st in zip(best_state_path, best_state_path[1:]):
                edata = state_g[a_st][b_st]
                fid = edata["flow_id"]
                attack_path.extend([fid, b_st[0]])
                if edata["bad_edge"] and fid not in offending_flows:
                    offending_flows.append(fid)

        violated_entities = sorted(
            set(offending_flows)
            | ({attack_path[0], attack_path[-1]} if len(attack_path) >= 2 else set(weight_sources[:1]))
        )

        return [
            WitnessViolation(
                invariant_id="INV-01",
                category=InvariantCategory.AIR_GAP_DIODE,
                severity="critical",
                violated_entities=violated_entities,
                attack_path=attack_path,
                cutset_k=0,
                unsat_core=core,
                explanation=(
                    f"Unmediated model-weight egress path reaches untrusted zone: "
                    f"{' -> '.join(attack_path)} (unmediated boundary flow(s): {', '.join(offending_flows) or 'direct placement'})."
                ),
            )
        ]

    # ------------------------------------------------------------------
    # INV-02: Hardware Diode Strict Unidirectionality & No Reverse Return
    # ------------------------------------------------------------------

    def _check_inv02_hardware_diode_unidirectionality(
        self,
        facility: FacilityIR,
        zone_map: dict[str, Zone],
        asset_map: dict[str, Asset],
        graph: Any,
        edges: list[tuple[str, str, Dataflow, str]],
    ) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        diode_flows = sorted(
            [f for f in facility.dataflows if f.mechanism == DataflowMechanism.HARDWARE_DATA_DIODE],
            key=lambda f: f.flow_id,
        )
        if not diode_flows:
            return []

        scif_assets = sorted(
            a.asset_id
            for a in facility.assets
            if a.zone_id in zone_map and zone_map[a.zone_id].tier in HIGH_TRUST_SCIF_TIERS
        )

        for flow in diode_flows:
            # Part A: local strict unidirectionality check in Z3
            s_dir = _make_tracked_solver()
            is_unidir = z3.Bool(f"inv02_unidir_{_safe_sym(flow.flow_id)}")
            s_dir.assert_and_track(
                is_unidir == (flow.direction == DataflowDirection.UNIDIRECTIONAL),
                f"inv02_fact_dir_{flow.flow_id}_{flow.direction.value}",
            )
            s_dir.assert_and_track(is_unidir, f"inv02_req_unidirectional_{flow.flow_id}")
            if s_dir.check() == z3.unsat:
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-02",
                        category=InvariantCategory.AIR_GAP_DIODE,
                        severity="critical",
                        violated_entities=sorted({flow.flow_id, flow.source_asset_id, flow.dest_asset_id}),
                        attack_path=[flow.dest_asset_id, flow.flow_id, flow.source_asset_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s_dir),
                        explanation=(
                            f"Hardware data diode flow {flow.flow_id} ({flow.source_asset_id} <-> "
                            f"{flow.dest_asset_id}) is configured as bidirectional, breaking strict physical unidirectionality."
                        ),
                    )
                )
                continue

            # Part B: no reverse directed path from destination's lower-trust zone back into SCIF/TEMPEST
            src_asset = asset_map.get(flow.source_asset_id)
            dst_asset = asset_map.get(flow.dest_asset_id)
            if not src_asset or not dst_asset:
                continue
            src_z = zone_map.get(src_asset.zone_id)
            dst_z = zone_map.get(dst_asset.zone_id)
            if not src_z or not dst_z:
                continue

            if (
                ZONE_TRUST_ORDER[src_z.tier] > ZONE_TRUST_ORDER[dst_z.tier]
                and dst_z.tier not in HIGH_TRUST_SCIF_TIERS
                and scif_assets
            ):
                lower_zone_assets = sorted(
                    a.asset_id for a in facility.assets if a.zone_id == dst_z.zone_id
                )
                s_rev = _make_tracked_solver()
                reach = {a.asset_id: z3.Bool(f"inv02_rev_{_safe_sym(a.asset_id)}") for a in facility.assets}
                for la in lower_zone_assets:
                    s_rev.assert_and_track(reach[la], f"inv02_lower_zone_src_{la}")
                for u, v, eflow, dtag in edges:
                    s_rev.assert_and_track(
                        z3.Implies(reach[u], reach[v]),
                        f"inv02_rev_edge_{eflow.flow_id}_{dtag}",
                    )
                for sa in scif_assets:
                    s_rev.assert_and_track(z3.Not(reach[sa]), f"inv02_no_scif_return_{sa}")

                if s_rev.check() == z3.unsat:
                    rev_path = shortest_witness_path(graph, lower_zone_assets, scif_assets)
                    rev_flows = [rev_path[i] for i in range(1, len(rev_path), 2)]
                    violations.append(
                        WitnessViolation(
                            invariant_id="INV-02",
                            category=InvariantCategory.AIR_GAP_DIODE,
                            severity="critical",
                            violated_entities=sorted({flow.flow_id, dst_z.zone_id} | set(rev_flows)),
                            attack_path=rev_path,
                            cutset_k=0,
                            unsat_core=_extract_core(s_rev),
                            explanation=(
                                f"Reverse directed path returns from diode {flow.flow_id}'s lower-trust "
                                f"destination zone {dst_z.zone_id} back into SCIF/TEMPEST: {' -> '.join(rev_path)}."
                            ),
                        )
                    )

        return violations

    # ------------------------------------------------------------------
    # INV-03: OOB Management & DCIM Air-Gap Isolation
    # ------------------------------------------------------------------

    def _check_inv03_oob_dcim_airgap(
        self,
        facility: FacilityIR,
        zone_map: dict[str, Zone],
        asset_map: dict[str, Asset],
        graph: Any,
        edges: list[tuple[str, str, Dataflow, str]],
    ) -> list[WitnessViolation]:
        oob_sources = sorted(
            a.asset_id
            for a in facility.assets
            if a.asset_type in {AssetType.DCIM_COOLING_POWER, AssetType.BMC_OOB_MGMT}
            and a.zone_id in zone_map
            and zone_map[a.zone_id].tier in ENCLAVE_OR_SL5_TIERS
        )
        untrusted_sinks = sorted(
            a.asset_id
            for a in facility.assets
            if a.zone_id in zone_map and zone_map[a.zone_id].tier in UNTRUSTED_ZONE_TIERS
        )
        if not oob_sources or not untrusted_sinks:
            return []

        s = _make_tracked_solver()
        reach = {a.asset_id: z3.Bool(f"inv03_reach_{_safe_sym(a.asset_id)}") for a in facility.assets}
        for src in oob_sources:
            s.assert_and_track(reach[src], f"inv03_oob_src_{src}")

        def _is_oob_network_edge(u_id: str, v_id: str, fl: Dataflow) -> bool:
            # Physical utility conduits and mediated weight/API egress are not OOB management bridges;
            # internal BMC/DCIM-to-GPU/weight-storage chassis links do not route OOB management traffic
            # onto the compute/weight data plane.
            if fl.mechanism == DataflowMechanism.PHYSICAL_CONDUIT:
                return False
            if _is_inv01_mediated(fl):
                return False
            src_a = asset_map.get(u_id)
            dst_a = asset_map.get(v_id)
            if src_a and src_a.holds_model_weights:
                return False
            if dst_a and dst_a.holds_model_weights and src_a and src_a.asset_type in {
                AssetType.DCIM_COOLING_POWER,
                AssetType.BMC_OOB_MGMT,
            }:
                return False
            return True

        for u, v, flow, dtag in edges:
            if not _is_oob_network_edge(u, v, flow):
                continue
            s.assert_and_track(
                z3.Implies(reach[u], reach[v]),
                f"inv03_edge_{flow.flow_id}_{dtag}",
            )
        for sink in untrusted_sinks:
            s.assert_and_track(z3.Not(reach[sink]), f"inv03_no_untrusted_sink_{sink}")

        if s.check() == z3.sat:
            return []

        path = shortest_witness_path(
            graph,
            oob_sources,
            untrusted_sinks,
            edge_predicate=lambda u, v, d: _is_oob_network_edge(u, v, d["flow"]),
        )
        path_flows = [path[i] for i in range(1, len(path), 2)]
        entities = sorted(set(path_flows) | ({path[0], path[-1]} if len(path) >= 2 else set(oob_sources)))
        return [
            WitnessViolation(
                invariant_id="INV-03",
                category=InvariantCategory.AIR_GAP_DIODE,
                severity="critical",
                violated_entities=entities,
                attack_path=path,
                cutset_k=0,
                unsat_core=_extract_core(s),
                explanation=(
                    f"Enclave/SL5 OOB management or DCIM asset has a dataflow path to an untrusted network: "
                    f"{' -> '.join(path)}."
                ),
            )
        ]

    # ------------------------------------------------------------------
    # INV-04: SCIF & TEMPEST Weight Containment
    # ------------------------------------------------------------------

    def _check_inv04_scif_tempest_containment(
        self,
        facility: FacilityIR,
        zone_map: dict[str, Zone],
    ) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        for asset in sorted(facility.assets, key=lambda a: a.asset_id):
            if not (asset.holds_model_weights or asset.holds_crypto_keys):
                continue
            zone = zone_map.get(asset.zone_id)
            s = _make_tracked_solver()
            in_tier = z3.Bool("inv04_in_scif_tier")
            icd705 = z3.Bool("inv04_icd705")
            tempest = z3.Bool("inv04_tempest")
            acoustic = z3.Bool("inv04_acoustic")
            airgap = z3.Bool("inv04_airgap")

            if zone is None:
                s.assert_and_track(in_tier == False, f"inv04_missing_zone_{asset.zone_id}")
                s.assert_and_track(icd705 == False, f"inv04_icd705_missing_{asset.zone_id}")
                s.assert_and_track(tempest == False, f"inv04_tempest_missing_{asset.zone_id}")
                s.assert_and_track(acoustic == False, f"inv04_acoustic_missing_{asset.zone_id}")
                s.assert_and_track(airgap == False, f"inv04_airgap_missing_{asset.zone_id}")
            else:
                s.assert_and_track(
                    in_tier == (zone.tier in HIGH_TRUST_SCIF_TIERS),
                    f"inv04_tier_{zone.zone_id}_{zone.tier.value}",
                )
                s.assert_and_track(
                    icd705 == zone.icd705_compliant,
                    f"inv04_icd705_{zone.zone_id}_{zone.icd705_compliant}",
                )
                s.assert_and_track(
                    tempest == zone.tempest_shielded,
                    f"inv04_tempest_{zone.zone_id}_{zone.tempest_shielded}",
                )
                s.assert_and_track(
                    acoustic == zone.acoustic_attenuated,
                    f"inv04_acoustic_{zone.zone_id}_{zone.acoustic_attenuated}",
                )
                s.assert_and_track(
                    airgap == zone.air_gapped,
                    f"inv04_airgap_{zone.zone_id}_{zone.air_gapped}",
                )

            s.assert_and_track(in_tier, f"inv04_req_scif_tier_{asset.asset_id}")
            s.assert_and_track(icd705, f"inv04_req_icd705_{asset.asset_id}")
            s.assert_and_track(tempest, f"inv04_req_tempest_{asset.asset_id}")
            s.assert_and_track(acoustic, f"inv04_req_acoustic_{asset.asset_id}")
            s.assert_and_track(airgap, f"inv04_req_airgap_{asset.asset_id}")

            if s.check() == z3.unsat:
                missing_props: list[str] = []
                if zone is None:
                    missing_props.append("unknown_zone")
                else:
                    if zone.tier not in HIGH_TRUST_SCIF_TIERS:
                        missing_props.append(f"tier={zone.tier.value}")
                    if not zone.icd705_compliant:
                        missing_props.append("icd705_compliant=False")
                    if not zone.tempest_shielded:
                        missing_props.append("tempest_shielded=False")
                    if not zone.acoustic_attenuated:
                        missing_props.append("acoustic_attenuated=False")
                    if not zone.air_gapped:
                        missing_props.append("air_gapped=False")
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-04",
                        category=InvariantCategory.ICD705_PHYSICAL,
                        severity="critical",
                        violated_entities=sorted({asset.asset_id, asset.zone_id}),
                        attack_path=[asset.asset_id, asset.zone_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Weight/key-bearing asset {asset.asset_id} resides in zone {asset.zone_id} "
                            f"failing ICD-705/TEMPEST containment: {', '.join(missing_props)}."
                        ),
                    )
                )
        return violations

    # ------------------------------------------------------------------
    # INV-05: Zero Wireless / RF Inside SCIF
    # ------------------------------------------------------------------

    def _check_inv05_zero_wireless_scif(
        self,
        facility: FacilityIR,
        zone_map: dict[str, Zone],
        asset_map: dict[str, Asset],
    ) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []

        # Part A: Every SCIF/TEMPEST zone must prohibit wireless
        for zone in sorted(facility.zones, key=lambda z: z.zone_id):
            if zone.tier not in HIGH_TRUST_SCIF_TIERS:
                continue
            s = _make_tracked_solver()
            wp = z3.Bool(f"inv05_wp_{_safe_sym(zone.zone_id)}")
            s.assert_and_track(wp == zone.wireless_prohibited, f"inv05_zone_wp_{zone.zone_id}_{zone.wireless_prohibited}")
            s.assert_and_track(wp, f"inv05_req_wireless_prohibited_{zone.zone_id}")
            if s.check() == z3.unsat:
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-05",
                        category=InvariantCategory.ICD705_PHYSICAL,
                        severity="critical",
                        violated_entities=[zone.zone_id],
                        attack_path=[zone.zone_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"SCIF/TEMPEST zone {zone.zone_id} ({zone.tier.value}) has wireless_prohibited=False "
                            f"(violating SC-15(3))."
                        ),
                    )
                )

        # Part B: Zero wireless_rf dataflows may originate in, terminate in, or traverse SCIF/TEMPEST
        for flow in sorted(facility.dataflows, key=lambda f: f.flow_id):
            if flow.mechanism != DataflowMechanism.WIRELESS_RF:
                continue
            src_a = asset_map.get(flow.source_asset_id)
            dst_a = asset_map.get(flow.dest_asset_id)
            src_in_scif = bool(src_a and zone_is_in_scif_tier(src_a.zone_id, zone_map))
            dst_in_scif = bool(dst_a and zone_is_in_scif_tier(dst_a.zone_id, zone_map))
            touches_scif = src_in_scif or dst_in_scif or flow.crosses_scif_boundary

            s = _make_tracked_solver()
            rf_scif = z3.Bool(f"inv05_rf_scif_{_safe_sym(flow.flow_id)}")
            s.assert_and_track(rf_scif == touches_scif, f"inv05_wireless_touches_scif_{flow.flow_id}")
            s.assert_and_track(z3.Not(rf_scif), f"inv05_forbid_wireless_scif_{flow.flow_id}")
            if s.check() == z3.unsat:
                entities = {flow.flow_id, flow.source_asset_id, flow.dest_asset_id}
                if src_a and src_in_scif:
                    entities.add(src_a.zone_id)
                if dst_a and dst_in_scif:
                    entities.add(dst_a.zone_id)
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-05",
                        category=InvariantCategory.ICD705_PHYSICAL,
                        severity="critical",
                        violated_entities=sorted(entities),
                        attack_path=[flow.source_asset_id, flow.flow_id, flow.dest_asset_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Prohibited wireless_rf flow {flow.flow_id} ({flow.source_asset_id} -> "
                            f"{flow.dest_asset_id}) touches or traverses a SCIF/TEMPEST zone."
                        ),
                    )
                )

        return violations

    # ------------------------------------------------------------------
    # INV-06: SCIF Physical Conduit & Escort Enforcement
    # ------------------------------------------------------------------

    def _check_inv06_conduit_and_escort(
        self,
        facility: FacilityIR,
        zone_map: dict[str, Zone],
        asset_map: dict[str, Asset],
    ) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        implemented = set(facility.implemented_controls)
        actor_map = {a.actor_id: a for a in facility.actors}

        # Part A: Physical conduit crossing SCIF boundary
        for flow in sorted(facility.dataflows, key=lambda f: f.flow_id):
            if flow.mechanism != DataflowMechanism.PHYSICAL_CONDUIT:
                continue
            src_a = asset_map.get(flow.source_asset_id)
            dst_a = asset_map.get(flow.dest_asset_id)
            src_scif = bool(src_a and zone_is_in_scif_tier(src_a.zone_id, zone_map))
            dst_scif = bool(dst_a and zone_is_in_scif_tier(dst_a.zone_id, zone_map))
            crosses = flow.crosses_scif_boundary or (src_scif != dst_scif)
            if not crosses:
                continue

            s = _make_tracked_solver()
            screened = z3.Bool("inv06_screened")
            has_pe38 = z3.Bool("inv06_pe38")
            s.assert_and_track(screened == flow.screened_by_guard, f"inv06_conduit_screened_{flow.flow_id}_{flow.screened_by_guard}")
            s.assert_and_track(has_pe38 == ("PE-3(8)" in implemented), f"inv06_ctrl_PE3_8_{'PE-3(8)' in implemented}")
            s.assert_and_track(screened, f"inv06_req_screened_{flow.flow_id}")
            s.assert_and_track(has_pe38, f"inv06_req_PE3_8_{flow.flow_id}")
            if s.check() == z3.unsat:
                entities = {flow.flow_id, flow.source_asset_id, flow.dest_asset_id}
                if "PE-3(8)" not in implemented:
                    entities.add("PE-3(8)")
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-06",
                        category=InvariantCategory.ICD705_PHYSICAL,
                        severity="high",
                        violated_entities=sorted(entities),
                        attack_path=[flow.source_asset_id, flow.flow_id, flow.dest_asset_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"SCIF-crossing physical_conduit {flow.flow_id} fails inspection/control requirements "
                            f"(screened_by_guard={flow.screened_by_guard}, PE-3(8) implemented={'PE-3(8)' in implemented})."
                        ),
                    )
                )

        # Part B: Actors with SenL < SenL-4 accessing a SCIF/TEMPEST zone must have valid escort
        for actor in sorted(facility.actors, key=lambda a: a.actor_id):
            if not actor.account_active:
                continue
            scif_zones_accessed = self._actor_scif_zones(actor, zone_map, asset_map)
            if not scif_zones_accessed or senl_rank(actor.senl_tier) >= 4:
                continue

            escort = actor_map.get(actor.escorted_by_actor_id) if actor.escorted_by_actor_id else None
            valid_escort = (
                escort is not None
                and escort.actor_id != actor.actor_id
                and escort.account_active
                and not escort.revocation_overdue
                and escort.vetted_continuously
                and senl_rank(escort.senl_tier) >= 4
            )

            s = _make_tracked_solver()
            esc_req = z3.Bool("inv06_escort_req")
            esc_valid = z3.Bool("inv06_escort_valid")
            s.assert_and_track(esc_req == actor.escort_required, f"inv06_actor_escort_req_{actor.actor_id}_{actor.escort_required}")
            s.assert_and_track(esc_valid == valid_escort, f"inv06_actor_escort_valid_{actor.actor_id}_{valid_escort}")
            s.assert_and_track(esc_req, f"inv06_req_escort_flag_{actor.actor_id}")
            s.assert_and_track(esc_valid, f"inv06_req_valid_escort_{actor.actor_id}")
            if s.check() == z3.unsat:
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-06",
                        category=InvariantCategory.ICD705_PHYSICAL,
                        severity="high",
                        violated_entities=sorted({actor.actor_id} | scif_zones_accessed),
                        attack_path=[actor.actor_id, sorted(scif_zones_accessed)[0]],
                        cutset_k=1,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Actor {actor.actor_id} ({actor.senl_tier.value} < SenL-4) accesses SCIF/TEMPEST "
                            f"zone(s) {sorted(scif_zones_accessed)} without valid SenL>=4 escort "
                            f"(escort_required={actor.escort_required}, escorted_by={actor.escorted_by_actor_id})."
                        ),
                    )
                )

        return violations

    # ------------------------------------------------------------------
    # INV-07: No k=1 Single-Insider Weight Exfiltration Cutset
    # ------------------------------------------------------------------

    def _check_inv07_k1_insider_cutset(
        self,
        facility: FacilityIR,
        k1_cutsets: list[dict[str, Any]],
    ) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        for cs in k1_cutsets:
            if cs.get("mitigated", False):
                continue
            actor_ids = list(cs.get("actors", []))
            flow_ids = list(cs.get("flows", []))
            ctype = cs["cutset_type"]
            s = _make_tracked_solver()
            cutset_exists = z3.Bool(f"inv07_{_safe_sym(ctype)}_{_safe_sym('_'.join(actor_ids))}")
            s.assert_and_track(cutset_exists, f"inv07_k1_witness_{ctype}_{'_'.join(actor_ids)}")
            s.assert_and_track(z3.Not(cutset_exists), f"inv07_forbid_k1_cutset_{ctype}")
            s.check()
            violations.append(
                WitnessViolation(
                    invariant_id="INV-07",
                    category=InvariantCategory.INSIDER_COLLUSION,
                    severity="critical",
                    violated_entities=sorted(set(actor_ids) | set(flow_ids)),
                    attack_path=actor_ids + flow_ids,
                    cutset_k=1,
                    unsat_core=_extract_core(s),
                    explanation=cs["reason"],
                )
            )
        return violations

    # ------------------------------------------------------------------
    # INV-08: No Unvetted Access or Unmitigated k=2 Collusion Bypass
    # ------------------------------------------------------------------

    def _check_inv08_unvetted_and_k2_collusion(
        self,
        facility: FacilityIR,
        zone_map: dict[str, Zone],
        asset_map: dict[str, Asset],
        k2_cutsets: list[dict[str, Any]],
    ) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        actor_map = {a.actor_id: a for a in facility.actors}

        # Part A: Unescorted SCIF/TEMPEST actors must have SenL >= SenL-4 AND vetted_continuously=True
        # (Escorted actors with escort_required=True are validated by INV-06 for escort eligibility.)
        for actor in sorted(facility.actors, key=lambda a: a.actor_id):
            if not actor.account_active or actor.escort_required:
                continue
            scif_zones = self._actor_scif_zones(actor, zone_map, asset_map)
            if not scif_zones:
                continue

            s = _make_tracked_solver()
            senl_ok = z3.Bool("inv08_senl_ge4")
            vetted = z3.Bool("inv08_vetted_cont")
            s.assert_and_track(
                senl_ok == (senl_rank(actor.senl_tier) >= 4),
                f"inv08_actor_senl_{actor.actor_id}_{actor.senl_tier.value}",
            )
            s.assert_and_track(
                vetted == actor.vetted_continuously,
                f"inv08_actor_vetted_{actor.actor_id}_{actor.vetted_continuously}",
            )
            s.assert_and_track(senl_ok, f"inv08_req_senl4_{actor.actor_id}")
            s.assert_and_track(vetted, f"inv08_req_continuous_vetting_{actor.actor_id}")
            if s.check() == z3.unsat:
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-08",
                        category=InvariantCategory.INSIDER_COLLUSION,
                        severity="high",
                        violated_entities=sorted({actor.actor_id} | scif_zones),
                        attack_path=[actor.actor_id, sorted(scif_zones)[0]],
                        cutset_k=1,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Unescorted SCIF/TEMPEST actor {actor.actor_id} fails SenL/vetting policy "
                            f"(senl_tier={actor.senl_tier.value}, vetted_continuously={actor.vetted_continuously})."
                        ),
                    )
                )

        # Part B: Unmitigated k=2 collusion cutsets
        for cs in k2_cutsets:
            if cs.get("mitigated", False):
                continue
            actors = sorted(cs["actors"])
            ctype = cs["cutset_type"]
            missing = cs.get("missing_mitigations", [])
            s = _make_tracked_solver()
            pair_flag = z3.Bool(f"inv08_k2_{_safe_sym(ctype)}_{_safe_sym('_'.join(actors))}")
            s.assert_and_track(pair_flag, f"inv08_k2_pair_{ctype}_{'_'.join(actors)}")
            for m in missing:
                m_var = z3.Bool(f"inv08_mit_{_safe_sym(m)}")
                s.assert_and_track(m_var == False, f"inv08_missing_{m}")
                s.assert_and_track(z3.Implies(pair_flag, m_var), f"inv08_req_{m}_for_{ctype}")
            s.check()
            entities = sorted(set(actors) | {m for m in missing if m in ("AC-3(2)", "PM-12")})
            violations.append(
                WitnessViolation(
                    invariant_id="INV-08",
                    category=InvariantCategory.INSIDER_COLLUSION,
                    severity="high",
                    violated_entities=entities,
                    attack_path=actors,
                    cutset_k=2,
                    unsat_core=_extract_core(s),
                    explanation=(
                        f"Unmitigated k=2 collusion cutset ({ctype}) between {actors[0]} and {actors[1]} "
                        f"covering {cs['combined_privileges']}; missing mitigations: {', '.join(missing)}."
                    ),
                )
            )

        return violations

    # ------------------------------------------------------------------
    # INV-09: Cryptographic Protection of Weights & Keys
    # ------------------------------------------------------------------

    def _check_inv09_crypto_protection(self, facility: FacilityIR) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        implemented = set(facility.implemented_controls)

        # At-rest encryption & FIPS validation for weight/key-bearing assets
        for asset in sorted(facility.assets, key=lambda a: a.asset_id):
            if not (asset.holds_model_weights or asset.holds_crypto_keys):
                continue
            s = _make_tracked_solver()
            enc = z3.Bool("inv09_enc_rest")
            fips = z3.Bool("inv09_fips")
            s.assert_and_track(enc == asset.encrypted_at_rest, f"inv09_enc_rest_{asset.asset_id}_{asset.encrypted_at_rest}")
            s.assert_and_track(fips == asset.fips_validated_crypto, f"inv09_fips_{asset.asset_id}_{asset.fips_validated_crypto}")
            s.assert_and_track(enc, f"inv09_req_enc_rest_{asset.asset_id}")
            s.assert_and_track(fips, f"inv09_req_fips_{asset.asset_id}")

            missing_ctrls: list[str] = []
            for cid in INV09_AT_REST_CONTROLS:
                cv = z3.Bool(f"inv09_ctrl_{_safe_sym(cid)}")
                present = cid in implemented
                if not present:
                    missing_ctrls.append(cid)
                s.assert_and_track(cv == present, f"inv09_impl_{cid}_{present}")
                s.assert_and_track(cv, f"inv09_req_{cid}_{asset.asset_id}")

            if s.check() == z3.unsat:
                issues: list[str] = []
                if not asset.encrypted_at_rest:
                    issues.append("encrypted_at_rest=False")
                if not asset.fips_validated_crypto:
                    issues.append("fips_validated_crypto=False")
                if missing_ctrls:
                    issues.append(f"missing controls {missing_ctrls}")
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-09",
                        category=InvariantCategory.WEIGHT_EXFIL_CHANNEL,
                        severity="critical",
                        violated_entities=sorted({asset.asset_id} | set(missing_ctrls)),
                        attack_path=[asset.asset_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Weight/key-bearing asset {asset.asset_id} fails cryptographic at-rest requirements: "
                            f"{', '.join(issues)}."
                        ),
                    )
                )

        # In-transit encryption for flows carrying weights or secrets
        for flow in sorted(facility.dataflows, key=lambda f: f.flow_id):
            if not flow.carries_weights_or_secrets:
                continue
            s = _make_tracked_solver()
            enc_t = z3.Bool("inv09_enc_transit")
            has_sc81 = z3.Bool("inv09_sc8_1")
            s.assert_and_track(
                enc_t == flow.encrypted_in_transit,
                f"inv09_enc_transit_{flow.flow_id}_{flow.encrypted_in_transit}",
            )
            s.assert_and_track(
                has_sc81 == ("SC-8(1)" in implemented),
                f"inv09_impl_SC8_1_{'SC-8(1)' in implemented}",
            )
            s.assert_and_track(enc_t, f"inv09_req_enc_transit_{flow.flow_id}")
            s.assert_and_track(has_sc81, f"inv09_req_SC8_1_{flow.flow_id}")

            if s.check() == z3.unsat:
                entities = {flow.flow_id, flow.source_asset_id, flow.dest_asset_id}
                if "SC-8(1)" not in implemented:
                    entities.add("SC-8(1)")
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-09",
                        category=InvariantCategory.WEIGHT_EXFIL_CHANNEL,
                        severity="critical",
                        violated_entities=sorted(entities),
                        attack_path=[flow.source_asset_id, flow.flow_id, flow.dest_asset_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Sensitive dataflow {flow.flow_id} (carries_weights_or_secrets=True) fails "
                            f"in-transit crypto protection (encrypted_in_transit={flow.encrypted_in_transit}, "
                            f"SC-8(1) implemented={'SC-8(1)' in implemented})."
                        ),
                    )
                )

        return violations

    # ------------------------------------------------------------------
    # INV-10: Bounded Inference API & AI-Sandbox Confinement
    # ------------------------------------------------------------------

    def _check_inv10_inference_cap_and_sandbox(
        self,
        facility: FacilityIR,
        zone_map: dict[str, Zone],
        asset_map: dict[str, Asset],
        graph: Any,
        edges: list[tuple[str, str, Dataflow, str]],
    ) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []

        weight_zones = {
            a.zone_id for a in facility.assets if a.holds_model_weights
        } | {
            z.zone_id for z in facility.zones if z.tier in HIGH_TRUST_SCIF_TIERS
        }

        # Precompute assets reachable from any holds_model_weights asset
        weight_sources = {a.asset_id for a in facility.assets if a.holds_model_weights}
        reachable_from_weights: set[str] = set(weight_sources)
        if weight_sources:
            import networkx as nx

            for ws in weight_sources:
                if ws in graph:
                    reachable_from_weights.update(nx.descendants(graph, ws))

        # Part A: Bounded Inference API (<= 1e6 bps) using Z3 Real arithmetic
        for flow in sorted(facility.dataflows, key=lambda f: f.flow_id):
            if flow.mechanism != DataflowMechanism.INFERENCE_API:
                continue
            src_a = asset_map.get(flow.source_asset_id)
            dst_a = asset_map.get(flow.dest_asset_id)
            if not src_a or not dst_a:
                continue
            src_z = zone_map.get(src_a.zone_id)
            dst_z = zone_map.get(dst_a.zone_id)

            exits_weight_zone = (src_a.zone_id in weight_zones) and (dst_a.zone_id not in weight_zones)
            exits_to_untrusted_from_weights = (
                src_a.asset_id in reachable_from_weights
                and dst_z is not None
                and dst_z.tier in UNTRUSTED_ZONE_TIERS
            )
            if not (exits_weight_zone or exits_to_untrusted_from_weights):
                continue

            s = _make_tracked_solver()
            has_cap = z3.Bool(f"inv10_has_cap_{_safe_sym(flow.flow_id)}")
            bw = z3.Real(f"inv10_bw_{_safe_sym(flow.flow_id)}")
            s.assert_and_track(
                has_cap == (flow.bandwidth_capped_bps is not None),
                f"inv10_cap_present_{flow.flow_id}_{flow.bandwidth_capped_bps is not None}",
            )
            s.assert_and_track(has_cap, f"inv10_req_cap_present_{flow.flow_id}")
            if flow.bandwidth_capped_bps is not None:
                s.assert_and_track(
                    bw == z3.RealVal(str(flow.bandwidth_capped_bps)),
                    f"inv10_bw_val_{flow.flow_id}_{flow.bandwidth_capped_bps}",
                )
                s.assert_and_track(
                    bw <= z3.RealVal(str(INFERENCE_API_MAX_BPS)),
                    f"inv10_req_bw_le_1e6_{flow.flow_id}",
                )

            if s.check() == z3.unsat:
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-10",
                        category=InvariantCategory.WEIGHT_EXFIL_CHANNEL,
                        severity="high",
                        violated_entities=sorted({flow.flow_id, flow.source_asset_id, flow.dest_asset_id}),
                        attack_path=[flow.source_asset_id, flow.flow_id, flow.dest_asset_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Inference API flow {flow.flow_id} ({flow.source_asset_id} -> {flow.dest_asset_id}) "
                            f"lacks a <=1e6 bps cap (bandwidth_capped_bps={flow.bandwidth_capped_bps})."
                        ),
                    )
                )

        # Part B: AI-Sandbox confinement — no unscreened write path reaching corporate_lan / public_internet
        sandbox_sources = sorted(
            a.asset_id
            for a in facility.assets
            if a.asset_type == AssetType.AI_RESEARCH_SANDBOX
            or (a.zone_id in zone_map and zone_map[a.zone_id].tier == ZoneTier.CONFINED_AI_SANDBOX)
        )
        untrusted_sinks = sorted(
            a.asset_id
            for a in facility.assets
            if a.zone_id in zone_map and zone_map[a.zone_id].tier in UNTRUSTED_ZONE_TIERS
        )
        if sandbox_sources and untrusted_sinks:
            s = _make_tracked_solver()
            reach = {a.asset_id: z3.Bool(f"inv10_sbx_{_safe_sym(a.asset_id)}") for a in facility.assets}
            for src in sandbox_sources:
                s.assert_and_track(reach[src], f"inv10_sandbox_src_{src}")
            for u, v, flow, dtag in edges:
                # Only unscreened edges propagate unscreened sandbox exfiltration
                if not flow.screened_by_guard:
                    s.assert_and_track(
                        z3.Implies(reach[u], reach[v]),
                        f"inv10_unscreened_edge_{flow.flow_id}_{dtag}",
                    )
            for sink in untrusted_sinks:
                s.assert_and_track(z3.Not(reach[sink]), f"inv10_forbid_sandbox_egress_{sink}")

            if s.check() == z3.unsat:
                path = shortest_witness_path(
                    graph,
                    sandbox_sources,
                    untrusted_sinks,
                    edge_predicate=lambda u, v, d: not d.get("screened_by_guard", False),
                )
                path_flows = [path[i] for i in range(1, len(path), 2)]
                entities = sorted(set(path_flows) | ({path[0], path[-1]} if len(path) >= 2 else set(sandbox_sources)))
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-10",
                        category=InvariantCategory.WEIGHT_EXFIL_CHANNEL,
                        severity="high",
                        violated_entities=entities,
                        attack_path=path,
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"AI research sandbox has an unscreened write path reaching an untrusted network: "
                            f"{' -> '.join(path)}."
                        ),
                    )
                )

        return violations

    # ------------------------------------------------------------------
    # INV-11: Canonical SL5 & RAND Catalog Membership
    # ------------------------------------------------------------------

    def _check_inv11_catalog_membership(self, facility: FacilityIR) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        implemented_set = set(facility.implemented_controls)

        # Check implemented_controls membership in canonical SL5 60-control catalog
        for cid in sorted(implemented_set):
            if cid not in self.canonical_sl5_ids:
                s = _make_tracked_solver()
                in_cat = z3.Bool(f"inv11_impl_{_safe_sym(cid)}")
                s.assert_and_track(in_cat == False, f"inv11_not_in_sl5_catalog_{cid}")
                s.assert_and_track(in_cat, f"inv11_req_sl5_catalog_{cid}")
                s.check()
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-11",
                        category=InvariantCategory.CONTROL_CLAIM_VALIDITY,
                        severity="high",
                        violated_entities=[cid],
                        attack_path=[],
                        cutset_k=None,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Implemented control '{cid}' is not a canonical SL5 v0.1.4 catalog control."
                        ),
                    )
                )

        # Check every ControlClaim
        for claim in sorted(facility.control_claims, key=lambda c: c.claim_id):
            s = _make_tracked_solver()
            c_in_cat = z3.Bool("inv11_ctrl_in_cat")
            v_in_cat = z3.Bool("inv11_vec_in_cat")
            c_is_impl = z3.Bool("inv11_ctrl_impl")

            ctrl_valid = claim.control_id in self.canonical_sl5_ids
            vec_valid = claim.target_vector_id in self.canonical_rand_ids
            ctrl_impl = claim.control_id in implemented_set
            invalid_assumed = sorted(a for a in claim.assumed_controls if a not in self.canonical_sl5_ids)

            s.assert_and_track(c_in_cat == ctrl_valid, f"inv11_ctrl_catalog_{claim.claim_id}_{claim.control_id}_{ctrl_valid}")
            s.assert_and_track(v_in_cat == vec_valid, f"inv11_vec_catalog_{claim.claim_id}_{claim.target_vector_id}_{vec_valid}")
            s.assert_and_track(c_is_impl == ctrl_impl, f"inv11_ctrl_implemented_{claim.claim_id}_{claim.control_id}_{ctrl_impl}")
            s.assert_and_track(c_in_cat, f"inv11_req_valid_ctrl_{claim.claim_id}")
            s.assert_and_track(v_in_cat, f"inv11_req_valid_vec_{claim.claim_id}")
            s.assert_and_track(c_is_impl, f"inv11_req_ctrl_implemented_{claim.claim_id}")

            for bad_a in invalid_assumed:
                av = z3.Bool(f"inv11_assumed_{_safe_sym(bad_a)}")
                s.assert_and_track(av == False, f"inv11_invalid_assumed_{claim.claim_id}_{bad_a}")
                s.assert_and_track(av, f"inv11_req_valid_assumed_{claim.claim_id}_{bad_a}")

            if s.check() == z3.unsat:
                reasons: list[str] = []
                entities = {claim.claim_id}
                if not ctrl_valid:
                    reasons.append(f"control '{claim.control_id}' not in SL5 60-control catalog")
                    entities.add(claim.control_id)
                elif not ctrl_impl:
                    reasons.append(f"claimed control '{claim.control_id}' missing from implemented_controls")
                    entities.add(claim.control_id)
                if not vec_valid:
                    reasons.append(f"vector '{claim.target_vector_id}' not in RAND MWAV-01..MWAV-38")
                    entities.add(claim.target_vector_id)
                if invalid_assumed:
                    reasons.append(f"non-catalog assumed controls {invalid_assumed}")
                    entities.update(invalid_assumed)
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-11",
                        category=InvariantCategory.CONTROL_CLAIM_VALIDITY,
                        severity="high",
                        violated_entities=sorted(entities),
                        attack_path=[],
                        cutset_k=None,
                        unsat_core=_extract_core(s),
                        explanation=f"ControlClaim {claim.claim_id} fails catalog membership: {'; '.join(reasons)}.",
                    )
                )

        return violations

    # ------------------------------------------------------------------
    # INV-12: Control-to-Vector Domain Alignment (Anti-Slop)
    # ------------------------------------------------------------------

    def _check_inv12_domain_alignment(self, facility: FacilityIR) -> list[WitnessViolation]:
        if not self.valid_control_vector_edges:
            return []

        violations: list[WitnessViolation] = []
        for claim in sorted(facility.control_claims, key=lambda c: c.claim_id):
            # Guard: non-catalog IDs are already caught cleanly by INV-11
            if (
                claim.control_id not in self.canonical_sl5_ids
                or claim.target_vector_id not in self.canonical_rand_ids
            ):
                continue

            edge_valid = (claim.control_id, claim.target_vector_id) in self.valid_control_vector_edges
            s = _make_tracked_solver()
            aligned = z3.Bool(f"inv12_aligned_{_safe_sym(claim.claim_id)}")
            s.assert_and_track(
                aligned == edge_valid,
                f"inv12_matrix_edge_{claim.control_id}_{claim.target_vector_id}_{edge_valid}",
            )
            s.assert_and_track(aligned, f"inv12_req_domain_alignment_{claim.claim_id}")

            if s.check() == z3.unsat:
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-12",
                        category=InvariantCategory.CONTROL_CLAIM_VALIDITY,
                        severity="high",
                        violated_entities=sorted({claim.claim_id, claim.control_id, claim.target_vector_id}),
                        attack_path=[],
                        cutset_k=None,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"ControlClaim {claim.claim_id} asserts '{claim.control_id}' mitigates "
                            f"'{claim.target_vector_id}', which is NOT a valid edge in the verified SL5xRAND applicability matrix."
                        ),
                    )
                )

        return violations

    # ------------------------------------------------------------------
    # INV-13: Prerequisite & Trust-Assumption Completeness + Cycle Detection
    # ------------------------------------------------------------------

    def _check_inv13_prerequisites_and_cycles(self, facility: FacilityIR) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        implemented_set = set(facility.implemented_controls)

        # Part A: Prerequisite & assumed_controls presence in implemented_controls
        for claim in sorted(facility.control_claims, key=lambda c: c.claim_id):
            if claim.control_id not in self.canonical_sl5_ids:
                continue

            formal_prereqs = sorted(self.prereq_map.get(claim.control_id, set()))
            valid_assumed = sorted(a for a in claim.assumed_controls if a in self.canonical_sl5_ids)
            all_needed = sorted(set(formal_prereqs) | set(valid_assumed))
            if not all_needed:
                continue

            s = _make_tracked_solver()
            claimed_var = z3.Bool(f"inv13_claimed_{_safe_sym(claim.claim_id)}")
            s.assert_and_track(claimed_var, f"inv13_claim_{claim.claim_id}_{claim.control_id}")

            missing_prereqs: list[str] = []
            for req in all_needed:
                req_var = z3.Bool(f"inv13_impl_{_safe_sym(req)}")
                present = req in implemented_set
                if not present:
                    missing_prereqs.append(req)
                s.assert_and_track(req_var == present, f"inv13_impl_{req}_{present}")
                s.assert_and_track(
                    z3.Implies(claimed_var, req_var),
                    f"inv13_req_{claim.control_id}_depends_on_{req}",
                )

            if s.check() == z3.unsat:
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-13",
                        category=InvariantCategory.CONTROL_CLAIM_VALIDITY,
                        severity="high",
                        violated_entities=sorted({claim.claim_id, claim.control_id} | set(missing_prereqs)),
                        attack_path=[],
                        cutset_k=None,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"ControlClaim {claim.claim_id} ({claim.control_id}) has unsatisfied "
                            f"prerequisite/assumed controls missing from implemented_controls: {', '.join(missing_prereqs)}."
                        ),
                    )
                )

        # Part B: Circular assumed_controls cycle detection via Z3 strict-order integer ranking
        dep_edges: list[tuple[str, str, str]] = []
        nodes: set[str] = set()
        for claim in sorted(facility.control_claims, key=lambda c: c.claim_id):
            for assumed in sorted(set(claim.assumed_controls)):
                dep_edges.append((claim.claim_id, claim.control_id, assumed))
                nodes.add(claim.control_id)
                nodes.add(assumed)

        if dep_edges:
            s_cyc = _make_tracked_solver()
            rank = {n: z3.Int(f"inv13_rank_{_safe_sym(n)}") for n in sorted(nodes)}
            edge_by_label: dict[str, tuple[str, str, str]] = {}
            for claim_id, src_c, dst_c in dep_edges:
                label = f"inv13_dep_{claim_id}_{src_c}_assumes_{dst_c}"
                edge_by_label[label] = (claim_id, src_c, dst_c)
                s_cyc.assert_and_track(rank[src_c] > rank[dst_c], label)

            if s_cyc.check() == z3.unsat:
                core = _extract_core(s_cyc)
                cyc_claims: set[str] = set()
                cyc_controls: set[str] = set()
                cycle_trace: list[str] = []
                for lbl in core:
                    if lbl in edge_by_label:
                        cid, sc, dc = edge_by_label[lbl]
                        cyc_claims.add(cid)
                        cyc_controls.add(sc)
                        cyc_controls.add(dc)
                        cycle_trace.append(f"{sc}->{dc}")
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-13",
                        category=InvariantCategory.CONTROL_CLAIM_VALIDITY,
                        severity="high",
                        violated_entities=sorted(cyc_claims | cyc_controls),
                        attack_path=sorted(cycle_trace),
                        cutset_k=None,
                        unsat_core=core,
                        explanation=(
                            f"Circular trust assumption cycle detected in ControlClaim assumed_controls: "
                            f"{', '.join(sorted(cycle_trace))}."
                        ),
                    )
                )

        return violations

    # ------------------------------------------------------------------
    # INV-14: Supply-Chain & Firmware Integrity for Enclave Critical Assets
    # ------------------------------------------------------------------

    def _check_inv14_supply_chain_firmware(self, facility: FacilityIR) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        implemented = set(facility.implemented_controls)

        critical_assets = sorted(
            [a for a in facility.assets if a.asset_type in CRITICAL_SUPPLY_ASSET_TYPES],
            key=lambda a: a.asset_id,
        )
        media_stations = sorted(
            [a for a in facility.assets if a.asset_type == AssetType.PHYSICAL_MEDIA_STATION],
            key=lambda a: a.asset_id,
        )

        # Asset-level integrity checks for enclave critical assets
        for asset in critical_assets:
            s = _make_tracked_solver()
            allow = z3.Bool("inv14_allowlist")
            fw = z3.Bool("inv14_firmware")
            prov = z3.Bool("inv14_provenance")
            seal = z3.Bool("inv14_tamper_seal")

            s.assert_and_track(allow == asset.allowlisted_code_only, f"inv14_allowlist_{asset.asset_id}_{asset.allowlisted_code_only}")
            s.assert_and_track(fw == asset.firmware_verified, f"inv14_firmware_{asset.asset_id}_{asset.firmware_verified}")
            s.assert_and_track(prov == asset.supply_chain_provenance_verified, f"inv14_provenance_{asset.asset_id}_{asset.supply_chain_provenance_verified}")
            s.assert_and_track(seal == asset.tamper_evident_sealed, f"inv14_seal_{asset.asset_id}_{asset.tamper_evident_sealed}")

            s.assert_and_track(allow, f"inv14_req_allowlist_{asset.asset_id}")
            s.assert_and_track(fw, f"inv14_req_firmware_{asset.asset_id}")
            s.assert_and_track(prov, f"inv14_req_provenance_{asset.asset_id}")
            s.assert_and_track(seal, f"inv14_req_seal_{asset.asset_id}")

            if s.check() == z3.unsat:
                failed_attrs = [
                    name
                    for name, ok in (
                        ("allowlisted_code_only=False", asset.allowlisted_code_only),
                        ("firmware_verified=False", asset.firmware_verified),
                        ("supply_chain_provenance_verified=False", asset.supply_chain_provenance_verified),
                        ("tamper_evident_sealed=False", asset.tamper_evident_sealed),
                    )
                    if not ok
                ]
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-14",
                        category=InvariantCategory.CROSS_STREAM_DEPENDENCY,
                        severity="critical",
                        violated_entities=[asset.asset_id],
                        attack_path=[asset.asset_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Enclave critical asset {asset.asset_id} ({asset.asset_type.value}) fails "
                            f"supply-chain/firmware integrity: {', '.join(failed_attrs)}."
                        ),
                    )
                )

        # Physical media transfer stations must maintain tamper-evident sealing (SR-10, MUT-F3)
        for station in media_stations:
            s = _make_tracked_solver()
            seal = z3.Bool("inv14_media_seal")
            s.assert_and_track(
                seal == station.tamper_evident_sealed,
                f"inv14_seal_{station.asset_id}_{station.tamper_evident_sealed}",
            )
            s.assert_and_track(seal, f"inv14_req_seal_{station.asset_id}")
            if s.check() == z3.unsat:
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-14",
                        category=InvariantCategory.CROSS_STREAM_DEPENDENCY,
                        severity="critical",
                        violated_entities=[station.asset_id],
                        attack_path=[station.asset_id],
                        cutset_k=0,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Physical media station {station.asset_id} has broken tamper-evident seal "
                            f"(tamper_evident_sealed=False, violating SR-10)."
                        ),
                    )
                )

        # Facility-level backing controls for INV-14 whenever critical enclave assets exist
        if critical_assets or media_stations:
            s_ctrl = _make_tracked_solver()
            missing_ctrls: list[str] = []
            for cid in INV14_REQUIRED_CONTROLS:
                cv = z3.Bool(f"inv14_ctrl_{_safe_sym(cid)}")
                present = cid in implemented
                if not present:
                    missing_ctrls.append(cid)
                s_ctrl.assert_and_track(cv == present, f"inv14_impl_{cid}_{present}")
                s_ctrl.assert_and_track(cv, f"inv14_req_ctrl_{cid}")
            if s_ctrl.check() == z3.unsat:
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-14",
                        category=InvariantCategory.CROSS_STREAM_DEPENDENCY,
                        severity="critical",
                        violated_entities=sorted(missing_ctrls),
                        attack_path=[],
                        cutset_k=0,
                        unsat_core=_extract_core(s_ctrl),
                        explanation=(
                            f"Missing required SL5 supply-chain/firmware integrity backing controls: "
                            f"{', '.join(missing_ctrls)}."
                        ),
                    )
                )

        return violations

    # ------------------------------------------------------------------
    # INV-15: Control-Plane & Cross-Domain Guard Personnel Integrity
    # ------------------------------------------------------------------

    def _check_inv15_control_plane_personnel(
        self,
        facility: FacilityIR,
        asset_map: dict[str, Asset],
    ) -> list[WitnessViolation]:
        violations: list[WitnessViolation] = []
        cp_assets = {
            a.asset_id: a for a in facility.assets if a.asset_type in CONTROL_PLANE_ASSET_TYPES
        }
        cp_zone_to_assets: dict[str, set[str]] = defaultdict(set)
        for aid, asset in cp_assets.items():
            cp_zone_to_assets[asset.zone_id].add(aid)

        for actor in sorted(facility.actors, key=lambda a: a.actor_id):
            priv_hits = sorted(set(actor.privileges) & CONTROL_PLANE_PRIVILEGES)
            if not priv_hits:
                continue

            touched_cp: set[str] = {aid for aid in actor.accessible_assets if aid in cp_assets}
            if not touched_cp:
                for zid in actor.accessible_zones:
                    touched_cp.update(cp_zone_to_assets.get(zid, set()))
            if not touched_cp:
                continue

            s = _make_tracked_solver()
            senl_ok = z3.Bool("inv15_senl4")
            vetted = z3.Bool("inv15_vetted")
            active = z3.Bool("inv15_active")
            not_overdue = z3.Bool("inv15_not_overdue")

            s.assert_and_track(
                senl_ok == (senl_rank(actor.senl_tier) >= 4),
                f"inv15_senl_{actor.actor_id}_{actor.senl_tier.value}",
            )
            s.assert_and_track(
                vetted == actor.vetted_continuously,
                f"inv15_vetted_{actor.actor_id}_{actor.vetted_continuously}",
            )
            s.assert_and_track(
                active == actor.account_active,
                f"inv15_active_{actor.actor_id}_{actor.account_active}",
            )
            s.assert_and_track(
                not_overdue == (not actor.revocation_overdue),
                f"inv15_revocation_overdue_{actor.actor_id}_{actor.revocation_overdue}",
            )

            s.assert_and_track(senl_ok, f"inv15_req_senl4_{actor.actor_id}")
            s.assert_and_track(vetted, f"inv15_req_vetted_{actor.actor_id}")
            s.assert_and_track(active, f"inv15_req_active_{actor.actor_id}")
            s.assert_and_track(not_overdue, f"inv15_req_not_overdue_{actor.actor_id}")

            if s.check() == z3.unsat:
                failed = [
                    msg
                    for msg, ok in (
                        (f"senl_tier={actor.senl_tier.value} < SenL-4", senl_rank(actor.senl_tier) >= 4),
                        ("vetted_continuously=False", actor.vetted_continuously),
                        ("account_active=False", actor.account_active),
                        ("revocation_overdue=True", not actor.revocation_overdue),
                    )
                    if not ok
                ]
                violations.append(
                    WitnessViolation(
                        invariant_id="INV-15",
                        category=InvariantCategory.CROSS_STREAM_DEPENDENCY,
                        severity="critical",
                        violated_entities=sorted({actor.actor_id} | touched_cp),
                        attack_path=[actor.actor_id, sorted(touched_cp)[0]],
                        cutset_k=1,
                        unsat_core=_extract_core(s),
                        explanation=(
                            f"Control-plane operator {actor.actor_id} holding {priv_hits} on "
                            f"{sorted(touched_cp)} fails personnel integrity: {', '.join(failed)}."
                        ),
                    )
                )

        return violations

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _actor_scif_zones(
        actor: Any,
        zone_map: dict[str, Zone],
        asset_map: dict[str, Asset],
    ) -> set[str]:
        scif_zones: set[str] = set()
        for zid in actor.accessible_zones:
            if zid in zone_map and zone_map[zid].tier in HIGH_TRUST_SCIF_TIERS:
                scif_zones.add(zid)
        for aid in actor.accessible_assets:
            asset = asset_map.get(aid)
            if asset and asset.zone_id in zone_map and zone_map[asset.zone_id].tier in HIGH_TRUST_SCIF_TIERS:
                scif_zones.add(asset.zone_id)
        return scif_zones


def verify_facility(
    facility: FacilityIR,
    sl5_controls: Optional[list[SL5Control]] = None,
    rand_vectors: Optional[list[RANDVector]] = None,
    gt_mapping: Optional[list[ControlVectorMappingEdge]] = None,
    data_dir: Optional[Path] = None,
) -> VerificationCertificate:
    """Functional convenience wrapper returning a proof-carrying VerificationCertificate."""
    return Z3FacilityVerifier(
        sl5_controls=sl5_controls,
        rand_vectors=rand_vectors,
        gt_mapping=gt_mapping,
        data_dir=data_dir,
    ).verify(facility)
