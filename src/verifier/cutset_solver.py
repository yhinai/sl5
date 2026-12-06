"""NetworkX + Z3 Whole-Facility Graph & k-Adversary Cutset Analyzer.

Computes deterministic whole-facility attack paths, k-adversary / k-insider
collusion cutsets (k in {0, 1, 2}) across all 5 SL5 security streams
(network, physical, machine, personnel, supply_chain), and leave-one-control-out
criticality rankings for SL5 deployment prioritization.

Zero LLM calls exist anywhere in this module.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import networkx as nx
import z3

from src.data.ir_schema import (
    Asset,
    AssetType,
    ControlVectorMappingEdge,
    Dataflow,
    DataflowDirection,
    DataflowMechanism,
    FacilityIR,
    RANDVector,
    SL5Control,
    SL5Stream,
    Zone,
    ZoneTier,
    ZONE_TRUST_ORDER,
    senl_rank,
)

# ---------------------------------------------------------------------------
# Canonical tier & asset classification sets
# ---------------------------------------------------------------------------

UNTRUSTED_ZONE_TIERS: frozenset[ZoneTier] = frozenset(
    {ZoneTier.PUBLIC_INTERNET, ZoneTier.CORPORATE_LAN}
)

HIGH_TRUST_SCIF_TIERS: frozenset[ZoneTier] = frozenset(
    {ZoneTier.SCIF_WEIGHT_ENCLAVE, ZoneTier.TEMPEST_SHIELDED_RACK}
)

ENCLAVE_OR_SL5_TIERS: frozenset[ZoneTier] = frozenset(
    {
        ZoneTier.SCIF_WEIGHT_ENCLAVE,
        ZoneTier.TEMPEST_SHIELDED_RACK,
        ZoneTier.SL5_NETWORK,
    }
)

EGRESS_CAPABLE_ASSET_TYPES: frozenset[AssetType] = frozenset(
    {
        AssetType.INFERENCE_GATEWAY,
        AssetType.CROSS_DOMAIN_GUARD,
        AssetType.PHYSICAL_MEDIA_STATION,
        AssetType.NETWORK_ROUTER,
        AssetType.DATA_DIODE,
    }
)

# Canonical privilege cutset targets from DESIGN.md INV-07 and INV-08
K1_PRIVILEGE_CUTSETS: dict[str, frozenset[str]] = {
    "single_insider_media_exfil": frozenset({"weight_read", "media_export"}),
    "single_insider_key_weight_egress": frozenset({"weight_read", "key_access"}),
    "single_insider_unsigned_exec": frozenset({"code_sign", "allowlist_admin"}),
}

K2_COLLUSION_PRIVILEGE_SETS: dict[str, frozenset[str]] = {
    "k2_weight_key_media_exfil": frozenset({"weight_read", "key_access", "media_export"}),
    "k2_dcim_physical_weight_bypass": frozenset(
        {"dcim_control", "physical_maintenance", "weight_read"}
    ),
}

# Canonical prerequisites from DESIGN.md Section 4 (INV-13)
CANONICAL_CONTROL_PREREQUISITES: dict[str, tuple[str, ...]] = {
    "SC-28(3)": ("SC-12", "SC-13"),
    "AC-4(9)": ("AC-4", "PS-6"),
    "CM-7(5)": ("SI-7(15)",),
    "PE-19(1)": ("PE-19",),
    "SR-9(1)": ("SR-9",),
    "AC-2(13)": ("AC-2",),
    "AC-3(2)": ("AC-3",),
    "AC-4(15)": ("AC-4",),
    "PE-2(3)": ("PE-2",),
    "PE-3(8)": ("PE-3",),
    "SC-7(10)": ("SC-7",),
    "SC-7(21)": ("SC-7",),
    "SC-8(1)": ("SC-8",),
    "SC-8(5)": ("SC-8",),
    "SC-15(3)": ("SC-15",),
    "SI-3(10)": ("SI-3",),
    "SI-7(9)": ("SI-7",),
    "SI-7(10)": ("SI-7",),
    "SI-7(15)": ("SI-7",),
    "SR-3(1)": ("SR-3",),
    "SR-3(3)": ("SR-3",),
    "SR-5(2)": ("SR-5",),
}


@dataclass(frozen=True)
class CutsetResult:
    """Deterministic k in {0, 1, 2} resilience & cutset analysis output."""

    facility_id: str
    k0_exposed_vectors: list[str] = field(default_factory=list)
    k1_cutsets: list[dict[str, Any]] = field(default_factory=list)
    k2_cutsets: list[dict[str, Any]] = field(default_factory=list)
    k1_control_single_points: list[dict[str, Any]] = field(default_factory=list)
    k2_cross_stream_cutsets: list[dict[str, Any]] = field(default_factory=list)
    verified_control_vector_coverage: float = 0.0
    per_vector_covering_controls: dict[str, list[str]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Facility Graph Construction (NetworkX)
# ---------------------------------------------------------------------------


def build_facility_graph(facility: FacilityIR) -> nx.MultiDiGraph:
    """Build a directed multi-graph of facility assets and dataflows.

    Bidirectional dataflows expand into BOTH directed edges (u -> v and v -> u)
    so reachability checks never miss reverse traversal along bidirectional links.
    """
    graph = nx.MultiDiGraph()
    zone_map: dict[str, Zone] = {z.zone_id: z for z in facility.zones}

    for asset in sorted(facility.assets, key=lambda a: a.asset_id):
        zone = zone_map.get(asset.zone_id)
        graph.add_node(
            asset.asset_id,
            asset=asset,
            zone=zone,
            zone_id=asset.zone_id,
            zone_tier=zone.tier if zone is not None else None,
            asset_type=asset.asset_type,
            holds_model_weights=asset.holds_model_weights,
            holds_crypto_keys=asset.holds_crypto_keys,
        )

    for flow in sorted(facility.dataflows, key=lambda f: f.flow_id):
        if flow.source_asset_id not in graph or flow.dest_asset_id not in graph:
            continue
        edge_attrs = {
            "flow_id": flow.flow_id,
            "flow": flow,
            "mechanism": flow.mechanism,
            "direction": flow.direction,
            "encrypted_in_transit": flow.encrypted_in_transit,
            "screened_by_guard": flow.screened_by_guard,
            "bandwidth_capped_bps": flow.bandwidth_capped_bps,
            "dual_auth_required": flow.dual_auth_required,
            "carries_weights_or_secrets": flow.carries_weights_or_secrets,
            "crosses_scif_boundary": flow.crosses_scif_boundary,
        }
        graph.add_edge(flow.source_asset_id, flow.dest_asset_id, key=f"{flow.flow_id}:fwd", **edge_attrs)
        if flow.direction == DataflowDirection.BIDIRECTIONAL:
            graph.add_edge(flow.dest_asset_id, flow.source_asset_id, key=f"{flow.flow_id}:rev", **edge_attrs)

    return graph


def directed_flow_edges(facility: FacilityIR) -> list[tuple[str, str, Dataflow, str]]:
    """Return deterministically ordered directed edges (src, dst, flow, dir_tag)."""
    asset_ids = {a.asset_id for a in facility.assets}
    edges: list[tuple[str, str, Dataflow, str]] = []
    for flow in sorted(facility.dataflows, key=lambda f: f.flow_id):
        if flow.source_asset_id not in asset_ids or flow.dest_asset_id not in asset_ids:
            continue
        edges.append((flow.source_asset_id, flow.dest_asset_id, flow, "fwd"))
        if flow.direction == DataflowDirection.BIDIRECTIONAL:
            edges.append((flow.dest_asset_id, flow.source_asset_id, flow, "rev"))
    return edges


def zone_ancestry(zone_id: str, zone_map: dict[str, Zone]) -> list[Zone]:
    """Return [zone, parent, ...] safely terminating on cycles or missing parents."""
    chain: list[Zone] = []
    seen: set[str] = set()
    cur: Optional[str] = zone_id
    while cur and cur not in seen and cur in zone_map:
        seen.add(cur)
        z = zone_map[cur]
        chain.append(z)
        cur = z.parent_zone_id
    return chain


def zone_is_in_scif_tier(zone_id: str, zone_map: dict[str, Zone]) -> bool:
    """True if zone or any ancestor zone is a SCIF/TEMPEST tier."""
    for z in zone_ancestry(zone_id, zone_map):
        if z.tier in HIGH_TRUST_SCIF_TIERS:
            return True
    return False


def shortest_witness_path(
    graph: nx.MultiDiGraph,
    sources: Iterable[str],
    targets: Iterable[str],
    edge_predicate: Optional[Any] = None,
) -> list[str]:
    """Return deterministic shortest node+flow witness path [asset, flow, asset, ...]."""
    src_list = sorted(set(sources))
    tgt_set = set(targets)
    if not src_list or not tgt_set:
        return []

    sub = nx.DiGraph()
    for u in sorted(graph.nodes()):
        sub.add_node(u)
    for u, v, _, data in sorted(
        graph.edges(keys=True, data=True),
        key=lambda e: (e[0], e[1], e[3].get("flow_id", "")),
    ):
        if edge_predicate is not None and not edge_predicate(u, v, data):
            continue
        if not sub.has_edge(u, v):
            sub.add_edge(u, v, flow_id=data["flow_id"])

    best_nodes: Optional[list[str]] = None
    for s in src_list:
        if s not in sub:
            continue
        if s in tgt_set:
            return [s]
        lengths, paths = nx.single_source_dijkstra(sub, s)
        for t in sorted(tgt_set):
            if t in paths:
                cand = paths[t]
                if best_nodes is None or (len(cand), cand) < (len(best_nodes), best_nodes):
                    best_nodes = cand

    if not best_nodes:
        return []

    trace: list[str] = [best_nodes[0]]
    for u, v in zip(best_nodes, best_nodes[1:]):
        flow_id = sub[u][v]["flow_id"]
        trace.append(flow_id)
        trace.append(v)
    return trace


# ---------------------------------------------------------------------------
# CutsetAnalyzer: k in {0, 1, 2} Actor, Control, & Cross-Stream Cutsets
# ---------------------------------------------------------------------------


class CutsetAnalyzer:
    """NetworkX + Z3 resilience analyzer across all 5 SL5 security streams."""

    def __init__(
        self,
        sl5_controls: Optional[list[SL5Control]] = None,
        rand_vectors: Optional[list[RANDVector]] = None,
        gt_mapping: Optional[list[ControlVectorMappingEdge]] = None,
    ) -> None:
        self.sl5_controls: dict[str, SL5Control] = {
            c.control_id: c for c in (sl5_controls or [])
        }
        self.rand_vectors: dict[str, RANDVector] = {
            v.vector_id: v for v in (rand_vectors or [])
        }
        self.gt_mapping: list[ControlVectorMappingEdge] = list(gt_mapping or [])

        # Build vector -> effective covering controls index
        self._vector_to_edges: dict[str, list[ControlVectorMappingEdge]] = defaultdict(list)
        self._control_to_vectors: dict[str, set[str]] = defaultdict(set)
        for edge in self.gt_mapping:
            if edge.effectiveness != "none":
                self._vector_to_edges[edge.vector_id].append(edge)
                self._control_to_vectors[edge.control_id].add(edge.vector_id)

        # Build merged prerequisite map (catalog + canonical)
        self._prereqs: dict[str, set[str]] = defaultdict(set)
        for cid, reqs in CANONICAL_CONTROL_PREREQUISITES.items():
            self._prereqs[cid].update(reqs)
        for cid, ctrl in self.sl5_controls.items():
            self._prereqs[cid].update(ctrl.prerequisite_controls)

    def _effective_implemented_controls(self, implemented: set[str]) -> set[str]:
        """Return controls whose formal prerequisites are transitively satisfied."""
        # Fixed-point pruning: a control is formally active iff all prerequisites are active.
        active = set(implemented)
        changed = True
        while changed:
            changed = False
            for cid in list(active):
                reqs = self._prereqs.get(cid, set())
                if any(req not in active for req in reqs):
                    active.remove(cid)
                    changed = True
        return active

    def _actor_has_egress_asset(
        self,
        actor: Any,
        facility: FacilityIR,
        zone_map: dict[str, Zone],
        asset_map: dict[str, Asset],
    ) -> bool:
        """Check whether actor has access to any egress-capable asset."""
        egress_asset_ids: set[str] = set()
        for asset in facility.assets:
            if asset.asset_type in EGRESS_CAPABLE_ASSET_TYPES:
                egress_asset_ids.add(asset.asset_id)
        for src, dst, flow, _ in directed_flow_edges(facility):
            src_z = zone_map.get(asset_map[src].zone_id)
            dst_z = zone_map.get(asset_map[dst].zone_id)
            if src_z and dst_z and src_z.tier in HIGH_TRUST_SCIF_TIERS and dst_z.tier not in HIGH_TRUST_SCIF_TIERS:
                egress_asset_ids.add(src)
                egress_asset_ids.add(dst)

        if any(aid in egress_asset_ids for aid in actor.accessible_assets):
            return True
        accessible_zones = set(actor.accessible_zones)
        for aid in egress_asset_ids:
            asset = asset_map.get(aid)
            if asset and asset.zone_id in accessible_zones:
                return True
        return False

    def find_k1_actor_cutsets(self, facility: FacilityIR) -> list[dict[str, Any]]:
        """Use Z3 Boolean satisfiability to identify all k=1 single-insider cutsets."""
        zone_map = {z.zone_id: z for z in facility.zones}
        asset_map = {a.asset_id: a for a in facility.assets}
        implemented = set(facility.implemented_controls)

        media_export_flows = [
            f
            for f in facility.dataflows
            if f.mechanism == DataflowMechanism.ENCRYPTED_PHYSICAL_MEDIA
            or (
                f.source_asset_id in asset_map
                and asset_map[f.source_asset_id].asset_type == AssetType.PHYSICAL_MEDIA_STATION
            )
            or (
                f.dest_asset_id in asset_map
                and asset_map[f.dest_asset_id].asset_type == AssetType.PHYSICAL_MEDIA_STATION
            )
        ]
        all_exports_dual_auth = (
            bool(media_export_flows) and all(f.dual_auth_required for f in media_export_flows)
        )

        cutsets: list[dict[str, Any]] = []
        for actor in sorted(facility.actors, key=lambda a: a.actor_id):
            privs = set(actor.privileges)
            # Stale overdue revocation account (AC-2(13))
            if actor.revocation_overdue and (
                actor.account_active
                or bool(actor.accessible_zones)
                or bool(actor.accessible_assets)
                or bool(actor.privileges)
            ):
                cutsets.append(
                    {
                        "cutset_type": "stale_account_revocation_overdue",
                        "k": 1,
                        "actors": [actor.actor_id],
                        "privileges": sorted(privs),
                        "streams": [SL5Stream.PERSONNEL.value, SL5Stream.MACHINE.value],
                        "mitigated": False,
                        "reason": (
                            f"Actor {actor.actor_id} ({actor.role}) has revocation_overdue=True "
                            f"violating AC-2(13) timely revocation."
                        ),
                    }
                )

            if not actor.account_active:
                continue

            # Z3 check for each k=1 privilege cutset pattern
            s = z3.Solver()
            has_wr = z3.Bool("has_weight_read")
            has_me = z3.Bool("has_media_export")
            has_ka = z3.Bool("has_key_access")
            has_egress = z3.Bool("has_egress_asset")
            has_cs = z3.Bool("has_code_sign")
            has_aa = z3.Bool("has_allowlist_admin")
            dual_auth_ok = z3.Bool("dual_auth_exports_ok")

            egress_flag = self._actor_has_egress_asset(actor, facility, zone_map, asset_map)
            s.add(
                has_wr == ("weight_read" in privs),
                has_me == ("media_export" in privs),
                has_ka == ("key_access" in privs),
                has_egress == egress_flag,
                has_cs == ("code_sign" in privs),
                has_aa == ("allowlist_admin" in privs),
                dual_auth_ok == (all_exports_dual_auth and ("AC-3(2)" in implemented)),
            )

            # (a) {weight_read, media_export} without dual_auth_required on export flows
            s.push()
            s.add(z3.And(has_wr, has_me, z3.Not(dual_auth_ok)))
            if s.check() == z3.sat:
                unprotected_export_flows = sorted(
                    f.flow_id for f in media_export_flows if not f.dual_auth_required
                )
                cutsets.append(
                    {
                        "cutset_type": "single_insider_media_exfil",
                        "k": 1,
                        "actors": [actor.actor_id],
                        "flows": unprotected_export_flows,
                        "privileges": sorted(privs & {"weight_read", "media_export"}),
                        "streams": [SL5Stream.PERSONNEL.value, SL5Stream.PHYSICAL.value, SL5Stream.MACHINE.value],
                        "mitigated": False,
                        "reason": (
                            f"Single actor {actor.actor_id} holds weight_read + media_export "
                            f"without enforced AC-3(2) dual authorization on export flow(s) "
                            f"{unprotected_export_flows or ['(none)']}."
                        ),
                    }
                )
            s.pop()

            # (b) {weight_read, key_access} + egress-capable asset access
            s.push()
            s.add(z3.And(has_wr, has_ka, has_egress))
            if s.check() == z3.sat:
                cutsets.append(
                    {
                        "cutset_type": "single_insider_key_weight_egress",
                        "k": 1,
                        "actors": [actor.actor_id],
                        "privileges": sorted(privs & {"weight_read", "key_access"}),
                        "streams": [SL5Stream.PERSONNEL.value, SL5Stream.MACHINE.value, SL5Stream.NETWORK.value],
                        "mitigated": False,
                        "reason": (
                            f"Single actor {actor.actor_id} holds weight_read + key_access "
                            f"alongside access to an egress-capable asset."
                        ),
                    }
                )
            s.pop()

            # (c) {code_sign, allowlist_admin} enabling unsigned enclave execution
            s.push()
            s.add(z3.And(has_cs, has_aa))
            if s.check() == z3.sat:
                cutsets.append(
                    {
                        "cutset_type": "single_insider_unsigned_exec",
                        "k": 1,
                        "actors": [actor.actor_id],
                        "privileges": sorted(privs & {"code_sign", "allowlist_admin"}),
                        "streams": [SL5Stream.PERSONNEL.value, SL5Stream.MACHINE.value],
                        "mitigated": False,
                        "reason": (
                            f"Single actor {actor.actor_id} holds both code_sign and "
                            f"allowlist_admin, bypassing CM-7(5) separation of duties."
                        ),
                    }
                )
            s.pop()

        return cutsets

    def find_k2_actor_cutsets(self, facility: FacilityIR) -> list[dict[str, Any]]:
        """Use Z3 Pseudo-Boolean SAT enumeration to find all minimal k=2 collusion pairs."""
        active_actors = sorted(
            [a for a in facility.actors if a.account_active],
            key=lambda a: a.actor_id,
        )
        n = len(active_actors)
        if n < 2:
            return []

        implemented = set(facility.implemented_controls)
        has_dual_auth_and_pm12 = ("AC-3(2)" in implemented) and ("PM-12" in implemented)

        cutsets: list[dict[str, Any]] = []
        for pattern_name, target_privs in sorted(K2_COLLUSION_PRIVILEGE_SETS.items()):
            s = z3.Solver()
            sel = [z3.Bool(f"actor_{i}") for i in range(n)]
            # Exactly k = 2 distinct actors selected
            s.add(z3.PbEq([(sel[i], 1) for i in range(n)], 2))

            # Every target privilege must be covered by the selected pair
            for priv in sorted(target_privs):
                holders = [sel[i] for i, a in enumerate(active_actors) if priv in a.privileges]
                if not holders:
                    s.add(z3.BoolVal(False))
                else:
                    s.add(z3.Or(holders))

            # Minimal k=2 collusion: each selected actor contributes at least one target privilege
            for i, actor in enumerate(active_actors):
                contrib = set(actor.privileges) & target_privs
                if not contrib:
                    s.add(z3.Not(sel[i]))

            # Enumerate all satisfying pairs deterministically
            found_pairs: list[tuple[int, int]] = []
            while s.check() == z3.sat:
                model = s.model()
                chosen = tuple(i for i in range(n) if z3.is_true(model.evaluate(sel[i], model_completion=True)))
                if len(chosen) != 2:
                    break
                found_pairs.append((chosen[0], chosen[1]))
                s.add(z3.Not(z3.And(sel[chosen[0]], sel[chosen[1]])))

            for i, j in sorted(found_pairs):
                a1, a2 = active_actors[i], active_actors[j]
                # Require genuine collusion where neither actor alone already covers the full set,
                # OR if one does, still track minimal pair if both contribute distinct privileges.
                p1 = set(a1.privileges) & target_privs
                p2 = set(a2.privileges) & target_privs
                if p1 == target_privs or p2 == target_privs:
                    # That's already a k=1 superset unless both hold distinct non-empty parts
                    if not (p1 - p2 and p2 - p1):
                        continue

                both_continuously_vetted = a1.vetted_continuously and a2.vetted_continuously
                mitigated = has_dual_auth_and_pm12 and both_continuously_vetted
                streams = (
                    [SL5Stream.PERSONNEL.value, SL5Stream.PHYSICAL.value, SL5Stream.MACHINE.value]
                    if "dcim_control" in target_privs
                    else [SL5Stream.PERSONNEL.value, SL5Stream.MACHINE.value, SL5Stream.NETWORK.value]
                )
                cutsets.append(
                    {
                        "cutset_type": pattern_name,
                        "k": 2,
                        "actors": [a1.actor_id, a2.actor_id],
                        "roles": [a1.role, a2.role],
                        "combined_privileges": sorted(target_privs),
                        "streams": streams,
                        "mitigated": mitigated,
                        "missing_mitigations": [
                            m
                            for m, ok in (
                                ("AC-3(2)", "AC-3(2)" in implemented),
                                ("PM-12", "PM-12" in implemented),
                                ("continuous_vetting", both_continuously_vetted),
                            )
                            if not ok
                        ],
                    }
                )

        return cutsets

    def analyze(self, facility: FacilityIR) -> CutsetResult:
        """Compute full k in {0, 1, 2} cutset resilience report for a facility."""
        implemented = set(facility.implemented_controls)
        effective_controls = self._effective_implemented_controls(implemented)

        # k=0 vector exposure & coverage
        all_vector_ids = sorted(
            self.rand_vectors.keys()
            if self.rand_vectors
            else {e.vector_id for e in self.gt_mapping}
        )
        per_vector_covering: dict[str, list[str]] = {}
        k0_exposed: list[str] = []
        k1_control_spofs: list[dict[str, Any]] = []
        k2_cross_stream: list[dict[str, Any]] = []

        for vid in all_vector_ids:
            edges = self._vector_to_edges.get(vid, [])
            covering = sorted(
                {
                    e.control_id
                    for e in edges
                    if e.control_id in effective_controls
                    and all(a in effective_controls for a in e.required_assumptions)
                }
            )
            per_vector_covering[vid] = covering
            if len(covering) == 0:
                k0_exposed.append(vid)
            elif len(covering) == 1:
                cid = covering[0]
                stream = (
                    self.sl5_controls[cid].primary_stream.value
                    if cid in self.sl5_controls
                    else "unknown"
                )
                k1_control_spofs.append(
                    {
                        "vector_id": vid,
                        "k": 1,
                        "single_point_control": cid,
                        "stream": stream,
                    }
                )
            elif len(covering) == 2:
                c1, c2 = covering[0], covering[1]
                s1 = self.sl5_controls[c1].primary_stream.value if c1 in self.sl5_controls else "unknown"
                s2 = self.sl5_controls[c2].primary_stream.value if c2 in self.sl5_controls else "unknown"
                k2_cross_stream.append(
                    {
                        "vector_id": vid,
                        "k": 2,
                        "controls": [c1, c2],
                        "streams": sorted({s1, s2}),
                        "is_cross_stream": s1 != s2,
                    }
                )

        coverage = (
            (len(all_vector_ids) - len(k0_exposed)) / len(all_vector_ids)
            if all_vector_ids
            else 0.0
        )

        k1_actor_cutsets = self.find_k1_actor_cutsets(facility)
        k2_actor_cutsets = self.find_k2_actor_cutsets(facility)

        return CutsetResult(
            facility_id=facility.facility_id,
            k0_exposed_vectors=k0_exposed,
            k1_cutsets=k1_actor_cutsets,
            k2_cutsets=k2_actor_cutsets,
            k1_control_single_points=k1_control_spofs,
            k2_cross_stream_cutsets=k2_cross_stream,
            verified_control_vector_coverage=round(coverage, 6),
            per_vector_covering_controls=per_vector_covering,
        )

    def compute_control_criticality(
        self,
        implemented_controls: Optional[Iterable[str]] = None,
    ) -> list[dict[str, Any]]:
        """Leave-one-control-out ablation ranking controls by unlocked OC5 vectors & k=1 degradations.

        Used by RQ1 (§5.1) to prioritize SL5's long-lead-time deployment roadmap.
        """
        base_set = set(
            implemented_controls
            if implemented_controls is not None
            else self.sl5_controls.keys()
        )
        base_effective = self._effective_implemented_controls(base_set)
        all_vector_ids = sorted(
            self.rand_vectors.keys()
            if self.rand_vectors
            else {e.vector_id for e in self.gt_mapping}
        )

        def _vector_depths(active: set[str]) -> dict[str, int]:
            depths: dict[str, int] = {}
            for vid in all_vector_ids:
                edges = self._vector_to_edges.get(vid, [])
                covering = {
                    e.control_id
                    for e in edges
                    if e.control_id in active
                    and all(a in active for a in e.required_assumptions)
                }
                depths[vid] = len(covering)
            return depths

        base_depths = _vector_depths(base_effective)
        base_exposed = {vid for vid, d in base_depths.items() if d == 0}
        base_spof = {vid for vid, d in base_depths.items() if d == 1}

        rankings: list[dict[str, Any]] = []
        for cid in sorted(base_set):
            reduced = base_set - {cid}
            reduced_effective = self._effective_implemented_controls(reduced)
            cascaded_controls = sorted(base_effective - reduced_effective - {cid})
            new_depths = _vector_depths(reduced_effective)

            newly_exposed = sorted(
                vid for vid, d in new_depths.items() if d == 0 and vid not in base_exposed
            )
            newly_spof = sorted(
                vid for vid, d in new_depths.items() if d == 1 and vid not in base_spof and vid not in base_exposed
            )
            vectors_weakened = sorted(
                vid for vid in all_vector_ids if new_depths[vid] < base_depths[vid]
            )
            total_depth_loss = sum(base_depths[v] - new_depths[v] for v in all_vector_ids)

            ctrl = self.sl5_controls.get(cid)
            rankings.append(
                {
                    "control_id": cid,
                    "title": ctrl.title if ctrl else cid,
                    "primary_stream": ctrl.primary_stream.value if ctrl else "unknown",
                    "in_rand_sl3": ctrl.in_rand_sl3 if ctrl else False,
                    "long_lead_time": ctrl.long_lead_time if ctrl else False,
                    "newly_exposed_k0_vectors": newly_exposed,
                    "newly_exposed_k0_count": len(newly_exposed),
                    "newly_spof_k1_vectors": newly_spof,
                    "newly_spof_k1_count": len(newly_spof),
                    "vectors_weakened_count": len(vectors_weakened),
                    "total_depth_loss": total_depth_loss,
                    "cascaded_dependent_controls": cascaded_controls,
                    "criticality_score": (
                        10 * len(newly_exposed)
                        + 3 * len(newly_spof)
                        + 2 * len(cascaded_controls)
                        + total_depth_loss
                    ),
                }
            )

        rankings.sort(
            key=lambda r: (
                -r["criticality_score"],
                -r["newly_exposed_k0_count"],
                -r["newly_spof_k1_count"],
                -r["total_depth_loss"],
                r["control_id"],
            )
        )
        return rankings


def analyze_cutsets(
    facility: FacilityIR,
    sl5_controls: Optional[list[SL5Control]] = None,
    rand_vectors: Optional[list[RANDVector]] = None,
    gt_mapping: Optional[list[ControlVectorMappingEdge]] = None,
) -> CutsetResult:
    """Convenience functional entry point for whole-facility cutset analysis."""
    return CutsetAnalyzer(
        sl5_controls=sl5_controls,
        rand_vectors=rand_vectors,
        gt_mapping=gt_mapping,
    ).analyze(facility)


def compute_control_criticality(
    sl5_controls: list[SL5Control],
    rand_vectors: list[RANDVector],
    gt_mapping: list[ControlVectorMappingEdge],
    implemented_controls: Optional[Iterable[str]] = None,
) -> list[dict[str, Any]]:
    """Convenience entry point for leave-one-control-out SL5 criticality ranking."""
    return CutsetAnalyzer(
        sl5_controls=sl5_controls,
        rand_vectors=rand_vectors,
        gt_mapping=gt_mapping,
    ).compute_control_criticality(implemented_controls=implemented_controls)
