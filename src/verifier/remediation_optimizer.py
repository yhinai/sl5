"""Z3 Optimize() Weighted MaxSAT SL5 Upgrade & Remediation Synthesizer.

Computes mathematically optimal, minimum-lead-time control upgrade roadmaps
from any starting posture (e.g., RAND SL3 32-control baseline or a non-compliant
FacilityIR such as `benchmark_facility`) to SL5 k in {0, 1, 2} resilience.

Uses real `long_lead_time` metadata from `data/sl5_controls.json` (29 long-lead
physical/hardware/vetting vs. 31 short-lead operational controls), formal
prerequisite DAG closure (separating `deployed` vs. formally `active` controls),
and verified SL5 x RAND mapping edges from `data/gt_sl5_rand_mapping.json`.

Zero LLM calls exist anywhere in this module.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

import z3
from pydantic import BaseModel, ConfigDict, Field

from src.data.ir_schema import (
    ControlVectorMappingEdge,
    FacilityIR,
    INVARIANT_REGISTRY,
    RANDVector,
    SL5Control,
)
from src.verifier.z3_verifier import Z3FacilityVerifier


class PhaseUpgradePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase_name: str
    target_depth: int
    effectiveness_mode: Literal["all", "primary"] = "all"
    allow_long_lead: bool
    optimal: bool
    solver_time_ms: float
    starting_control_count: int
    final_control_count: int
    added_controls: list[str] = Field(default_factory=list)
    added_short_lead_controls: list[str] = Field(default_factory=list)
    added_long_lead_controls: list[str] = Field(default_factory=list)
    added_by_stream: dict[str, list[str]] = Field(default_factory=dict)
    total_weighted_lead_cost: int = 0
    total_vectors: int = 38
    vectors_covered_before: int = 0
    vectors_covered_after: int = 0
    k0_exposed_before: list[str] = Field(default_factory=list)
    k0_exposed_after: list[str] = Field(default_factory=list)
    k1_spof_before: list[str] = Field(default_factory=list)
    k1_spof_after: list[str] = Field(default_factory=list)
    k2_cutset_vectors_before: list[str] = Field(default_factory=list)
    k2_cutset_vectors_after: list[str] = Field(default_factory=list)
    structural_residual_vectors: list[str] = Field(default_factory=list)


class SL5RemediationRoadmap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_name: str
    baseline_control_count: int
    baseline_controls: list[str]
    short_lead_weight: int
    long_lead_weight: int
    phase1_quick_wins_short_lead_only: PhaseUpgradePlan
    phase2_min_k0_closure: PhaseUpgradePlan
    phase2_min_k1_closure: PhaseUpgradePlan
    phase2_min_k2_closure: PhaseUpgradePlan
    phase2_primary_oc5_k1_closure: PhaseUpgradePlan
    phase2_primary_oc5_k2_closure: PhaseUpgradePlan
    facility_structural_actions: list[dict[str, Any]] = Field(default_factory=list)
    total_solver_time_ms: float = 0.0


class RemediationOptimizer:
    """Weighted MaxSAT optimizer over SL5 v0.1.4 controls & RAND 38 MWAVs."""

    def __init__(
        self,
        sl5_controls: Optional[list[SL5Control]] = None,
        rand_vectors: Optional[list[RANDVector]] = None,
        gt_mapping: Optional[list[ControlVectorMappingEdge]] = None,
        data_dir: Optional[Path] = None,
    ) -> None:
        self.verifier = Z3FacilityVerifier(
            sl5_controls=sl5_controls,
            rand_vectors=rand_vectors,
            gt_mapping=gt_mapping,
            data_dir=data_dir,
        )
        self.controls: dict[str, SL5Control] = self.verifier.sl5_controls
        self.vectors: dict[str, RANDVector] = self.verifier.rand_vectors
        self.gt_mapping: list[ControlVectorMappingEdge] = self.verifier.gt_mapping
        self.prereq_map: dict[str, set[str]] = self.verifier.prereq_map

        # Index effective edges per vector and per (control, vector) for both all & primary modes
        self._vec_ctrl_edges: dict[str, dict[str, dict[str, list[ControlVectorMappingEdge]]]] = {
            "all": defaultdict(lambda: defaultdict(list)),
            "primary": defaultdict(lambda: defaultdict(list)),
        }
        for edge in self.gt_mapping:
            if edge.effectiveness != "none" and edge.control_id in self.controls:
                self._vec_ctrl_edges["all"][edge.vector_id][edge.control_id].append(edge)
                if edge.effectiveness == "primary":
                    self._vec_ctrl_edges["primary"][edge.vector_id][edge.control_id].append(edge)

        self._all_control_ids: list[str] = sorted(self.controls.keys())
        self._all_vector_ids: list[str] = sorted(
            self.vectors.keys() if self.vectors else self._vec_ctrl_edges["all"].keys()
        )
        self._max_possible_depth: dict[str, dict[str, int]] = {
            mode: self._compute_depths(set(self._all_control_ids), mode=mode)
            for mode in ("all", "primary")
        }
        self._structural_residual: dict[str, list[str]] = {
            mode: sorted(vid for vid, d in self._max_possible_depth[mode].items() if d == 0)
            for mode in ("all", "primary")
        }

    def _effective_controls(self, ctrl_set: set[str]) -> set[str]:
        active = set(ctrl_set) & set(self.controls.keys())
        changed = True
        while changed:
            changed = False
            for cid in list(active):
                if any(req not in active for req in self.prereq_map.get(cid, set())):
                    active.remove(cid)
                    changed = True
        return active

    def _compute_depths(
        self,
        ctrl_set: set[str],
        mode: Literal["all", "primary"] = "all",
    ) -> dict[str, int]:
        active = self._effective_controls(ctrl_set)
        depths: dict[str, int] = {}
        idx = self._vec_ctrl_edges[mode]
        for vid in self._all_vector_ids:
            covering = 0
            for cid, edges in idx.get(vid, {}).items():
                if cid not in active:
                    continue
                if any(all(a in active for a in e.required_assumptions) for e in edges):
                    covering += 1
            depths[vid] = covering
        return depths

    def _build_base_optimize(
        self,
        current_set: set[str],
        allow_long_lead: bool,
        required_controls: set[str],
        mode: Literal["all", "primary"] = "all",
    ) -> tuple[z3.Optimize, dict[str, z3.BoolRef], dict[str, z3.BoolRef], dict[str, z3.ArithRef]]:
        """Encode deployed[c] vs. formally active[c] (prerequisite-closed) in Z3 Optimize."""
        opt = z3.Optimize()
        deployed: dict[str, z3.BoolRef] = {
            cid: z3.Bool(f"dep_{cid.replace('-', '_').replace('(', '_').replace(')', '')}")
            for cid in self._all_control_ids
        }
        active: dict[str, z3.BoolRef] = {
            cid: z3.Bool(f"act_{cid.replace('-', '_').replace('(', '_').replace(')', '')}")
            for cid in self._all_control_ids
        }

        for cid in self._all_control_ids:
            if cid in current_set or cid in required_controls:
                opt.add(deployed[cid])
            elif not allow_long_lead and self.controls[cid].long_lead_time:
                opt.add(z3.Not(deployed[cid]))
            # Mandatory required controls must also be formally active when feasible
            if cid in required_controls and (allow_long_lead or not self.controls[cid].long_lead_time):
                opt.add(active[cid])

        # Exact acyclic prerequisite-activation semantics:
        # active[c] <=> deployed[c] AND (for all prereq p of c: active[p])
        for cid in self._all_control_ids:
            reqs = [active[p] for p in sorted(self.prereq_map.get(cid, set())) if p in active]
            if reqs:
                opt.add(active[cid] == z3.And(deployed[cid], *reqs))
            else:
                opt.add(active[cid] == deployed[cid])

        # Newly added controls must be formally active (no dead-weight deployments)
        for cid in self._all_control_ids:
            if cid not in current_set:
                opt.add(z3.Implies(deployed[cid], active[cid]))

        # Vector coverage depth expression (count of distinct active covering controls)
        idx = self._vec_ctrl_edges[mode]
        depth_expr: dict[str, z3.ArithRef] = {}
        for vid in self._all_vector_ids:
            terms: list[z3.ArithRef] = []
            for cid, edges in sorted(idx.get(vid, {}).items()):
                edge_conds = []
                for e in edges:
                    deps = [active[cid]] + [active[a] for a in e.required_assumptions if a in active]
                    edge_conds.append(z3.And(*deps) if len(deps) > 1 else deps[0])
                if edge_conds:
                    ctrl_covers_v = z3.Or(*edge_conds) if len(edge_conds) > 1 else edge_conds[0]
                    terms.append(z3.If(ctrl_covers_v, 1, 0))
            depth_expr[vid] = z3.Sum(*terms) if terms else z3.IntVal(0)

        return opt, deployed, active, depth_expr

    def _summarize_plan(
        self,
        phase_name: str,
        target_depth: int,
        mode: Literal["all", "primary"],
        allow_long_lead: bool,
        optimal: bool,
        solver_time_ms: float,
        current_set: set[str],
        final_set: set[str],
        short_lead_weight: int,
        long_lead_weight: int,
    ) -> PhaseUpgradePlan:
        added = sorted(final_set - current_set)
        added_short = [c for c in added if not self.controls[c].long_lead_time]
        added_long = [c for c in added if self.controls[c].long_lead_time]
        by_stream: dict[str, list[str]] = defaultdict(list)
        for c in added:
            by_stream[self.controls[c].primary_stream.value].append(c)

        before_depths = self._compute_depths(current_set, mode=mode)
        after_depths = self._compute_depths(final_set, mode=mode)

        k0_before = sorted(v for v, d in before_depths.items() if d == 0)
        k0_after = sorted(v for v, d in after_depths.items() if d == 0)
        k1_before = sorted(v for v, d in before_depths.items() if d == 1)
        k1_after = sorted(v for v, d in after_depths.items() if d == 1)
        k2_before = sorted(v for v, d in before_depths.items() if d == 2)
        k2_after = sorted(v for v, d in after_depths.items() if d == 2)

        weighted_cost = short_lead_weight * len(added_short) + long_lead_weight * len(added_long)

        return PhaseUpgradePlan(
            phase_name=phase_name,
            target_depth=target_depth,
            effectiveness_mode=mode,
            allow_long_lead=allow_long_lead,
            optimal=optimal,
            solver_time_ms=round(solver_time_ms, 3),
            starting_control_count=len(current_set),
            final_control_count=len(final_set),
            added_controls=added,
            added_short_lead_controls=added_short,
            added_long_lead_controls=added_long,
            added_by_stream={k: sorted(v) for k, v in sorted(by_stream.items())},
            total_weighted_lead_cost=weighted_cost,
            total_vectors=len(self._all_vector_ids),
            vectors_covered_before=len(self._all_vector_ids) - len(k0_before),
            vectors_covered_after=len(self._all_vector_ids) - len(k0_after),
            k0_exposed_before=k0_before,
            k0_exposed_after=k0_after,
            k1_spof_before=k1_before,
            k1_spof_after=k1_after,
            k2_cutset_vectors_before=k2_before,
            k2_cutset_vectors_after=k2_after,
            structural_residual_vectors=list(self._structural_residual[mode]),
        )

    def synthesize_phase_plan(
        self,
        current_controls: Iterable[str],
        target_depth: int = 2,
        effectiveness_mode: Literal["all", "primary"] = "all",
        allow_long_lead: bool = True,
        required_controls: Optional[Iterable[str]] = None,
        short_lead_weight: int = 1,
        long_lead_weight: int = 6,
        phase_name: Optional[str] = None,
    ) -> PhaseUpgradePlan:
        """Solve exact Z3 Optimize() minimum-lead-time control set for target k-resilience depth."""
        t0 = time.perf_counter()
        current_set = set(current_controls) & set(self.controls.keys())
        req_set = set(required_controls or ()) & set(self.controls.keys())
        opt, deployed, _, depth_expr = self._build_base_optimize(
            current_set, allow_long_lead, req_set, mode=effectiveness_mode
        )

        # Hard coverage constraints: every coverable vector achieves min(target_depth, max_possible)
        max_caps = self._max_possible_depth[effectiveness_mode]
        for vid in self._all_vector_ids:
            req_d = min(target_depth, max_caps.get(vid, 0))
            if req_d > 0:
                opt.add(depth_expr[vid] >= req_d)

        # Lexicographic weighted objective: (1) min lead-time weighted cost, (2) min control count
        added_cost_terms = []
        added_count_terms = []
        for cid in self._all_control_ids:
            if cid in current_set:
                continue
            w = long_lead_weight if self.controls[cid].long_lead_time else short_lead_weight
            added_cost_terms.append(z3.If(deployed[cid], w, 0))
            added_count_terms.append(z3.If(deployed[cid], 1, 0))

        if added_cost_terms:
            opt.minimize(z3.Sum(*added_cost_terms))
            opt.minimize(z3.Sum(*added_count_terms))

        status = opt.check()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if status == z3.sat:
            model = opt.model()
            final_set = {
                cid
                for cid in self._all_control_ids
                if z3.is_true(model.evaluate(deployed[cid], model_completion=True))
            }
            optimal = True
        else:
            final_set = set(current_set)
            optimal = False

        label = phase_name or f"phase2_{effectiveness_mode}_depth_{target_depth}_closure"
        return self._summarize_plan(
            phase_name=label,
            target_depth=target_depth,
            mode=effectiveness_mode,
            allow_long_lead=allow_long_lead,
            optimal=optimal,
            solver_time_ms=elapsed_ms,
            current_set=current_set,
            final_set=final_set,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
        )

    def synthesize_quick_wins(
        self,
        current_controls: Iterable[str],
        effectiveness_mode: Literal["all", "primary"] = "primary",
        required_controls: Optional[Iterable[str]] = None,
        short_lead_weight: int = 1,
        long_lead_weight: int = 6,
    ) -> PhaseUpgradePlan:
        """Phase 1 Weighted MaxSAT: maximize k in {0,1,2} resilience using ONLY short-lead controls."""
        t0 = time.perf_counter()
        current_set = set(current_controls) & set(self.controls.keys())
        req_set = {
            c
            for c in (required_controls or ())
            if c in self.controls and not self.controls[c].long_lead_time
        }
        opt, deployed, _, depth_expr = self._build_base_optimize(
            current_set, allow_long_lead=False, required_controls=req_set, mode=effectiveness_mode
        )

        # Lexicographic MaxSAT objectives for Phase 1 operational quick wins:
        # 1. Maximize vectors achieving depth >= 1 (close k=0 gaps)
        # 2. Maximize vectors achieving depth >= 2 (close k=1 SPOFs)
        # 3. Maximize vectors achieving depth >= 3 (close k=2 cutsets)
        # 4. Minimize total short-lead controls added (parsimonious optimal set)
        cov_d1 = z3.Sum(*[z3.If(depth_expr[v] >= 1, 1, 0) for v in self._all_vector_ids])
        cov_d2 = z3.Sum(*[z3.If(depth_expr[v] >= 2, 1, 0) for v in self._all_vector_ids])
        cov_d3 = z3.Sum(*[z3.If(depth_expr[v] >= 3, 1, 0) for v in self._all_vector_ids])
        opt.maximize(cov_d1)
        opt.maximize(cov_d2)
        opt.maximize(cov_d3)

        added_short_terms = [
            z3.If(deployed[cid], 1, 0)
            for cid in self._all_control_ids
            if cid not in current_set and not self.controls[cid].long_lead_time
        ]
        if added_short_terms:
            opt.minimize(z3.Sum(*added_short_terms))

        status = opt.check()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if status == z3.sat:
            model = opt.model()
            final_set = {
                cid
                for cid in self._all_control_ids
                if z3.is_true(model.evaluate(deployed[cid], model_completion=True))
            }
            optimal = True
        else:
            final_set = set(current_set)
            optimal = False

        return self._summarize_plan(
            phase_name="phase1_quick_wins_short_lead_only",
            target_depth=3,
            mode=effectiveness_mode,
            allow_long_lead=False,
            optimal=optimal,
            solver_time_ms=elapsed_ms,
            current_set=current_set,
            final_set=final_set,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
        )

    def synthesize_roadmap(
        self,
        scenario_name: str,
        current_controls: Iterable[str],
        facility: Optional[FacilityIR] = None,
        short_lead_weight: int = 1,
        long_lead_weight: int = 6,
    ) -> SL5RemediationRoadmap:
        """Synthesize full Phase 1 (quick wins) + Phase 2 (k=0, k<=1, k<=2 optimal) SL5 roadmap."""
        current_set = set(current_controls) & set(self.controls.keys())
        required_ctrls: set[str] = set()
        structural_actions: list[dict[str, Any]] = []

        if facility is not None:
            cert = self.verifier.verify(facility)
            for viol in cert.violations:
                primary_ctrls = list(
                    INVARIANT_REGISTRY.get(viol.invariant_id, {}).get("primary_controls", [])
                )
                missing_primary = [c for c in primary_ctrls if c in self.controls and c not in current_set]
                required_ctrls.update(missing_primary)
                for ent in viol.violated_entities:
                    if ent in self.controls and ent not in current_set:
                        required_ctrls.add(ent)
                structural_actions.append(
                    {
                        "invariant_id": viol.invariant_id,
                        "severity": viol.severity,
                        "violated_entities": viol.violated_entities,
                        "cutset_k": viol.cutset_k,
                        "required_sl5_controls": sorted(
                            set(missing_primary)
                            | {e for e in viol.violated_entities if e in self.controls}
                        ),
                        "remediation_summary": viol.explanation,
                    }
                )

        p1 = self.synthesize_quick_wins(
            current_controls=current_set,
            effectiveness_mode="primary",
            required_controls=required_ctrls,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
        )
        p2_k0 = self.synthesize_phase_plan(
            current_controls=current_set,
            target_depth=1,
            effectiveness_mode="all",
            allow_long_lead=True,
            required_controls=required_ctrls,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
            phase_name="phase2_min_k0_closure",
        )
        p2_k1 = self.synthesize_phase_plan(
            current_controls=current_set,
            target_depth=2,
            effectiveness_mode="all",
            allow_long_lead=True,
            required_controls=required_ctrls,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
            phase_name="phase2_min_k1_closure",
        )
        p2_k2 = self.synthesize_phase_plan(
            current_controls=current_set,
            target_depth=3,
            effectiveness_mode="all",
            allow_long_lead=True,
            required_controls=required_ctrls,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
            phase_name="phase2_min_k2_closure",
        )
        p2_prim_k1 = self.synthesize_phase_plan(
            current_controls=current_set,
            target_depth=2,
            effectiveness_mode="primary",
            allow_long_lead=True,
            required_controls=required_ctrls,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
            phase_name="phase2_primary_oc5_k1_closure",
        )
        p2_prim_k2 = self.synthesize_phase_plan(
            current_controls=current_set,
            target_depth=3,
            effectiveness_mode="primary",
            allow_long_lead=True,
            required_controls=required_ctrls,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
            phase_name="phase2_primary_oc5_k2_closure",
        )

        total_ms = round(
            p1.solver_time_ms
            + p2_k0.solver_time_ms
            + p2_k1.solver_time_ms
            + p2_k2.solver_time_ms
            + p2_prim_k1.solver_time_ms
            + p2_prim_k2.solver_time_ms,
            3,
        )
        return SL5RemediationRoadmap(
            scenario_name=scenario_name,
            baseline_control_count=len(current_set),
            baseline_controls=sorted(current_set),
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
            phase1_quick_wins_short_lead_only=p1,
            phase2_min_k0_closure=p2_k0,
            phase2_min_k1_closure=p2_k1,
            phase2_min_k2_closure=p2_k2,
            phase2_primary_oc5_k1_closure=p2_prim_k1,
            phase2_primary_oc5_k2_closure=p2_prim_k2,
            facility_structural_actions=structural_actions,
            total_solver_time_ms=total_ms,
        )

    def synthesize_sl3_to_sl5_roadmap(
        self,
        short_lead_weight: int = 1,
        long_lead_weight: int = 6,
    ) -> SL5RemediationRoadmap:
        """Synthesize optimal upgrade roadmap starting from the 32 RAND-SL3-overlapping controls."""
        sl3_baseline = sorted(
            cid for cid, ctrl in self.controls.items() if ctrl.in_rand_sl3
        )
        return self.synthesize_roadmap(
            scenario_name="rand_sl3_32_to_sl5_optimal_upgrade",
            current_controls=sl3_baseline,
            facility=None,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
        )

    def synthesize_facility_roadmap(
        self,
        facility: FacilityIR,
        short_lead_weight: int = 1,
        long_lead_weight: int = 6,
    ) -> SL5RemediationRoadmap:
        """Synthesize optimal upgrade & structural remediation roadmap for a FacilityIR."""
        return self.synthesize_roadmap(
            scenario_name=f"facility_remediation_{facility.facility_id}",
            current_controls=facility.implemented_controls,
            facility=facility,
            short_lead_weight=short_lead_weight,
            long_lead_weight=long_lead_weight,
        )


def synthesize_sl3_to_sl5_roadmap(
    data_dir: Optional[Path] = None,
    short_lead_weight: int = 1,
    long_lead_weight: int = 6,
) -> SL5RemediationRoadmap:
    """Convenience entry point for optimal SL3 -> SL5 Weighted MaxSAT upgrade synthesis."""
    return RemediationOptimizer(data_dir=data_dir).synthesize_sl3_to_sl5_roadmap(
        short_lead_weight=short_lead_weight,
        long_lead_weight=long_lead_weight,
    )


def synthesize_facility_roadmap(
    facility: FacilityIR,
    data_dir: Optional[Path] = None,
    short_lead_weight: int = 1,
    long_lead_weight: int = 6,
) -> SL5RemediationRoadmap:
    """Convenience entry point for optimal FacilityIR remediation synthesis."""
    return RemediationOptimizer(data_dir=data_dir).synthesize_facility_roadmap(
        facility=facility,
        short_lead_weight=short_lead_weight,
        long_lead_weight=long_lead_weight,
    )
