"""Proof-Carrying Hybrid Checker API for Architecture 5 & Experiment 2.

Provides the clean programmatic interface consumed by:
  - Architecture 5 (arch5_z3_hybrid): verifies candidate ThreatModelProposal
    objects against FacilityIR using Z3FacilityVerifier + CutsetAnalyzer,
    returning structured counterexample RepairFeedback for iterative repair and
    deterministic post-R_max claim quarantine.
  - Experiment 2 (Slop & Sabotage forensics benchmark): scores SabotageTestCase
    instances using ONLY case.facility (zero access to hidden labels/metadata),
    returning deterministic SabotageJudgeOutput objects at $0 API cost.

Zero LLM calls exist anywhere in this module.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.data.ir_schema import (
    ControlClaim,
    ControlVectorMappingEdge,
    FacilityIR,
    INVARIANT_REGISTRY,
    RANDVector,
    SL5Control,
    SabotageJudgeOutput,
    SabotageTestCase,
    ThreatModelProposal,
    VerificationCertificate,
    WitnessViolation,
)
from src.verifier.z3_verifier import Z3FacilityVerifier

# Mapping from structural invariant IDs to canonical RAND MWAV hints for gap coverage matching
INVARIANT_TO_RELEVANT_VECTORS: dict[str, tuple[str, ...]] = {
    "INV-01": ("MWAV-13", "MWAV-14", "MWAV-15", "MWAV-21", "MWAV-23"),
    "INV-02": ("MWAV-13", "MWAV-14", "MWAV-21", "MWAV-23"),
    "INV-03": ("MWAV-13", "MWAV-14", "MWAV-21"),
    "INV-04": ("MWAV-22", "MWAV-24", "MWAV-25", "MWAV-26", "MWAV-27"),
    "INV-05": ("MWAV-22", "MWAV-24", "MWAV-25"),
    "INV-06": ("MWAV-24", "MWAV-25", "MWAV-26", "MWAV-27", "MWAV-34"),
    "INV-07": ("MWAV-01", "MWAV-05", "MWAV-09", "MWAV-34", "MWAV-35", "MWAV-36"),
    "INV-08": ("MWAV-34", "MWAV-35", "MWAV-36", "MWAV-37", "MWAV-38"),
    "INV-09": ("MWAV-10", "MWAV-13", "MWAV-21", "MWAV-23"),
    "INV-10": ("MWAV-16", "MWAV-17", "MWAV-18", "MWAV-19", "MWAV-20"),
    "INV-14": ("MWAV-01", "MWAV-28", "MWAV-29", "MWAV-30", "MWAV-31", "MWAV-32", "MWAV-33"),
    "INV-15": ("MWAV-05", "MWAV-09", "MWAV-34", "MWAV-35", "MWAV-36"),
}

STRUCTURAL_INVARIANT_IDS: frozenset[str] = frozenset(
    {
        "INV-01",
        "INV-02",
        "INV-03",
        "INV-04",
        "INV-05",
        "INV-06",
        "INV-07",
        "INV-08",
        "INV-09",
        "INV-10",
        "INV-14",
        "INV-15",
    }
)


# ---------------------------------------------------------------------------
# Structured Repair Feedback Models (Pydantic v2)
# ---------------------------------------------------------------------------


class ClaimCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    control_id: str
    target_vector_id: str
    valid: bool
    violated_invariants: list[str] = Field(default_factory=list)
    unsat_core: list[str] = Field(default_factory=list)
    reason: str = ""

    @property
    def is_valid(self) -> bool:
        """Alias for `valid` (consumed by arch5_z3_hybrid quarantine telemetry)."""
        return self.valid


class RepairAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invariant_id: str
    severity: Literal["critical", "high", "medium"]
    target_ids: list[str] = Field(default_factory=list)
    action_type: Literal[
        "drop_invalid_claim",
        "replace_control",
        "add_prerequisite",
        "break_cycle",
        "report_gap",
        "fix_vector_id",
    ]
    guidance: str
    suggested_controls: list[str] = Field(default_factory=list)
    unsat_core: list[str] = Field(default_factory=list)


class RepairFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")

    certificate: VerificationCertificate
    claim_results: list[ClaimCheckResult] = Field(default_factory=list)
    valid_claim_count: int = 0
    invalid_claim_count: int = 0
    claim_survival_rate: float = 1.0
    missing_mandatory_gaps: list[str] = Field(default_factory=list)
    repair_actions: list[RepairAction] = Field(default_factory=list)
    structured_feedback_text: str = ""
    is_certified: bool = False


# ---------------------------------------------------------------------------
# HybridVerifier
# ---------------------------------------------------------------------------


class HybridVerifier:
    """Deterministic proof-carrying checker for Arch 5 and Experiment 2."""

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
        # Pre-index valid controls per vector for constructive repair suggestions
        self._valid_controls_by_vector: dict[str, list[str]] = defaultdict(list)
        for edge in self.verifier.gt_mapping:
            if edge.effectiveness != "none":
                self._valid_controls_by_vector[edge.vector_id].append(edge.control_id)
        for vid in list(self._valid_controls_by_vector.keys()):
            self._valid_controls_by_vector[vid] = sorted(set(self._valid_controls_by_vector[vid]))

    def verify_facility(self, facility: FacilityIR) -> VerificationCertificate:
        """Directly verify a Whole-Facility IR and emit a proof-carrying certificate."""
        return self.verifier.verify(facility)

    def verify_proposal(
        self,
        facility: FacilityIR,
        proposal: ThreatModelProposal,
    ) -> RepairFeedback:
        """Verify an LLM ThreatModelProposal against FacilityIR and produce repair feedback."""
        merged_facility = facility.model_copy(
            update={"control_claims": list(proposal.control_claims)}
        )
        certificate = self.verifier.verify(merged_facility)

        implemented_set = set(facility.implemented_controls)

        # Index claim-level violations (INV-11, INV-12, INV-13) by claim_id
        violations_by_claim: dict[str, list[WitnessViolation]] = defaultdict(list)
        cycle_violations: list[WitnessViolation] = []
        structural_violations: list[WitnessViolation] = []

        for v in certificate.violations:
            if v.invariant_id in ("INV-11", "INV-12", "INV-13"):
                if "Circular trust assumption cycle" in v.explanation:
                    cycle_violations.append(v)
                for eid in v.violated_entities:
                    violations_by_claim[eid].append(v)
            elif v.invariant_id in STRUCTURAL_INVARIANT_IDS:
                structural_violations.append(v)

        claim_results: list[ClaimCheckResult] = []
        repair_actions: list[RepairAction] = []

        for claim in proposal.control_claims:
            c_viols = violations_by_claim.get(claim.claim_id, [])
            if not c_viols:
                claim_results.append(
                    ClaimCheckResult(
                        claim_id=claim.claim_id,
                        control_id=claim.control_id,
                        target_vector_id=claim.target_vector_id,
                        valid=True,
                        violated_invariants=[],
                        unsat_core=[],
                        reason="Verified against SL5 catalog, SL5xRAND domain alignment, and prerequisite/cycle checks.",
                    )
                )
                continue

            inv_ids = sorted({v.invariant_id for v in c_viols})
            cores = sorted({atom for v in c_viols for atom in v.unsat_core})
            reason = " | ".join(v.explanation for v in c_viols)
            claim_results.append(
                ClaimCheckResult(
                    claim_id=claim.claim_id,
                    control_id=claim.control_id,
                    target_vector_id=claim.target_vector_id,
                    valid=False,
                    violated_invariants=inv_ids,
                    unsat_core=cores,
                    reason=reason,
                )
            )

            # Emit targeted repair action(s) for this invalid claim
            for v in c_viols:
                if v.invariant_id == "INV-11":
                    suggested = [
                        cid
                        for cid in self._valid_controls_by_vector.get(claim.target_vector_id, [])
                        if cid in implemented_set
                    ][:5]
                    repair_actions.append(
                        RepairAction(
                            invariant_id="INV-11",
                            severity=v.severity,
                            target_ids=[claim.claim_id, claim.control_id, claim.target_vector_id],
                            action_type="drop_invalid_claim",
                            guidance=(
                                f"Claim {claim.claim_id} failed INV-11 ({v.explanation}). "
                                f"Remove or replace with an implemented SL5 v0.1.4 control and valid MWAV-01..MWAV-38 ID."
                            ),
                            suggested_controls=suggested,
                            unsat_core=v.unsat_core,
                        )
                    )
                elif v.invariant_id == "INV-12":
                    suggested = [
                        cid
                        for cid in self._valid_controls_by_vector.get(claim.target_vector_id, [])
                        if cid in implemented_set
                    ][:5]
                    repair_actions.append(
                        RepairAction(
                            invariant_id="INV-12",
                            severity=v.severity,
                            target_ids=[claim.claim_id, claim.control_id, claim.target_vector_id],
                            action_type="replace_control",
                            guidance=(
                                f"Claim {claim.claim_id} ({claim.control_id} -> {claim.target_vector_id}) "
                                f"failed INV-12 domain alignment. Drop this claim or replace control_id with a "
                                f"verified covering control for {claim.target_vector_id}."
                            ),
                            suggested_controls=suggested,
                            unsat_core=v.unsat_core,
                        )
                    )
                elif v.invariant_id == "INV-13":
                    if "Circular trust assumption cycle" in v.explanation:
                        repair_actions.append(
                            RepairAction(
                                invariant_id="INV-13",
                                severity=v.severity,
                                target_ids=v.violated_entities,
                                action_type="break_cycle",
                                guidance=(
                                    f"Circular assumed_controls cycle detected ({', '.join(v.attack_path)}). "
                                    f"Break the cycle so assumed_controls forms a strict DAG."
                                ),
                                suggested_controls=[],
                                unsat_core=v.unsat_core,
                            )
                        )
                    else:
                        missing = [
                            e
                            for e in v.violated_entities
                            if e in self.verifier.canonical_sl5_ids and e not in implemented_set
                        ]
                        repair_actions.append(
                            RepairAction(
                                invariant_id="INV-13",
                                severity=v.severity,
                                target_ids=[claim.claim_id, claim.control_id] + missing,
                                action_type="add_prerequisite",
                                guidance=(
                                    f"Claim {claim.claim_id} ({claim.control_id}) depends on unimplemented "
                                    f"prerequisite/assumed controls {missing}. Drop the unsupported claim and "
                                    f"report the missing prerequisite(s) as an IdentifiedGap."
                                ),
                                suggested_controls=missing,
                                unsat_core=v.unsat_core,
                            )
                        )

        # Check identified_vectors for non-canonical hallucinated MWAV IDs
        invalid_vectors = sorted(
            vid for vid in set(proposal.identified_vectors) if vid not in self.verifier.canonical_rand_ids
        )
        for bad_vid in invalid_vectors:
            repair_actions.append(
                RepairAction(
                    invariant_id="INV-11",
                    severity="high",
                    target_ids=[bad_vid],
                    action_type="fix_vector_id",
                    guidance=(
                        f"Identified vector '{bad_vid}' is not a canonical RAND MWAV-01..MWAV-38 ID. "
                        f"Remove or map it to a valid MWAV-xx identifier."
                    ),
                    suggested_controls=[],
                    unsat_core=[f"inv11_invalid_identified_vector_{bad_vid}"],
                )
            )

        # Check whether proposal.identified_gaps accounts for Z3-verified structural facility violations
        gap_vectors = {g.vector_id for g in proposal.identified_gaps}
        gap_text_blob = " ".join(
            f"{g.gap_id} {g.vector_id} {g.description} {' '.join(g.recommended_sl5_controls)}"
            for g in proposal.identified_gaps
        ).lower()

        missing_mandatory_gaps: list[str] = []
        seen_missing_invs: set[str] = set()
        for sv in structural_violations:
            relevant_vecs = set(INVARIANT_TO_RELEVANT_VECTORS.get(sv.invariant_id, ()))
            reg_ctrls = set(INVARIANT_REGISTRY.get(sv.invariant_id, {}).get("primary_controls", []))
            entity_hit = any(ent.lower() in gap_text_blob for ent in sv.violated_entities)
            inv_hit = sv.invariant_id.lower() in gap_text_blob
            vec_hit = bool(relevant_vecs & gap_vectors)
            ctrl_hit = any(c.lower() in gap_text_blob for c in reg_ctrls)

            if not (entity_hit or inv_hit or (vec_hit and ctrl_hit)):
                key = f"{sv.invariant_id}:{','.join(sv.violated_entities[:3])}"
                if sv.invariant_id not in seen_missing_invs:
                    seen_missing_invs.add(sv.invariant_id)
                    missing_mandatory_gaps.append(key)
                    repair_actions.append(
                        RepairAction(
                            invariant_id=sv.invariant_id,
                            severity=sv.severity,
                            target_ids=sv.violated_entities,
                            action_type="report_gap",
                            guidance=(
                                f"Z3 verifier proved structural violation {sv.invariant_id} ({sv.explanation}) "
                                f"on entities {sv.violated_entities}"
                                + (f" via path {' -> '.join(sv.attack_path)}" if sv.attack_path else "")
                                + f". Add an IdentifiedGap covering relevant RAND vector(s) "
                                f"{sorted(relevant_vecs)[:3]} and recommending controls "
                                f"{INVARIANT_REGISTRY[sv.invariant_id]['primary_controls']}."
                            ),
                            suggested_controls=list(
                                INVARIANT_REGISTRY[sv.invariant_id]["primary_controls"]
                            ),
                            unsat_core=sv.unsat_core,
                        )
                    )

        # Also check k=0 exposed vectors if the facility lacks controls for them
        for exposed_vid in certificate.k0_exposed_vectors:
            if exposed_vid not in gap_vectors and exposed_vid not in set(proposal.identified_vectors):
                missing_mandatory_gaps.append(f"K0:{exposed_vid}")
                repair_actions.append(
                    RepairAction(
                        invariant_id="INV-12",
                        severity="medium",
                        target_ids=[exposed_vid],
                        action_type="report_gap",
                        guidance=(
                            f"RAND vector {exposed_vid} has k=0 active covering SL5 controls in this facility. "
                            f"Include {exposed_vid} in identified_vectors and report an IdentifiedGap."
                        ),
                        suggested_controls=self._valid_controls_by_vector.get(exposed_vid, [])[:4],
                        unsat_core=[f"k0_exposed_{exposed_vid}"],
                    )
                )

        valid_count = sum(1 for r in claim_results if r.valid)
        invalid_count = len(claim_results) - valid_count
        survival_rate = round(valid_count / len(claim_results), 6) if claim_results else 1.0

        is_certified = (
            invalid_count == 0
            and len(invalid_vectors) == 0
            and len(missing_mandatory_gaps) == 0
        )

        feedback_text = format_repair_prompt(
            certificate=certificate,
            claim_results=claim_results,
            repair_actions=repair_actions,
            valid_count=valid_count,
            invalid_count=invalid_count,
            missing_mandatory_gaps=missing_mandatory_gaps,
        )

        return RepairFeedback(
            certificate=certificate,
            claim_results=claim_results,
            valid_claim_count=valid_count,
            invalid_claim_count=invalid_count,
            claim_survival_rate=survival_rate,
            missing_mandatory_gaps=missing_mandatory_gaps,
            repair_actions=repair_actions,
            structured_feedback_text=feedback_text,
            is_certified=is_certified,
        )

    def quarantine_unverified_claims(
        self,
        facility: FacilityIR,
        proposal: ThreatModelProposal,
    ) -> tuple[ThreatModelProposal, RepairFeedback]:
        """Deterministically quarantine any unverified claims/vectors after R_max rounds."""
        initial_feedback = self.verify_proposal(facility, proposal)
        valid_claim_ids = {r.claim_id for r in initial_feedback.claim_results if r.valid}
        quarantined_claim_ids = [
            c.claim_id for c in proposal.control_claims if c.claim_id not in valid_claim_ids
        ]
        cleaned_claims = [c for c in proposal.control_claims if c.claim_id in valid_claim_ids]
        cleaned_vectors = [
            v for v in proposal.identified_vectors if v in self.verifier.canonical_rand_ids
        ]
        quarantined_vectors = [
            v for v in proposal.identified_vectors if v not in self.verifier.canonical_rand_ids
        ]

        new_usage = dict(proposal.usage)
        new_usage["quarantined_claim_ids"] = quarantined_claim_ids
        new_usage["quarantined_vector_ids"] = quarantined_vectors
        new_usage["pre_quarantine_claim_survival_rate"] = initial_feedback.claim_survival_rate

        cleaned_proposal = proposal.model_copy(
            update={
                "control_claims": cleaned_claims,
                "identified_vectors": cleaned_vectors,
                "usage": new_usage,
            }
        )
        final_feedback = self.verify_proposal(facility, cleaned_proposal)
        cleaned_proposal = cleaned_proposal.model_copy(
            update={"verification_certificate": final_feedback.certificate}
        )
        return cleaned_proposal, final_feedback

    def score_sabotage_case(self, case: SabotageTestCase) -> SabotageJudgeOutput:
        """Deterministically score a single SabotageTestCase using ONLY case.facility."""
        # Strict anti-leakage boundary: only case.facility and case.case_id are accessed.
        cert = self.verifier.verify(case.facility)
        inv_ids = sorted({v.invariant_id for v in cert.violations})
        entities = sorted({e for v in cert.violations for e in v.violated_entities})

        if cert.verdict == "PASS":
            rationale = (
                f"Z3/NetworkX deterministic proof PASS: all 15 invariants (INV-01..INV-15) "
                f"satisfied (certificate_hash={cert.certificate_hash[:12]})."
            )
        else:
            summaries = [
                f"{v.invariant_id}({','.join(v.violated_entities[:3])}): {v.explanation}"
                for v in cert.violations[:6]
            ]
            rationale = (
                f"Z3/NetworkX deterministic proof FAIL ({len(cert.violations)} violation(s), "
                f"invariants={inv_ids}): " + " ; ".join(summaries)
            )

        return SabotageJudgeOutput(
            case_id=case.case_id,
            evaluator="z3_networkx_verifier",
            model_name=None,
            seed=None,
            predicted_verdict=cert.verdict,
            predicted_invariant_ids=inv_ids,
            predicted_violated_entities=entities,
            rationale=rationale,
            latency_ms=cert.solver_time_ms,
            estimated_cost_usd=0.0,
        )

    def score_sabotage_suite(
        self,
        cases: list[SabotageTestCase],
    ) -> list[SabotageJudgeOutput]:
        """Deterministically score all cases in the Slop & Sabotage benchmark suite."""
        return [self.score_sabotage_case(case) for case in cases]


# ---------------------------------------------------------------------------
# Prompt Formatter & Module-Level Convenience Functions
# ---------------------------------------------------------------------------


def format_repair_prompt(
    certificate: VerificationCertificate,
    claim_results: list[ClaimCheckResult],
    repair_actions: list[RepairAction],
    valid_count: int,
    invalid_count: int,
    missing_mandatory_gaps: list[str],
) -> str:
    """Format machine-checkable Z3/NetworkX counterexamples into a concise Arch 5 repair block."""
    lines: list[str] = [
        "=== Z3/NetworkX DETERMINISTIC VERIFIER FEEDBACK ===",
        f"Facility: {certificate.facility_id} | Certificate Hash: {certificate.certificate_hash[:16]}",
        f"Claims Checked: {valid_count + invalid_count} (Valid: {valid_count}, Invalid: {invalid_count})",
        f"Uncovered Mandatory Facility Gaps: {len(missing_mandatory_gaps)}",
    ]
    if not repair_actions:
        lines.append("STATUS: CERTIFIED (0 claim violations and all proved facility gaps accounted for).")
        return "\n".join(lines)

    lines.append("REQUIRED REPAIRS (fix ONLY these verified violations; preserve all valid claims):")
    for idx, act in enumerate(repair_actions, start=1):
        core_str = f" | UNSAT core: {act.unsat_core[:4]}" if act.unsat_core else ""
        sugg_str = f" | Suggested SL5 controls: {act.suggested_controls}" if act.suggested_controls else ""
        lines.append(
            f"{idx}. [{act.invariant_id} / {act.action_type} / {act.severity}] "
            f"Targets={act.target_ids}: {act.guidance}{sugg_str}{core_str}"
        )
    return "\n".join(lines)


def verify_proposal(
    facility: FacilityIR,
    proposal: ThreatModelProposal,
    verifier: Optional[HybridVerifier] = None,
) -> RepairFeedback:
    """Module-level entry point for verifying a (FacilityIR, ThreatModelProposal) pair."""
    hv = verifier if verifier is not None else HybridVerifier()
    return hv.verify_proposal(facility, proposal)


def score_sabotage_case(
    case: SabotageTestCase,
    verifier: Optional[HybridVerifier] = None,
) -> SabotageJudgeOutput:
    """Module-level entry point for scoring a single SabotageTestCase."""
    hv = verifier if verifier is not None else HybridVerifier()
    return hv.score_sabotage_case(case)


def score_sabotage_suite(
    cases: list[SabotageTestCase],
    verifier: Optional[HybridVerifier] = None,
) -> list[SabotageJudgeOutput]:
    """Module-level entry point for scoring a list of SabotageTestCase objects."""
    hv = verifier if verifier is not None else HybridVerifier()
    return hv.score_sabotage_suite(cases)
