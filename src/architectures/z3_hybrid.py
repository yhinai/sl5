r"""Architecture 5 (`arch5_z3_hybrid`): SL5-Verify Deterministic Z3/NetworkX Proof-Carrying Hybrid.

Core technical contribution of SL5-Verify:
- Round 0: LLM proposes an initial structured whole-facility `ThreatModelProposal`
  (same context & prompt quality as baseline architectures, zero privileged ground truth).
- Deterministic Verification & Monotonic Counterexample-Guided Repair Loop (`1 .. max_rounds`, default 3):
  1. Invokes `@verifier-eng`'s deterministic Z3 SMT + NetworkX `HybridVerifier.verify_proposal()`
     (zero LLM in the trust base) to verify every control claim (`INV-11`, `INV-12`, `INV-13`)
     and check all 15 whole-facility invariants + $k \in \{0, 1, 2\}$ collusion cutsets.
  2. Stops immediately if `feedback.is_certified` is True.
  3. Freezes all already-verified claims and existing gaps (preventing catastrophic regression
     on small/open-weight models) and asks the LLM to emit a compact `Z3RepairPatch` repairing
     ONLY the deterministic Z3/NetworkX-flagged invalid claims and missing mandatory gaps.
- Post-Loop Formal Quarantine:
  * Runs `verifier.quarantine_unverified_claims(ctx.facility, proposal)` so any residual
    unverified claims after `max_rounds` are formally quarantined and the final
    proof-carrying `VerificationCertificate` (with SHA-256 `certificate_hash`) is attached.
- Supports `max_rounds = 0, 1, 2, 3` directly for the pre-registered repair-round ablation.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field

from src.architectures.base import (
    DEFENSIVE_SYSTEM_PREAMBLE,
    BaseThreatModelArchitecture,
    LLMControlClaim,
    LLMIdentifiedGap,
    LLMThreatModelOutput,
    ThreatModelContext,
    _dedupe_preserve_order,
    aggregate_call_usage,
    convert_llm_output_to_proposal,
)
from src.data.ir_schema import (
    ControlClaim,
    FacilityIR,
    IdentifiedGap,
    SL5Stream,
    ThreatModelProposal,
)
from src.llm.client import LLMCallMetadata, LLMClient


class Z3RepairPatch(BaseModel):
    """Compact targeted repair patch addressing ONLY Z3/NetworkX-verified violations."""

    replacement_claims: list[LLMControlClaim] = Field(
        default_factory=list,
        description=(
            "Repaired versions of ONLY the invalid control claims flagged by INV-11/12/13 "
            "(using ONLY controls present in `implemented_controls` and valid SL5->RAND domain pairs). "
            "Omit claims that cannot be validly repaired."
        ),
    )
    new_gaps: list[LLMIdentifiedGap] = Field(
        default_factory=list,
        description=(
            "New `identified_gaps` covering ONLY the verifier-witnessed missing mandatory gaps, "
            "attack paths, and k=0/k=1/k=2 cutsets reported by Z3/NetworkX."
        ),
    )
    additional_vectors: list[str] = Field(
        default_factory=list,
        description="Additional RAND MWAV-xx IDs referenced by the repaired claims or new gaps.",
    )


class HybridVerifierProtocol(Protocol):
    """Protocol matching `src.verifier.hybrid_checker.HybridVerifier`."""

    def verify_proposal(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> Any: ...

    def quarantine_unverified_claims(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> tuple[ThreatModelProposal, Any]: ...


class Z3HybridArchitecture(BaseThreatModelArchitecture):
    """Arch 5: Deterministic Z3/NetworkX Proof-Carrying Hybrid with monotonic counterexample repair."""

    name = "arch5_z3_hybrid"

    def __init__(
        self,
        client: LLMClient,
        verifier: Optional[HybridVerifierProtocol] = None,
        max_rounds: int = 3,
        quarantine_residual: bool = True,
    ) -> None:
        super().__init__(client)
        self._verifier = verifier
        self.max_rounds = max(0, int(max_rounds))
        self.quarantine_residual = quarantine_residual

    def _get_verifier(self) -> HybridVerifierProtocol:
        if self._verifier is None:
            from src.verifier.hybrid_checker import HybridVerifier

            self._verifier = HybridVerifier()
        return self._verifier

    @staticmethod
    def _record_round_telemetry(
        round_idx: int, feedback: Any, proposal: ThreatModelProposal
    ) -> dict[str, Any]:
        cert = feedback.certificate
        return {
            "round": round_idx,
            "is_certified": bool(feedback.is_certified),
            "total_claims": len(proposal.control_claims),
            "valid_claim_count": int(feedback.valid_claim_count),
            "invalid_claim_count": int(feedback.invalid_claim_count),
            "claim_survival_rate": round(float(feedback.claim_survival_rate), 6),
            "missing_mandatory_gaps_count": len(feedback.missing_mandatory_gaps),
            "missing_mandatory_gaps": list(feedback.missing_mandatory_gaps),
            "repair_actions_count": len(feedback.repair_actions),
            "total_gaps": len(proposal.identified_gaps),
            "total_vectors": len(proposal.identified_vectors),
            "certificate_verdict": cert.verdict,
            "certificate_violations_count": len(cert.violations),
            "solver_time_ms": round(float(cert.solver_time_ms), 3),
        }

    @staticmethod
    def _merge_repair_patch(
        proposal: ThreatModelProposal,
        feedback: Any,
        patch: Z3RepairPatch,
        round_idx: int,
    ) -> ThreatModelProposal:
        """Monotonically lock verified claims & existing gaps, merging ONLY targeted patch repairs."""
        valid_claim_ids = {
            cr.claim_id for cr in feedback.claim_results if cr.is_valid
        }
        kept_claims = [
            c for c in proposal.control_claims if c.claim_id in valid_claim_ids
        ]
        seen_pairs = {(c.control_id, c.target_vector_id) for c in kept_claims}
        used_claim_ids = {c.claim_id for c in kept_claims}

        repaired_claims: list[ControlClaim] = []
        for idx, rc in enumerate(patch.replacement_claims, start=1):
            ctrl_id = rc.control_id.strip().upper()
            vec_id = rc.target_vector_id.strip().upper()
            if not ctrl_id or not vec_id or (ctrl_id, vec_id) in seen_pairs:
                continue
            cid = rc.claim_id.strip() or f"CLM-R{round_idx}-{idx:02d}"
            if cid in used_claim_ids:
                cid = f"{cid}-R{round_idx}-{idx:02d}"
            used_claim_ids.add(cid)
            seen_pairs.add((ctrl_id, vec_id))
            repaired_claims.append(
                ControlClaim(
                    claim_id=cid,
                    control_id=ctrl_id,
                    target_vector_id=vec_id,
                    target_asset_ids=_dedupe_preserve_order(rc.target_asset_ids),
                    target_zone_ids=_dedupe_preserve_order(rc.target_zone_ids),
                    stream=SL5Stream(rc.stream),
                    assumed_controls=_dedupe_preserve_order(
                        [ac.strip().upper() for ac in rc.assumed_controls]
                    ),
                    rationale=rc.rationale.strip(),
                )
            )

        merged_claims = kept_claims + repaired_claims

        merged_gaps = list(proposal.identified_gaps)
        used_gap_ids = {g.gap_id for g in merged_gaps}
        for idx, ng in enumerate(patch.new_gaps, start=1):
            gid = ng.gap_id.strip() or f"GAP-R{round_idx}-{idx:02d}"
            if gid in used_gap_ids:
                gid = f"GAP-R{round_idx}-{len(merged_gaps) + 1:02d}"
            used_gap_ids.add(gid)
            streams = [
                SL5Stream(s)
                for s in _dedupe_preserve_order(list(ng.streams_involved))
            ] or [SL5Stream.NETWORK]
            cutset_k = ng.cutset_k if ng.cutset_k in (0, 1, 2) else None
            merged_gaps.append(
                IdentifiedGap(
                    gap_id=gid,
                    vector_id=ng.vector_id.strip().upper(),
                    streams_involved=streams,
                    is_cross_stream=bool(ng.is_cross_stream or len(streams) >= 2),
                    cutset_k=cutset_k,
                    description=ng.description.strip(),
                    recommended_sl5_controls=_dedupe_preserve_order(
                        [rc.strip().upper() for rc in ng.recommended_sl5_controls]
                    ),
                )
            )

        merged_vectors = _dedupe_preserve_order(
            list(proposal.identified_vectors)
            + [v.strip().upper() for v in patch.additional_vectors]
            + [c.target_vector_id for c in merged_claims]
            + [g.vector_id for g in merged_gaps]
        )

        return proposal.model_copy(
            update={
                "identified_vectors": merged_vectors,
                "control_claims": merged_claims,
                "identified_gaps": merged_gaps,
                "repair_rounds": round_idx,
            }
        )

    def run(
        self,
        ctx: ThreatModelContext,
        model: str,
        seed: int = 0,
        temperature: float = 0.3,
    ) -> ThreatModelProposal:
        run_calls: list[LLMCallMetadata] = []
        verifier = self._get_verifier()

        facility_json = ctx.format_facility_json(include_existing_claims=False)
        sl5_catalog = ctx.format_sl5_catalog()
        rand_catalog = ctx.format_rand_catalog()

        # Round 0: Initial LLM Proposal (same fairness & inputs as Arch 1)
        round0_prompt = (
            "Conduct a comprehensive whole-facility SL5 (OC5) threat model for the frontier AI "
            "facility specification below. Every control claim and gap you propose will subsequently "
            "be checked by a deterministic Z3 SMT and NetworkX formal verifier.\n\n"
            "## 1. Facility Architecture Specification (JSON)\n"
            f"```json\n{facility_json}\n```\n\n"
            "## 2. SL5 Standard v0.1.4 Control Catalog (60 Controls)\n"
            f"{sl5_catalog}\n\n"
            "## 3. RAND 38 Model-Weight Attack Vectors (MWAV-01 .. MWAV-38)\n"
            f"{rand_catalog}\n\n"
            "## Instructions\n"
            "1. Identify ALL applicable RAND attack vectors (`MWAV-01`..`MWAV-38`), spanning SL3 and "
            "OC4/OC5 nation-state threats across all 9 RAND categories.\n"
            "2. Emit precise `control_claims` ONLY for controls listed in `implemented_controls`, "
            "matching each control strictly to valid RAND `MWAV-xx` vectors in its domain and listing "
            "all required prerequisite `assumed_controls`.\n"
            "3. Enumerate every concrete single-stream and cross-stream vulnerability in `identified_gaps` "
            "(air-gap/data-diode, OOB/DCIM, ICD-705/TEMPEST/RF/conduit/escort, k=1 and k=2 insider "
            "collusion, crypto/inference-API/AI-sandbox exfiltration, supply-chain/firmware integrity, "
            "and control-plane personnel vetting), naming exact entity IDs and `recommended_sl5_controls`."
        )

        r0_resp = self.client.generate_structured(
            prompt=round0_prompt,
            response_model=LLMThreatModelOutput,
            model=model,
            system_instruction=DEFENSIVE_SYSTEM_PREAMBLE,
            temperature=temperature,
            seed=seed,
            tag=f"{self.name}:round0_propose:{model}:seed{seed}",
        )
        run_calls.append(r0_resp.metadata)

        proposal = convert_llm_output_to_proposal(
            output=r0_resp.parsed,
            architecture=self.name,
            model_name=model,
            seed=seed,
            usage={},
            repair_rounds=0,
        )

        # Deterministic Z3 + NetworkX check on Round 0
        feedback = verifier.verify_proposal(ctx.facility, proposal)
        round_history: list[dict[str, Any]] = [
            self._record_round_telemetry(0, feedback, proposal)
        ]
        rounds_completed = 0

        # Monotonic Counterexample-Guided Repair Loop (ONLY verified violations are patched)
        for r in range(1, self.max_rounds + 1):
            if feedback.is_certified:
                break

            invalid_ids = {
                cr.claim_id for cr in feedback.claim_results if not cr.is_valid
            }
            invalid_claims_json = json.dumps(
                [
                    c.model_dump(mode="json")
                    for c in proposal.control_claims
                    if c.claim_id in invalid_ids
                ],
                indent=2,
                ensure_ascii=True,
            )
            implemented_list = ", ".join(sorted(ctx.facility.implemented_controls))

            repair_prompt = (
                f"Perform **Targeted Counterexample-Guided Repair Patch (Round {r}/{self.max_rounds})** "
                "using ONLY the deterministic Z3 SMT / NetworkX counterexample witnesses below.\n"
                "Note: All already-verified control claims and previously identified gaps are "
                "AUTOMATICALLY LOCKED AND PRESERVED — do NOT repeat them; emit ONLY the targeted "
                "`Z3RepairPatch` below.\n\n"
                "## Z3 + NetworkX Formal Verifier Feedback (Exact Counterexamples)\n"
                f"{feedback.structured_feedback_text}\n\n"
                "## Invalid Control Claims Flagged for Repair or Removal\n"
                f"```json\n{invalid_claims_json}\n```\n\n"
                f"## Implemented Controls in This Facility\n{implemented_list}\n\n"
                "## SL5 Control Catalog (Reference — Prerequisites & Domains)\n"
                f"{sl5_catalog}\n\n"
                "## RAND 38 Attack Vectors (Reference)\n"
                f"{rand_catalog}\n\n"
                "## Targeted Patch Instructions\n"
                "1. **`replacement_claims`**: For each flagged invalid claim above, EITHER output a "
                "valid replacement using ONLY a control from `Implemented Controls` with all its "
                "prerequisites implemented and valid domain alignment to `target_vector_id` (following "
                "the verifier's suggested controls/prerequisites), OR simply omit it to drop the invalid claim.\n"
                "2. **`new_gaps`**: For EVERY `missing_mandatory_gap` listed in the verifier feedback "
                "above, emit a concrete `LLMIdentifiedGap` whose `description` explicitly names the "
                "exact offending entity IDs from the witness, uses the relevant `MWAV-xx` `vector_id`, "
                "lists all `streams_involved` (`is_cross_stream=true` when >=2 streams), sets `cutset_k` "
                "(0, 1, or 2), and lists `recommended_sl5_controls`.\n"
                "3. **`additional_vectors`**: Include any newly referenced `MWAV-xx` IDs."
            )

            rep_resp = self.client.generate_structured(
                prompt=repair_prompt,
                response_model=Z3RepairPatch,
                model=model,
                system_instruction=DEFENSIVE_SYSTEM_PREAMBLE,
                temperature=max(0.0, temperature * 0.5),
                seed=seed + r * 100,
                tag=f"{self.name}:round{r}_repair:{model}:seed{seed}",
            )
            run_calls.append(rep_resp.metadata)

            if rep_resp.parsed is None:
                round_history.append(
                    {
                        "round": r,
                        "parse_error": rep_resp.metadata.parse_error or "Parse failed",
                        "is_certified": False,
                    }
                )
                break

            rounds_completed = r
            proposal = self._merge_repair_patch(
                proposal=proposal,
                feedback=feedback,
                patch=rep_resp.parsed,
                round_idx=rounds_completed,
            )
            feedback = verifier.verify_proposal(ctx.facility, proposal)
            round_history.append(self._record_round_telemetry(r, feedback, proposal))

        # Post-loop formal quarantine & proof-carrying certificate attachment
        pre_quarantine_claims = len(proposal.control_claims)
        pre_quarantine_survival = float(feedback.claim_survival_rate)
        quarantined_claim_ids: list[str] = []

        if self.quarantine_residual:
            invalid_before = {
                cr.claim_id for cr in feedback.claim_results if not cr.is_valid
            }
            proposal, final_feedback = verifier.quarantine_unverified_claims(
                ctx.facility, proposal
            )
            quarantined_claim_ids = sorted(invalid_before)
            final_cert = final_feedback.certificate
        else:
            final_feedback = feedback
            final_cert = feedback.certificate
            proposal = proposal.model_copy(
                update={"verification_certificate": final_cert}
            )

        total_solver_ms = round(
            sum(
                float(rh.get("solver_time_ms", 0.0))
                for rh in round_history
                if "solver_time_ms" in rh
            )
            + float(final_cert.solver_time_ms),
            3,
        )

        usage = aggregate_call_usage(
            run_calls,
            extra={
                "architecture": self.name,
                "max_rounds": self.max_rounds,
                "repair_rounds_completed": rounds_completed,
                "final_is_certified": bool(final_feedback.is_certified),
                "pre_quarantine_claims_count": pre_quarantine_claims,
                "pre_quarantine_claim_survival_rate": round(pre_quarantine_survival, 6),
                "post_quarantine_claims_count": len(proposal.control_claims),
                "post_quarantine_claim_survival_rate": round(
                    float(final_feedback.claim_survival_rate), 6
                ),
                "quarantined_claims_count": len(quarantined_claim_ids),
                "quarantined_claim_ids": quarantined_claim_ids,
                "total_solver_time_ms": total_solver_ms,
                "round_history": round_history,
            },
        )

        return proposal.model_copy(
            update={
                "repair_rounds": rounds_completed,
                "verification_certificate": final_cert,
                "usage": usage,
            }
        )
