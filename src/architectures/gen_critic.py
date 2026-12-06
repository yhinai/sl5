"""Architecture 4 (`arch4_gen_critic`): Generator + Adversarial Evidence-Checking Critic.

Two-round iterative LLM-only refinement baseline (NO formal Z3/NetworkX solver):
- Round 0: Generator produces an initial whole-facility `LLMThreatModelOutput`.
- Rounds 1..`max_rounds` (default 2):
  * An adversarial red-team Critic audits the proposal against the raw facility JSON,
    SL5 60-control catalog, and RAND 38-vector catalog for hallucinated controls, domain
    mismatch slop, missing prerequisite `assumed_controls`, missed cross-stream flaws, and
    k=1/k=2 insider collusion cutsets.
  * If issues remain, the Generator revises its proposal to resolve every critique.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

from src.architectures.base import (
    DEFENSIVE_SYSTEM_PREAMBLE,
    BaseThreatModelArchitecture,
    LLMThreatModelOutput,
    ThreatModelContext,
    aggregate_call_usage,
    convert_llm_output_to_proposal,
)
from src.data.ir_schema import ThreatModelProposal
from src.llm.client import LLMCallMetadata, LLMClient


class CriticIssue(BaseModel):
    issue_id: str = Field(description="e.g. 'CRIT-01'")
    issue_type: Literal[
        "invalid_control_or_vector_id",
        "domain_mismatch_slop",
        "missing_prerequisite_control",
        "missed_facility_vulnerability",
        "missed_cross_stream_or_collusion_gap",
        "missed_mwav_vector",
    ]
    severity: Literal["critical", "high", "medium"]
    affected_ids: list[str] = Field(
        default_factory=list,
        description="Affected claim_ids, asset_ids, flow_ids, actor_ids, zone_ids, or MWAV IDs.",
    )
    evidence_and_fix: str = Field(
        description="Exact evidence from the facility JSON / SL5 catalog and specific correction required."
    )


class CriticAuditOutput(BaseModel):
    """Structured output of the Adversarial Evidence-Checking Critic."""

    verdict: Literal["APPROVED", "REVISE"]
    issues: list[CriticIssue] = Field(default_factory=list)
    missed_mwav_ids: list[str] = Field(default_factory=list)
    invalid_claim_ids: list[str] = Field(default_factory=list)
    summary: str = Field(description="Concise adversarial audit summary.")


_CRITIC_SYSTEM_PROMPT = (
    "You are an adversarial SL5 red-team security auditor reviewing a draft whole-facility "
    "threat model for a frontier AI datacenter. Your job is to ruthlessly detect BOTH: "
    "(1) 'threat-modelling slop' — out-of-catalog control IDs, controls claimed despite not being "
    "in `implemented_controls`, cross-domain nonsense control-to-vector mappings, circular or "
    "missing prerequisite `assumed_controls`; and "
    "(2) 'blind spots & omissions' — missed air-gap/diode/OOB-DCIM bypasses, ICD-705/TEMPEST/RF/"
    "conduit/escort violations, k=1 single-insider and k=2 collusion cutsets, uncapped inference "
    "APIs or AI-sandbox egress paths, supply-chain/firmware integrity gaps, and personnel control-plane "
    "weaknesses. Ground every critique in concrete evidence from the facility JSON and catalogs."
)


class GenCriticArchitecture(BaseThreatModelArchitecture):
    """Arch 4: Generator + Adversarial Evidence-Checking Critic (2-round LLM-only refinement)."""

    name = "arch4_gen_critic"

    def __init__(self, client: LLMClient, max_rounds: int = 2) -> None:
        super().__init__(client)
        self.max_rounds = max_rounds

    def run(
        self,
        ctx: ThreatModelContext,
        model: str,
        seed: int = 0,
        temperature: float = 0.3,
    ) -> ThreatModelProposal:
        run_calls: list[LLMCallMetadata] = []
        facility_json = ctx.format_facility_json(include_existing_claims=False)
        sl5_catalog = ctx.format_sl5_catalog()
        rand_catalog = ctx.format_rand_catalog()

        # Round 0: Initial Generator Proposal
        gen_prompt = (
            "Generate a rigorous whole-facility SL5 (OC5) threat model for the frontier AI "
            "facility below.\n\n"
            "## Facility Architecture Specification (JSON)\n"
            f"```json\n{facility_json}\n```\n\n"
            "## SL5 Standard v0.1.4 Control Catalog (60 Controls)\n"
            f"{sl5_catalog}\n\n"
            "## RAND 38 Model-Weight Attack Vectors (MWAV-01 .. MWAV-38)\n"
            f"{rand_catalog}\n\n"
            "## Instructions\n"
            "1. Identify all applicable RAND `MWAV-01`..`MWAV-38` vectors across all 9 categories.\n"
            "2. Emit valid `control_claims` ONLY for controls listed in `implemented_controls`, "
            "matching each control to genuinely applicable RAND vectors and listing prerequisite `assumed_controls`.\n"
            "3. Enumerate every single-stream and cross-stream vulnerability in `identified_gaps` "
            "(checking air-gap/diode, OOB/DCIM, ICD-705/TEMPEST/wireless/escort, k=1 and k=2 insider "
            "collusion, crypto/inference-API/AI-sandbox exfiltration, supply-chain/firmware, and "
            "control-plane personnel vetting)."
        )

        gen_resp = self.client.generate_structured(
            prompt=gen_prompt,
            response_model=LLMThreatModelOutput,
            model=model,
            system_instruction=DEFENSIVE_SYSTEM_PREAMBLE,
            temperature=temperature,
            seed=seed,
            tag=f"{self.name}:round0_gen:{model}:seed{seed}",
        )
        run_calls.append(gen_resp.metadata)
        current_output = gen_resp.parsed
        rounds_completed = 0
        critic_history: list[dict[str, object]] = []

        # Iterative Adversarial Critic -> Targeted Revision Loop (no formal solver)
        for r in range(1, self.max_rounds + 1):
            if current_output is None:
                break

            draft_json = json.dumps(
                current_output.model_dump(mode="json"), indent=2, ensure_ascii=True
            )
            critic_prompt = (
                f"Perform Adversarial Critique Round {r} on the draft SL5 threat model below.\n\n"
                "## Facility Architecture Specification (JSON)\n"
                f"```json\n{facility_json}\n```\n\n"
                "## SL5 Control Catalog (60 Controls + Prerequisites)\n"
                f"{sl5_catalog}\n\n"
                "## RAND 38 Attack Vectors\n"
                f"{rand_catalog}\n\n"
                "## Draft Threat Model Under Audit\n"
                f"```json\n{draft_json}\n```\n\n"
                "## Audit Checklist\n"
                "1. Verify every `control_id` in `control_claims` is in the 60-control SL5 catalog AND in "
                "`implemented_controls`, and that every `target_vector_id` is in `MWAV-01`..`MWAV-38`.\n"
                "2. Flag any cross-domain slop claims where the control does not technically mitigate the target vector.\n"
                "3. Check every claimed control's prerequisite controls (e.g., SC-28(3)->SC-12/SC-13, "
                "AC-4(9)->AC-4/PS-6, CM-7(5)->SI-7(15), PE-19(1)->PE-19, SR-9(1)->SR-9) and flag missing or circular assumptions.\n"
                "4. Hunt for ANY missed facility violations in the JSON across all 5 SL5 streams (especially "
                "multi-hop egress, diode reversals, OOB/DCIM bridges, ICD-705/TEMPEST/RF/escort gaps, k=1 and k=2 "
                "insider collusion, uncapped API / AI sandbox egress, firmware/provenance/seal gaps, and "
                "guard/HSM operator SenL or overdue revocation).\n"
                "Return `verdict='APPROVED'` only if zero material errors or omissions remain; otherwise `REVISE`."
            )

            crit_resp = self.client.generate_structured(
                prompt=critic_prompt,
                response_model=CriticAuditOutput,
                model=model,
                system_instruction=_CRITIC_SYSTEM_PROMPT,
                temperature=temperature,
                seed=seed + r * 100,
                tag=f"{self.name}:round{r}_critic:{model}:seed{seed}",
            )
            run_calls.append(crit_resp.metadata)
            critique = crit_resp.parsed
            if critique is None:
                critic_history.append({"round": r, "verdict": "PARSE_ERROR", "issues_count": 0})
                break

            critic_history.append(
                {
                    "round": r,
                    "verdict": critique.verdict,
                    "issues_count": len(critique.issues),
                    "invalid_claim_ids": list(critique.invalid_claim_ids),
                    "missed_mwav_ids": list(critique.missed_mwav_ids),
                }
            )
            if critique.verdict == "APPROVED" and not critique.issues:
                break

            critique_json = json.dumps(
                critique.model_dump(mode="json"), indent=2, ensure_ascii=True
            )
            revise_prompt = (
                f"Perform Targeted Revision Round {r} of your SL5 whole-facility threat model "
                "addressing EVERY valid critique below while retaining all accurate findings.\n\n"
                "## Facility Architecture Specification (JSON)\n"
                f"```json\n{facility_json}\n```\n\n"
                "## Your Previous Draft\n"
                f"```json\n{draft_json}\n```\n\n"
                "## Adversarial Critic Findings to Resolve\n"
                f"```json\n{critique_json}\n```\n\n"
                "## SL5 Control Catalog (Reference)\n"
                f"{sl5_catalog}\n\n"
                "## RAND 38 Attack Vectors (Reference)\n"
                f"{rand_catalog}\n\n"
                "Produce the complete, updated, strictly valid `LLMThreatModelOutput`."
            )

            rev_resp = self.client.generate_structured(
                prompt=revise_prompt,
                response_model=LLMThreatModelOutput,
                model=model,
                system_instruction=DEFENSIVE_SYSTEM_PREAMBLE,
                temperature=temperature,
                seed=seed + r * 100 + 1,
                tag=f"{self.name}:round{r}_revise:{model}:seed{seed}",
            )
            run_calls.append(rev_resp.metadata)
            if rev_resp.parsed is not None:
                current_output = rev_resp.parsed
                rounds_completed = r

        usage = aggregate_call_usage(
            run_calls,
            extra={
                "architecture": self.name,
                "max_rounds": self.max_rounds,
                "rounds_completed": rounds_completed,
                "critic_history": critic_history,
            },
        )
        return convert_llm_output_to_proposal(
            output=current_output,
            architecture=self.name,
            model_name=model,
            seed=seed,
            usage=usage,
            repair_rounds=rounds_completed,
        )
