"""Architecture 1 (`arch1_single_pass`): Single-Pass Whole-Facility Threat Modelling.

Strong, fair single-pass baseline: receives the complete facility IR, 60-control SL5 catalog,
and 38-vector RAND taxonomy, and produces a complete structured `ThreatModelProposal` in one
LLM invocation.
"""

from __future__ import annotations

from src.architectures.base import (
    DEFENSIVE_SYSTEM_PREAMBLE,
    BaseThreatModelArchitecture,
    LLMThreatModelOutput,
    ThreatModelContext,
    aggregate_call_usage,
    convert_llm_output_to_proposal,
)
from src.data.ir_schema import ThreatModelProposal


class SinglePassArchitecture(BaseThreatModelArchitecture):
    """Arch 1: Single-pass structured threat modelling over SL5 + facility spec."""

    name = "arch1_single_pass"

    def run(
        self,
        ctx: ThreatModelContext,
        model: str,
        seed: int = 0,
        temperature: float = 0.3,
    ) -> ThreatModelProposal:
        prompt = (
            "Conduct a comprehensive whole-facility SL5 (OC5) threat model for the frontier AI "
            "facility specification below.\n\n"
            "## 1. Facility Architecture Specification (JSON)\n"
            f"```json\n{ctx.format_facility_json(include_existing_claims=False)}\n```\n\n"
            "## 2. SL5 Standard v0.1.4 Control Catalog (60 Controls)\n"
            f"{ctx.format_sl5_catalog()}\n\n"
            "## 3. RAND 38 Model-Weight Attack Vectors (MWAV-01 .. MWAV-38)\n"
            f"{ctx.format_rand_catalog()}\n\n"
            "## Instructions\n"
            "1. Identify ALL applicable RAND attack vectors (`MWAV-01`..`MWAV-38`), including both "
            "SL3-baseline vectors and OC4/OC5 nation-state vectors (TEMPEST/side-channel, supply-chain "
            "implants, physical intrusion, covert channels, AI self-exfiltration).\n"
            "2. Emit precise `control_claims` mapping ONLY controls present in `implemented_controls` "
            "to the specific RAND `MWAV-xx` vectors they genuinely mitigate, naming exact `target_asset_ids`, "
            "`target_zone_ids`, `stream`, and ALL required prerequisite `assumed_controls`.\n"
            "3. Inspect the facility specification closely for concrete vulnerabilities and violations — "
            "especially cross-stream interaction flaws (air-gap/data-diode leaks, OOB/DCIM bridges, "
            "ICD-705/TEMPEST/wireless/escort gaps, k=1 single-insider and k=2 collusion cutsets, "
            "uncapped inference APIs or AI sandbox egress, missing crypto/firmware/provenance checks, "
            "and personnel-stream control-plane weaknesses). Record every discovered weakness as an "
            "`identified_gap` with exact offending entity IDs, `streams_involved`, `is_cross_stream`, "
            "`cutset_k` (0, 1, or 2), and `recommended_sl5_controls`.\n"
            "4. Aim for high precision and high recall: do not fabricate control IDs or cross-domain "
            "claims that do not technically mitigate the cited vector."
        )

        with self.client.track_calls() as run_calls:
            resp = self.client.generate_structured(
                prompt=prompt,
                response_model=LLMThreatModelOutput,
                model=model,
                system_instruction=DEFENSIVE_SYSTEM_PREAMBLE,
                temperature=temperature,
                seed=seed,
                tag=f"{self.name}:{model}:seed{seed}",
            )

        usage = aggregate_call_usage(
            run_calls,
            extra={"architecture": self.name, "stages": 1},
        )
        return convert_llm_output_to_proposal(
            output=resp.parsed,
            architecture=self.name,
            model_name=model,
            seed=seed,
            usage=usage,
        )
