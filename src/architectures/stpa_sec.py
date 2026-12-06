"""Architecture 3 (`arch3_stpa_sec`): STPA-Sec Control-Loop Threat Modelling Planner.

Implements the canonical 4-step STPA-Sec systems-theoretic security methodology
(Young & Leveson, 2014; Leveson & Thomas, 2018) across all 5 coupled SL5 streams:
- Stage 1:
  * Step 1: Define unacceptable system-level Losses and Hazards.
  * Step 2: Model the hierarchical whole-facility control structure (human, software,
    hardware diode, SCIF physical, and supply-chain controllers).
  * Step 3: Identify Unsafe/Insecure Control Actions (UCAs) across the 4 STPA types
    (`not_provided`, `provided_unsafe`, `wrong_timing_or_order`,
    `stopped_too_soon_or_applied_too_long`) and trace causal loss scenarios.
- Stage 2:
  * Step 4: Map UCAs and causal loss scenarios into canonical SL5 control-to-vector
    claims and prioritized cross-stream gaps (`ThreatModelProposal`), attaching all
    structured UCAs in `ThreatModelProposal.stpa_ucas`.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

from src.architectures.base import (
    DEFENSIVE_SYSTEM_PREAMBLE,
    BaseThreatModelArchitecture,
    LLMThreatModelOutput,
    SL5StreamLiteral,
    ThreatModelContext,
    aggregate_call_usage,
    convert_llm_output_to_proposal,
)
from src.data.ir_schema import ThreatModelProposal

STPAUCAType = Literal[
    "not_provided",
    "provided_unsafe",
    "wrong_timing_or_order",
    "stopped_too_soon_or_applied_too_long",
]


class STPALoss(BaseModel):
    loss_id: str = Field(description="e.g. 'L-1'")
    title: str
    description: str


class STPAHazard(BaseModel):
    hazard_id: str = Field(description="e.g. 'H-1'")
    linked_loss_ids: list[str]
    streams_involved: list[SL5StreamLiteral]
    description: str


class STPAUnsafeControlAction(BaseModel):
    uca_id: str = Field(description="e.g. 'UCA-01'")
    controller: str = Field(
        description="Controller entity (actor_id, cross_domain_guard, data_diode, HSM, physical escort, vendor pipeline)."
    )
    control_action: str = Field(
        description="Specific control action (e.g., screen egress, enforce dual-auth, revoke credentials, verify firmware, enforce TEMPEST/escort)."
    )
    uca_type: STPAUCAType
    hazard_ids: list[str]
    streams_involved: list[SL5StreamLiteral]
    causal_scenario: str = Field(
        description="Concrete causal scenario referencing exact facility asset_ids, flow_ids, zone_ids, or actor_ids."
    )
    linked_mwav_ids: list[str] = Field(default_factory=list)
    violated_in_current_spec: bool = Field(
        description="True if this UCA is currently possible/unmitigated in the provided facility JSON."
    )
    recommended_sl5_controls: list[str] = Field(default_factory=list)


class STPASecAnalysisOutput(BaseModel):
    """Stage 1 STPA-Sec 4-step control-theoretic security analysis."""

    losses: list[STPALoss]
    hazards: list[STPAHazard]
    unsafe_control_actions: list[STPAUnsafeControlAction]


class STPASecArchitecture(BaseThreatModelArchitecture):
    """Arch 3: STPA-Sec control-loop planner across cyber/physical/machine/personnel/supply-chain."""

    name = "arch3_stpa_sec"

    def run(
        self,
        ctx: ThreatModelContext,
        model: str,
        seed: int = 0,
        temperature: float = 0.3,
    ) -> ThreatModelProposal:
        facility_json = ctx.format_facility_json(include_existing_claims=False)
        sl5_catalog = ctx.format_sl5_catalog()
        rand_catalog = ctx.format_rand_catalog()

        # Stage 1: STPA-Sec Steps 1-3 (Losses -> Hazards -> UCAs & Causal Loss Scenarios)
        stage1_prompt = (
            "Apply the **STPA-Sec** (Systems-Theoretic Process Analysis for Security) methodology "
            "to the SL5 frontier AI facility below. Unlike component-only checklists, STPA-Sec "
            "explicitly hunts for **unsafe cross-stream interactions** where individually functioning "
            "controls fail due to missing feedback, broken trust assumptions, or multi-party collusion.\n\n"
            "## Facility Architecture Specification (JSON)\n"
            f"```json\n{facility_json}\n```\n\n"
            "## SL5 Standard v0.1.4 Control Catalog\n"
            f"{sl5_catalog}\n\n"
            "## RAND 38 Model-Weight Attack Vectors\n"
            f"{rand_catalog}\n\n"
            "## Stage 1 Instructions (STPA-Sec Control-Loop Analysis)\n"
            "1. **Losses (`losses`):** Define core OC5 losses (model weight exfiltration, key compromise, "
            "enclave integrity subversion, autonomous AI self-exfiltration).\n"
            "2. **System-Level Hazards (`hazards`):** Define hazardous facility states across all 5 SL5 "
            "streams (`network`, `physical`, `machine`, `personnel`, `supply_chain`).\n"
            "3. **Unsafe Control Actions (`unsafe_control_actions`):** Analyze key control loops "
            "(data-diode directionality, cross-domain guard screening, inference API bandwidth capping, "
            "ICD-705/TEMPEST/RF/conduit/escort enforcement, dual-authorization & k=1/k=2 insider "
            "separation, credential revocation AC-2(13), code allowlisting CM-7(5), firmware/supply-chain "
            "provenance SR-9/SR-10/SR-11/SR-13, AI sandbox confinement). Classify each UCA using the "
            "4 STPA categories (`not_provided`, `provided_unsafe`, `wrong_timing_or_order`, "
            "`stopped_too_soon_or_applied_too_long`) and write a concrete causal scenario citing exact "
            "JSON entity IDs. Mark `violated_in_current_spec=true` whenever the JSON specification fails "
            "to block that UCA."
        )

        with self.client.track_calls() as run_calls:
            s1_resp = self.client.generate_structured(
                prompt=stage1_prompt,
                response_model=STPASecAnalysisOutput,
                model=model,
                system_instruction=DEFENSIVE_SYSTEM_PREAMBLE,
                temperature=temperature,
                seed=seed,
                tag=f"{self.name}:stage1_stpa:{model}:seed{seed}",
            )

            stpa_ucas_dicts: list[dict[str, object]] = []
            if s1_resp.parsed is not None:
                stpa_ucas_dicts = [
                    uca.model_dump(mode="json")
                    for uca in s1_resp.parsed.unsafe_control_actions
                ]
                stpa_json = json.dumps(
                    s1_resp.parsed.model_dump(mode="json"), indent=2, ensure_ascii=True
                )
            else:
                stpa_json = s1_resp.raw_text[:6000]

            # Stage 2: Translate STPA-Sec control-loop findings into canonical SL5/RAND proposal
            stage2_prompt = (
                "Synthesize your STPA-Sec control-loop analysis below into the canonical whole-facility "
                "SL5/RAND threat model output.\n\n"
                "## Facility Architecture Specification (JSON)\n"
                f"```json\n{facility_json}\n```\n\n"
                "## Stage 1 STPA-Sec Losses, Hazards & Unsafe Control Actions\n"
                f"```json\n{stpa_json}\n```\n\n"
                "## SL5 Control Catalog (Reference)\n"
                f"{sl5_catalog}\n\n"
                "## RAND 38 Attack Vectors (Reference)\n"
                f"{rand_catalog}\n\n"
                "## Stage 2 Instructions\n"
                "1. Populate `identified_vectors` with all applicable RAND `MWAV-01`..`MWAV-38` vectors "
                "surfaced across your STPA-Sec control loops.\n"
                "2. Populate `control_claims` ONLY for controls actually present in `implemented_controls`, "
                "linking each control to valid `MWAV-xx` vectors in its domain and listing all prerequisite "
                "`assumed_controls` needed for the control loop to remain closed.\n"
                "3. Convert every UCA with `violated_in_current_spec=true` (and every cross-stream feedback "
                "or k=1/k=2 insider collusion failure) into a concrete `identified_gap` specifying exact "
                "entity IDs, `streams_involved`, `is_cross_stream`, `cutset_k`, and `recommended_sl5_controls`."
            )

            s2_resp = self.client.generate_structured(
                prompt=stage2_prompt,
                response_model=LLMThreatModelOutput,
                model=model,
                system_instruction=DEFENSIVE_SYSTEM_PREAMBLE,
                temperature=temperature,
                seed=seed,
                tag=f"{self.name}:stage2_synth:{model}:seed{seed}",
            )

        usage = aggregate_call_usage(
            run_calls,
            extra={
                "architecture": self.name,
                "stages": 2,
                "stpa_losses_count": len(s1_resp.parsed.losses) if s1_resp.parsed else 0,
                "stpa_hazards_count": len(s1_resp.parsed.hazards) if s1_resp.parsed else 0,
                "stpa_ucas_count": len(stpa_ucas_dicts),
            },
        )
        return convert_llm_output_to_proposal(
            output=s2_resp.parsed,
            architecture=self.name,
            model_name=model,
            seed=seed,
            usage=usage,
            stpa_ucas=stpa_ucas_dicts,
        )
