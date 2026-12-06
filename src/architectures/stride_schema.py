"""Architecture 2 (`arch2_stride_schema`): Structured STRIDE Per-Component Decomposition.

Two-stage structured threat modelling architecture:
- Stage 1: Systematically decomposes the facility across components (assets, zones, dataflows)
  using all 6 STRIDE categories (Spoofing, Tampering, Repudiation, Information Disclosure,
  Denial of Service, Elevation of Privilege).
- Stage 2: Synthesizes the per-component STRIDE checklist into canonical SL5 control-to-vector
  claims and prioritized single-stream / cross-stream gaps (`ThreatModelProposal`).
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

STRIDECategory = Literal[
    "Spoofing",
    "Tampering",
    "Repudiation",
    "Information Disclosure",
    "Denial of Service",
    "Elevation of Privilege",
]


class STRIDEFinding(BaseModel):
    """Single per-component STRIDE checklist entry."""

    finding_id: str = Field(description="Unique ID, e.g. 'STRIDE-01'.")
    component_id: str = Field(description="Exact asset_id, flow_id, zone_id, or actor_id inspected.")
    component_type: Literal["asset", "dataflow", "zone", "actor"]
    stride_category: STRIDECategory
    streams_affected: list[SL5StreamLiteral]
    threat_description: str = Field(description="Concrete threat mechanism on this component.")
    is_mitigated_in_spec: bool = Field(
        description="True if existing facility properties and implemented controls fully mitigate this threat; False if a gap exists."
    )
    affected_mwav_ids: list[str] = Field(
        default_factory=list,
        description="Applicable RAND MWAV-xx IDs.",
    )
    mitigating_sl5_controls: list[str] = Field(
        default_factory=list,
        description="Implemented SL5 control IDs mitigating this finding (or recommended controls if unmitigated).",
    )
    severity: Literal["critical", "high", "medium"] = "high"


class STRIDEChecklistOutput(BaseModel):
    """Stage 1 structured STRIDE checklist across facility components and boundary flows."""

    components_reviewed: list[str] = Field(
        description="List of all asset_ids, zone_ids, and boundary flow_ids reviewed."
    )
    findings: list[STRIDEFinding] = Field(
        description="Per-component STRIDE findings covering all 6 STRIDE categories."
    )


class STRIDESchemaArchitecture(BaseThreatModelArchitecture):
    """Arch 2: Structured STRIDE per-component checklist decomposition + synthesis."""

    name = "arch2_stride_schema"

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

        # Stage 1: Per-component STRIDE checklist
        stage1_prompt = (
            "Perform Stage 1 of a Structured STRIDE Per-Component Threat Model on the SL5 frontier "
            "AI facility below.\n\n"
            "## Facility Architecture Specification (JSON)\n"
            f"```json\n{facility_json}\n```\n\n"
            "## SL5 Standard v0.1.4 Control Catalog\n"
            f"{sl5_catalog}\n\n"
            "## RAND 38 Model-Weight Attack Vectors\n"
            f"{rand_catalog}\n\n"
            "## Stage 1 Instructions (Per-Component STRIDE Decomposition)\n"
            "Systematically walk through EVERY major asset, trust-boundary dataflow, SCIF/TEMPEST "
            "zone, and privileged actor in the facility. For each component, evaluate all 6 STRIDE "
            "categories:\n"
            "- **Spoofing** (credential compromise, unvetted/stale accounts, hardware/firmware impersonation)\n"
            "- **Tampering** (unsigned code, unverified firmware, supply-chain/physical media tampering, diode reversal)\n"
            "- **Repudiation** (unscreened guard flows, missing dual-auth accountability, unmonitored insider ops)\n"
            "- **Information Disclosure** (weight exfiltration paths, TEMPEST/RF/acoustic leaks, uncapped inference API, unencrypted transit/rest)\n"
            "- **Denial of Service** (DCIM/cooling/OOB bridges or disruption weakening enclave isolation)\n"
            "- **Elevation of Privilege** (k=1 single-insider privilege concentration, k=2 collusion, unescorted SCIF access, AI sandbox escape)\n\n"
            "For each concrete finding, mark `is_mitigated_in_spec` accurately based on the JSON fields "
            "(do not assume a control is enforced if the facility JSON shows a missing property or missing control)."
        )

        with self.client.track_calls() as run_calls:
            s1_resp = self.client.generate_structured(
                prompt=stage1_prompt,
                response_model=STRIDEChecklistOutput,
                model=model,
                system_instruction=DEFENSIVE_SYSTEM_PREAMBLE,
                temperature=temperature,
                seed=seed,
                tag=f"{self.name}:stage1_stride:{model}:seed{seed}",
            )

            stride_summary = (
                json.dumps(s1_resp.parsed.model_dump(mode="json"), indent=2, ensure_ascii=True)
                if s1_resp.parsed is not None
                else s1_resp.raw_text[:6000]
            )

            # Stage 2: Consolidate STRIDE checklist into canonical SL5/RAND ThreatModelProposal
            stage2_prompt = (
                "Perform Stage 2: Synthesize your per-component STRIDE checklist below into the final "
                "whole-facility SL5/RAND threat model output.\n\n"
                "## Facility Architecture Specification (JSON)\n"
                f"```json\n{facility_json}\n```\n\n"
                "## Stage 1 Per-Component STRIDE Checklist\n"
                f"```json\n{stride_summary}\n```\n\n"
                "## SL5 Control Catalog (Reference)\n"
                f"{sl5_catalog}\n\n"
                "## RAND 38 Attack Vectors (Reference)\n"
                f"{rand_catalog}\n\n"
                "## Stage 2 Instructions\n"
                "1. Aggregate all applicable RAND vectors (`MWAV-01`..`MWAV-38`) from your STRIDE checklist "
                "into `identified_vectors`.\n"
                "2. Convert mitigated STRIDE findings into strict `control_claims` (ONLY citing controls "
                "present in `implemented_controls`, with exact `target_asset_ids`, `target_zone_ids`, "
                "`stream`, and prerequisite `assumed_controls`). Ensure every claimed control technically "
                "matches the domain of its `target_vector_id`.\n"
                "3. Convert every unmitigated STRIDE finding (`is_mitigated_in_spec=false`) and any "
                "cross-component interactions (e.g., multi-hop dataflow egress, k=1/k=2 insider collusion, "
                "supply-chain/personnel dependencies) into explicit `identified_gaps` with exact entity IDs, "
                "`streams_involved`, `is_cross_stream`, `cutset_k`, and `recommended_sl5_controls`."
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
                "stride_findings_count": len(s1_resp.parsed.findings) if s1_resp.parsed else 0,
                "stride_components_reviewed": (
                    len(s1_resp.parsed.components_reviewed) if s1_resp.parsed else 0
                ),
            },
        )
        return convert_llm_output_to_proposal(
            output=s2_resp.parsed,
            architecture=self.name,
            model_name=model,
            seed=seed,
            usage=usage,
        )
