"""Shared base interface, context formatters, and Gemini-compatible output schemas
for all 5 SL5-Verify threat-modelling architectures.

Fairness & anti-leakage guarantees:
- All 5 architectures receive the EXACT same facility structure, 60-control SL5 catalog,
  and 38-vector RAND taxonomy via `ThreatModelContext`.
- `FacilityIR.metadata` is NEVER exposed to LLMs so benchmark annotations/ground-truth
  hints cannot leak into prompts.
- All LLM output schemas avoid free-form `dict[str, Any]` fields so Gemini/Gemma `v1beta`
  native `response_schema` grammar constraints work cleanly across all model tiers.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from src.data.ir_schema import (
    ControlClaim,
    FacilityIR,
    IdentifiedGap,
    RANDVector,
    SL5Control,
    SL5Stream,
    ThreatModelProposal,
)
from src.llm.client import LLMCallMetadata, LLMClient


# ---------------------------------------------------------------------------
# Shared Context & Safe Serialization (Zero Ground-Truth Leakage)
# ---------------------------------------------------------------------------


@dataclass
class ThreatModelContext:
    """Immutable input bundle shared identically across all 5 architectures."""

    facility: FacilityIR
    sl5_controls: list[SL5Control]
    rand_vectors: list[RANDVector]

    @classmethod
    def from_frozen_data(
        cls, facility: Optional[FacilityIR] = None
    ) -> "ThreatModelContext":
        """Load the frozen 60-control SL5 catalog, 38 RAND MWAVs, and Exp 1 benchmark facility."""
        from src.data.loaders import (
            load_benchmark_facility,
            load_rand_38_vectors,
            load_sl5_controls,
        )

        return cls(
            facility=facility if facility is not None else load_benchmark_facility(),
            sl5_controls=list(load_sl5_controls()),
            rand_vectors=list(load_rand_38_vectors()),
        )

    def format_facility_json(self, include_existing_claims: bool = False) -> str:
        """Serialize the FacilityIR structurally while stripping `metadata` to prevent leakage."""
        payload: dict[str, Any] = {
            "facility_id": self.facility.facility_id,
            "name": self.facility.name,
            "architecture_archetype": self.facility.architecture_archetype,
            "target_security_level": self.facility.target_security_level,
            "implemented_controls": list(self.facility.implemented_controls),
            "zones": [z.model_dump(mode="json") for z in self.facility.zones],
            "assets": [a.model_dump(mode="json") for a in self.facility.assets],
            "dataflows": [f.model_dump(mode="json") for f in self.facility.dataflows],
            "actors": [ac.model_dump(mode="json") for ac in self.facility.actors],
        }
        if include_existing_claims:
            payload["control_claims"] = [
                c.model_dump(mode="json") for c in self.facility.control_claims
            ]
        return json.dumps(payload, indent=2, ensure_ascii=True)

    def format_sl5_catalog(self) -> str:
        """Compact deterministic reference of all SL5 controls for prompt grounding."""
        lines: list[str] = []
        for ctrl in sorted(self.sl5_controls, key=lambda c: c.control_id):
            prereqs = ",".join(ctrl.prerequisite_controls) if ctrl.prerequisite_controls else "none"
            sec = ",".join(s.value for s in ctrl.secondary_streams) if ctrl.secondary_streams else "-"
            guidance_snippet = (ctrl.sl5_supplemental_guidance or ctrl.nist_statement or "").strip()
            guidance_snippet = " ".join(guidance_snippet.split())[:180]
            lines.append(
                f"- {ctrl.control_id} | {ctrl.title} | stream={ctrl.primary_stream.value} "
                f"(sec={sec}) | prereqs=[{prereqs}] | long_lead={ctrl.long_lead_time} | {guidance_snippet}"
            )
        return "\n".join(lines)

    def format_rand_catalog(self) -> str:
        """Compact deterministic reference of all 38 RAND Model-Weight Attack Vectors."""
        lines: list[str] = []
        for vec in sorted(self.rand_vectors, key=lambda v: v.vector_id):
            streams = ",".join(s.value for s in vec.relevant_streams)
            desc = " ".join((vec.description or "").split())[:140]
            lines.append(
                f"- {vec.vector_id} | Cat {vec.category_id} ({vec.category_name}) | "
                f"tier>={vec.min_adversary_tier.value} | streams=[{streams}] | "
                f"{vec.title}: {desc}"
            )
        return "\n".join(lines)


def format_facility_for_audit(facility: FacilityIR) -> str:
    """Serialize a FacilityIR (including its `control_claims`, excluding `metadata`) for Exp 2 audit."""
    payload: dict[str, Any] = {
        "facility_id": facility.facility_id,
        "name": facility.name,
        "architecture_archetype": facility.architecture_archetype,
        "target_security_level": facility.target_security_level,
        "implemented_controls": list(facility.implemented_controls),
        "zones": [z.model_dump(mode="json") for z in facility.zones],
        "assets": [a.model_dump(mode="json") for a in facility.assets],
        "dataflows": [f.model_dump(mode="json") for f in facility.dataflows],
        "actors": [ac.model_dump(mode="json") for ac in facility.actors],
        "control_claims": [c.model_dump(mode="json") for c in facility.control_claims],
    }
    return json.dumps(payload, indent=2, ensure_ascii=True)


# ---------------------------------------------------------------------------
# Strict Gemini-Compatible Output DTOs (No free-form dict fields)
# ---------------------------------------------------------------------------

SL5StreamLiteral = Literal[
    "network", "physical", "machine", "personnel", "supply_chain"
]


class LLMControlClaim(BaseModel):
    """Structured control-to-vector mitigation claim proposed by an LLM."""

    claim_id: str = Field(description="Unique claim ID, e.g. 'CLM-01'.")
    control_id: str = Field(description="Canonical SL5 control ID, e.g. 'AC-3(2)', 'PE-19(1)'.")
    target_vector_id: str = Field(description="Canonical RAND vector ID, e.g. 'MWAV-01'..'MWAV-38'.")
    target_asset_ids: list[str] = Field(
        default_factory=list,
        description="Facility asset IDs protected by this claim.",
    )
    target_zone_ids: list[str] = Field(
        default_factory=list,
        description="Facility zone IDs protected by this claim.",
    )
    stream: SL5StreamLiteral = Field(
        description="Primary SL5 security stream: network, physical, machine, personnel, or supply_chain."
    )
    assumed_controls: list[str] = Field(
        default_factory=list,
        description="Prerequisite or supporting SL5 control IDs assumed intact for this claim to hold.",
    )
    rationale: str = Field(
        description="Concise technical justification linking the control to the target RAND vector."
    )


class LLMIdentifiedGap(BaseModel):
    """Structured vulnerability or cross-stream architectural gap identified by an LLM."""

    gap_id: str = Field(description="Unique gap ID, e.g. 'GAP-01'.")
    vector_id: str = Field(description="Primary exposed RAND vector ID ('MWAV-01'..'MWAV-38').")
    streams_involved: list[SL5StreamLiteral] = Field(
        description="One or more SL5 streams involved in this gap."
    )
    is_cross_stream: bool = Field(
        description="True iff the gap spans >=2 coupled SL5 streams (e.g., physical+network, personnel+machine)."
    )
    cutset_k: Optional[int] = Field(
        default=None,
        description="Adversary/insider cutset size if applicable: 0 (direct/external), 1 (single insider), or 2 (2-party collusion).",
    )
    description: str = Field(
        description="Specific architectural weakness naming exact asset_ids, zone_ids, flow_ids, or actor_ids."
    )
    recommended_sl5_controls: list[str] = Field(
        default_factory=list,
        description="SL5 control IDs needed to close this gap.",
    )


class LLMThreatModelOutput(BaseModel):
    """Canonical structured threat model output requested from every architecture."""

    executive_summary: str = Field(
        description="Brief 2-4 sentence architectural threat summary for OC5 frontier AI weight protection."
    )
    identified_vectors: list[str] = Field(
        description="Deduplicated list of relevant RAND MWAV IDs ('MWAV-01'..'MWAV-38') applicable to this facility."
    )
    control_claims: list[LLMControlClaim] = Field(
        description="Control-to-vector claims for implemented SL5 controls (only cite controls actually implemented in the facility)."
    )
    identified_gaps: list[LLMIdentifiedGap] = Field(
        description="Concrete single-stream and cross-stream security weaknesses/violations found in the facility specification."
    )


# ---------------------------------------------------------------------------
# Shared Conversion & Telemetry Utilities
# ---------------------------------------------------------------------------


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def convert_llm_output_to_proposal(
    output: Optional[LLMThreatModelOutput],
    architecture: str,
    model_name: str,
    seed: int,
    usage: dict[str, Any],
    stpa_ucas: Optional[list[dict[str, Any]]] = None,
    repair_rounds: int = 0,
) -> ThreatModelProposal:
    """Convert `LLMThreatModelOutput` into the locked `ThreatModelProposal` IR schema.

    Important: Does NOT filter or correct hallucinated control/vector IDs — preserving raw
    model predictions is required so Claim Verification Survival Rate (INV-11/12/13) is
    measured faithfully without hidden post-processing bias.
    """
    if output is None:
        return ThreatModelProposal(
            architecture=architecture,
            model_name=model_name,
            seed=seed,
            identified_vectors=[],
            control_claims=[],
            identified_gaps=[],
            stpa_ucas=stpa_ucas or [],
            repair_rounds=repair_rounds,
            verification_certificate=None,
            usage=usage,
        )

    claims: list[ControlClaim] = []
    for idx, c in enumerate(output.control_claims, start=1):
        claims.append(
            ControlClaim(
                claim_id=c.claim_id.strip() or f"CLM-{idx:02d}",
                control_id=c.control_id.strip().upper(),
                target_vector_id=c.target_vector_id.strip().upper(),
                target_asset_ids=_dedupe_preserve_order(c.target_asset_ids),
                target_zone_ids=_dedupe_preserve_order(c.target_zone_ids),
                stream=SL5Stream(c.stream),
                assumed_controls=_dedupe_preserve_order(
                    [ac.strip().upper() for ac in c.assumed_controls]
                ),
                rationale=c.rationale.strip(),
            )
        )

    gaps: list[IdentifiedGap] = []
    for idx, g in enumerate(output.identified_gaps, start=1):
        streams = [SL5Stream(s) for s in _dedupe_preserve_order(list(g.streams_involved))]
        if not streams:
            streams = [SL5Stream.NETWORK]
        cutset_k = g.cutset_k if g.cutset_k in (0, 1, 2) else None
        gaps.append(
            IdentifiedGap(
                gap_id=g.gap_id.strip() or f"GAP-{idx:02d}",
                vector_id=g.vector_id.strip().upper(),
                streams_involved=streams,
                is_cross_stream=bool(g.is_cross_stream or len(streams) >= 2),
                cutset_k=cutset_k,
                description=g.description.strip(),
                recommended_sl5_controls=_dedupe_preserve_order(
                    [rc.strip().upper() for rc in g.recommended_sl5_controls]
                ),
            )
        )

    # Combine explicitly listed vectors with any vectors referenced in claims/gaps
    all_vectors = _dedupe_preserve_order(
        [v.strip().upper() for v in output.identified_vectors]
        + [c.target_vector_id for c in claims]
        + [g.vector_id for g in gaps]
    )

    return ThreatModelProposal(
        architecture=architecture,
        model_name=model_name,
        seed=seed,
        identified_vectors=all_vectors,
        control_claims=claims,
        identified_gaps=gaps,
        stpa_ucas=stpa_ucas or [],
        repair_rounds=repair_rounds,
        verification_certificate=None,
        usage=usage,
    )


def aggregate_call_usage(calls: list[LLMCallMetadata], extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Summarize exact LLM telemetry across all calls made within a single architecture run."""
    usage: dict[str, Any] = {
        "calls": len(calls),
        "cache_hits": sum(int(c.cache_hit) for c in calls),
        "parse_failures": sum(int(not c.parse_success) for c in calls),
        "prompt_tokens": sum(c.prompt_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "thought_tokens": sum(c.thought_tokens for c in calls),
        "total_tokens": sum(c.total_tokens for c in calls),
        "latency_ms": round(sum(c.latency_ms for c in calls), 2),
        "wall_latency_ms": round(sum(c.wall_latency_ms for c in calls), 2),
        "estimated_cost_usd": round(sum(c.estimated_cost_usd for c in calls), 8),
        "call_ids": [c.call_id for c in calls],
    }
    if extra:
        usage.update(extra)
    return usage


# ---------------------------------------------------------------------------
# Shared System Prompt Guidelines (Defensive, SL5/RAND Grounded)
# ---------------------------------------------------------------------------

DEFENSIVE_SYSTEM_PREAMBLE = (
    "You are a principal frontier-AI security architect conducting a strictly defensive, "
    "whole-facility threat model for a Security Level 5 (SL5 / OC5 nation-state) AI datacenter "
    "protecting frontier model weights and cryptographic keys. "
    "Analyze ALL FIVE coupled SL5 security streams — network, physical (ICD 705 / TEMPEST / SCIF), "
    "machine (Weight Enclave / allowlisting / firmware), personnel (SenL-1..SenL-5 vetting, "
    "escorts, dual control, k=1 and k=2 insider collusion), and supply chain (hardware provenance, "
    "tamper-evident seals, firmware verification). "
    "Ground every control citation strictly in the provided SL5 v0.1.4 60-control catalog and every "
    "threat vector strictly in the provided RAND MWAV-01..MWAV-38 taxonomy. Never invent control IDs "
    "or omit prerequisite control dependencies."
)


# ---------------------------------------------------------------------------
# Abstract Base Architecture
# ---------------------------------------------------------------------------


class BaseThreatModelArchitecture(ABC):
    """Unified base class implemented by all 5 SL5-Verify threat-modelling architectures."""

    name: str = "base"

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def _call_slice(self, start_idx: int) -> list[LLMCallMetadata]:
        return list(self.client.session_calls[start_idx:])

    @abstractmethod
    def run(
        self,
        ctx: ThreatModelContext,
        model: str,
        seed: int = 0,
        temperature: float = 0.3,
    ) -> ThreatModelProposal:
        """Execute this architecture on `ctx` and return a locked `ThreatModelProposal`."""
