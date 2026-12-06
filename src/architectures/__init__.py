"""All 5 SL5-Verify threat-modelling architectures and Experiment 2 LLM-as-a-Judge baselines."""

from __future__ import annotations

from typing import Any, Optional

from src.architectures.base import (
    DEFENSIVE_SYSTEM_PREAMBLE,
    BaseThreatModelArchitecture,
    LLMControlClaim,
    LLMIdentifiedGap,
    LLMThreatModelOutput,
    ThreatModelContext,
    aggregate_call_usage,
    convert_llm_output_to_proposal,
    format_facility_for_audit,
)
from src.architectures.gen_critic import GenCriticArchitecture
from src.architectures.llm_judge import (
    INVARIANT_DETAILED_RUBRIC,
    BaseLLMJudge,
    LLMJudgeCoT,
    LLMJudgeStandard,
    evaluate_sabotage_suite,
)
from src.architectures.single_pass import SinglePassArchitecture
from src.architectures.stpa_sec import STPASecArchitecture
from src.architectures.stride_schema import STRIDESchemaArchitecture
from src.architectures.z3_hybrid import Z3HybridArchitecture
from src.llm.client import LLMClient

ARCHITECTURE_REGISTRY: dict[str, type[BaseThreatModelArchitecture]] = {
    SinglePassArchitecture.name: SinglePassArchitecture,
    STRIDESchemaArchitecture.name: STRIDESchemaArchitecture,
    STPASecArchitecture.name: STPASecArchitecture,
    GenCriticArchitecture.name: GenCriticArchitecture,
    Z3HybridArchitecture.name: Z3HybridArchitecture,
}


def get_architecture(
    name: str,
    client: LLMClient,
    verifier: Optional[Any] = None,
    max_rounds: Optional[int] = None,
) -> BaseThreatModelArchitecture:
    """Instantiate one of the 5 registered threat-modelling architectures by canonical name."""
    if name not in ARCHITECTURE_REGISTRY:
        raise KeyError(
            f"Unknown architecture {name!r}. Valid choices: {sorted(ARCHITECTURE_REGISTRY)}"
        )
    if name == Z3HybridArchitecture.name:
        kwargs: dict[str, Any] = {"client": client, "verifier": verifier}
        if max_rounds is not None:
            kwargs["max_rounds"] = max_rounds
        return Z3HybridArchitecture(**kwargs)
    if name == GenCriticArchitecture.name:
        kwargs = {"client": client}
        if max_rounds is not None:
            kwargs["max_rounds"] = max_rounds
        return GenCriticArchitecture(**kwargs)
    cls = ARCHITECTURE_REGISTRY[name]
    return cls(client=client)


__all__ = [
    "ARCHITECTURE_REGISTRY",
    "BaseLLMJudge",
    "BaseThreatModelArchitecture",
    "DEFENSIVE_SYSTEM_PREAMBLE",
    "GenCriticArchitecture",
    "INVARIANT_DETAILED_RUBRIC",
    "LLMControlClaim",
    "LLMIdentifiedGap",
    "LLMJudgeCoT",
    "LLMJudgeStandard",
    "LLMThreatModelOutput",
    "STPASecArchitecture",
    "STRIDESchemaArchitecture",
    "SinglePassArchitecture",
    "ThreatModelContext",
    "Z3HybridArchitecture",
    "aggregate_call_usage",
    "convert_llm_output_to_proposal",
    "evaluate_sabotage_suite",
    "format_facility_for_audit",
    "get_architecture",
]
