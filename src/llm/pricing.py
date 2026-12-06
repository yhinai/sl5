"""Published per-token USD pricing table for supported Gemini / Gemma models.

Notes:
- Rates are USD per 1,000,000 tokens (standard <=200k context tier for Gemini Developer API).
- On Gemini thinking models (2.5 Pro, 3.x Flash, etc.), `thoughts_token_count` is billed at
  the output token rate, so `estimate_cost_usd` charges `(output_tokens + thought_tokens)`
  at `output_per_1m_usd`.
- Open-weight Gemma models served via Gemini Developer API free/nominal tier are recorded
  at $0.00 API cost (with `is_open_weight=True` flagged so Pareto plots can distinguish
  open-weight vs. proprietary API spend transparently).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    model_id: str
    input_per_1m_usd: float
    output_per_1m_usd: float
    is_open_weight: bool = False
    supports_thinking: bool = False
    default_max_output_tokens: int = 8192
    tier: str = "standard"
    is_provisional_pricing: bool = False
    notes: str = ""


# Verified available models on this API key (Dec 2026)
MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-2.5-flash-lite": ModelPricing(
        model_id="gemini-2.5-flash-lite",
        input_per_1m_usd=0.10,
        output_per_1m_usd=0.40,
        supports_thinking=False,
        default_max_output_tokens=16384,
        tier="budget",
        notes="Gemini 2.5 Flash-Lite published standard tier",
    ),
    "gemini-2.5-flash": ModelPricing(
        model_id="gemini-2.5-flash",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        supports_thinking=True,
        default_max_output_tokens=16384,
        tier="balanced",
        notes="Gemini 2.5 Flash published standard tier",
    ),
    "gemini-2.5-pro": ModelPricing(
        model_id="gemini-2.5-pro",
        input_per_1m_usd=1.25,
        output_per_1m_usd=10.00,
        supports_thinking=True,
        default_max_output_tokens=24576,
        tier="frontier",
        notes="Gemini 2.5 Pro published <=200k context tier (thinking billed at output rate)",
    ),
    "gemma-4-31b-it": ModelPricing(
        model_id="gemma-4-31b-it",
        input_per_1m_usd=0.00,
        output_per_1m_usd=0.00,
        is_open_weight=True,
        supports_thinking=True,
        default_max_output_tokens=16384,
        tier="open-weight",
        notes="Open-weight Gemma 4 31B Instruct via Gemini API ($0 API list cost)",
    ),
    "gemma-4-26b-a4b-it": ModelPricing(
        model_id="gemma-4-26b-a4b-it",
        input_per_1m_usd=0.00,
        output_per_1m_usd=0.00,
        is_open_weight=True,
        supports_thinking=True,
        default_max_output_tokens=16384,
        tier="open-weight",
        notes="Open-weight Gemma 4 26B-A4B MoE Instruct via Gemini API ($0 API list cost)",
    ),
    "gemini-3.1-flash-lite": ModelPricing(
        model_id="gemini-3.1-flash-lite",
        input_per_1m_usd=0.10,
        output_per_1m_usd=0.40,
        supports_thinking=True,
        default_max_output_tokens=8192,
        tier="budget",
        notes="Gemini 3.1 Flash-Lite estimated flash-lite tier",
    ),
    "gemini-3.5-flash-lite": ModelPricing(
        model_id="gemini-3.5-flash-lite",
        input_per_1m_usd=0.10,
        output_per_1m_usd=0.40,
        supports_thinking=True,
        default_max_output_tokens=8192,
        tier="budget",
        notes="Gemini 3.5 Flash-Lite estimated flash-lite tier",
    ),
    "gemini-3.5-flash": ModelPricing(
        model_id="gemini-3.5-flash",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        supports_thinking=True,
        default_max_output_tokens=16384,
        tier="balanced-nextgen",
        notes="Gemini 3.5 Flash estimated flash tier",
    ),
    "gemini-3.6-flash": ModelPricing(
        model_id="gemini-3.6-flash",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        supports_thinking=True,
        default_max_output_tokens=16384,
        tier="balanced-nextgen",
        notes="Gemini 3.6 Flash estimated flash tier",
    ),
    "gemini-3.7-flash": ModelPricing(
        model_id="gemini-3.7-flash",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        supports_thinking=True,
        default_max_output_tokens=16384,
        tier="balanced-nextgen",
        notes="Gemini 3.7 Flash estimated flash tier",
    ),
    "gemini-3.8-flash": ModelPricing(
        model_id="gemini-3.8-flash",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        supports_thinking=True,
        default_max_output_tokens=16384,
        tier="balanced-nextgen",
        is_provisional_pricing=True,
        notes="Gemini 3.8 Flash estimated flash tier (provisional)",
    ),
    "gemini-4-neon": ModelPricing(
        model_id="gemini-4-neon",
        input_per_1m_usd=1.25,
        output_per_1m_usd=10.00,
        supports_thinking=True,
        default_max_output_tokens=32768,
        tier="frontier-gen4",
        is_provisional_pricing=True,
        notes="Gemini 4 Neon (1M ctx, 65k out, thinking=True); provisional frontier-tier rate estimate (report exact token counts alongside USD)",
    ),
    "gemini-4-hydrogen": ModelPricing(
        model_id="gemini-4-hydrogen",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        supports_thinking=True,
        default_max_output_tokens=24576,
        tier="fast-gen4",
        is_provisional_pricing=True,
        notes="Gemini 4 Hydrogen (1M ctx, 65k out, thinking=True); provisional flash-tier rate estimate (report exact token counts alongside USD)",
    ),
    "gemini-4-argon": ModelPricing(
        model_id="gemini-4-argon",
        input_per_1m_usd=0.50,
        output_per_1m_usd=4.00,
        supports_thinking=True,
        default_max_output_tokens=24576,
        tier="balanced-gen4",
        is_provisional_pricing=True,
        notes="Gemini 4 Argon (1M ctx, 32k out, thinking=True); provisional mid-tier rate estimate (report exact token counts alongside USD)",
    ),
    "gemini-4-carbon": ModelPricing(
        model_id="gemini-4-carbon",
        input_per_1m_usd=1.25,
        output_per_1m_usd=10.00,
        supports_thinking=True,
        default_max_output_tokens=24576,
        tier="frontier-gen4",
        is_provisional_pricing=True,
        notes="Gemini 4 Carbon (1M ctx, 32k out, thinking=True); provisional frontier-tier rate estimate (report exact token counts alongside USD)",
    ),
}

DEFAULT_FALLBACK_PRICING = ModelPricing(
    model_id="unknown",
    input_per_1m_usd=0.30,
    output_per_1m_usd=2.50,
    notes="Fallback flash-tier estimate for unlisted model IDs",
)


def normalize_model_id(model: str) -> str:
    """Strip optional `models/` prefix from Gemini API model identifiers."""
    return model.removeprefix("models/").strip()


def get_model_pricing(model: str) -> ModelPricing:
    """Return pricing entry for `model`, falling back cleanly if unlisted."""
    key = normalize_model_id(model)
    return MODEL_PRICING.get(key, DEFAULT_FALLBACK_PRICING)


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    output_tokens: int,
    thought_tokens: int = 0,
) -> float:
    """Compute estimated USD cost for a single LLM invocation."""
    pricing = get_model_pricing(model)
    billed_output = max(0, output_tokens) + max(0, thought_tokens)
    billed_input = max(0, prompt_tokens)
    cost = (
        billed_input * pricing.input_per_1m_usd
        + billed_output * pricing.output_per_1m_usd
    ) / 1_000_000.0
    return round(cost, 8)
