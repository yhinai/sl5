"""Unit, anti-leakage, and live end-to-end smoke tests for `src/llm/` and `src/architectures/`."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# Ensure repo root is importable regardless of whether pytest is invoked directly or via `python -m pytest`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
from pydantic import BaseModel

from src.architectures import (
    ARCHITECTURE_REGISTRY,
    GenCriticArchitecture,
    LLMJudgeCoT,
    LLMJudgeStandard,
    SinglePassArchitecture,
    STPASecArchitecture,
    STRIDESchemaArchitecture,
    ThreatModelContext,
    Z3HybridArchitecture,
    evaluate_sabotage_suite,
    format_facility_for_audit,
    get_architecture,
)
from src.data.ir_schema import (
    Actor,
    AdversaryTier,
    Asset,
    AssetSensitivity,
    AssetType,
    ControlClaim,
    Dataflow,
    DataflowDirection,
    DataflowMechanism,
    FacilityIR,
    InvariantCategory,
    RANDVector,
    SabotageTestCase,
    SenLTier,
    SL5Control,
    SL5Stream,
    ThreatModelProposal,
    VerificationCertificate,
    WitnessViolation,
    Zone,
    ZoneTier,
)
from src.llm import (
    LLMClient,
    RawBackendOutput,
    estimate_cost_usd,
    extract_json_payload,
    sanitize_error_message,
)


class _DummyOutput(BaseModel):
    verdict: str
    score: int
    items: list[str]


# ---------------------------------------------------------------------------
# Fixtures: Minimal Valid FacilityIR + Catalogs for Unit & Smoke Tests
# ---------------------------------------------------------------------------


def _sample_facility() -> FacilityIR:
    return FacilityIR(
        facility_id="FAC-SMOKE-01",
        name="Reference SL5 Enclave Smoke Facility",
        architecture_archetype="sl5_weight_enclave_training",
        target_security_level="SL5",
        zones=[
            Zone(
                zone_id="Z-SCIF",
                name="Weight Enclave SCIF",
                tier=ZoneTier.SCIF_WEIGHT_ENCLAVE,
                icd705_compliant=True,
                tempest_shielded=True,
                acoustic_attenuated=True,
                wireless_prohibited=True,
                air_gapped=True,
                min_senl_required=SenLTier.SENL_4,
                controls_applied=["PE-3", "PE-19(1)", "SC-15(3)"],
            ),
            Zone(
                zone_id="Z-CORP",
                name="Corporate LAN",
                tier=ZoneTier.CORPORATE_LAN,
                min_senl_required=SenLTier.SENL_1,
            ),
        ],
        assets=[
            Asset(
                asset_id="A-GPU-01",
                name="Weight Training Cluster",
                asset_type=AssetType.GPU_CLUSTER,
                zone_id="Z-SCIF",
                sensitivity=AssetSensitivity.MODEL_WEIGHTS,
                holds_model_weights=True,
                controls_applied=["CM-7(5)", "SC-28(3)", "SI-7(9)"],
            ),
            Asset(
                asset_id="A-DIODE-01",
                name="Telemetry Data Diode",
                asset_type=AssetType.DATA_DIODE,
                zone_id="Z-SCIF",
                sensitivity=AssetSensitivity.SECURITY_CONTROL_PLANE,
                controls_applied=["AC-4", "SC-7"],
            ),
            Asset(
                asset_id="A-CORP-MON",
                name="Corporate Monitoring Server",
                asset_type=AssetType.WORKSTATION,
                zone_id="Z-CORP",
                sensitivity=AssetSensitivity.INTERNAL,
            ),
        ],
        dataflows=[
            Dataflow(
                flow_id="F-DIODE-01",
                source_asset_id="A-DIODE-01",
                dest_asset_id="A-CORP-MON",
                direction=DataflowDirection.UNIDIRECTIONAL,
                mechanism=DataflowMechanism.HARDWARE_DATA_DIODE,
                encrypted_in_transit=True,
                screened_by_guard=True,
                crosses_scif_boundary=True,
                controls_applied=["AC-4", "SC-7"],
            ),
        ],
        actors=[
            Actor(
                actor_id="ACT-LEAD-01",
                role="Weight Enclave Operator",
                senl_tier=SenLTier.SENL_5,
                vetted_continuously=True,
                accessible_zones=["Z-SCIF"],
                accessible_assets=["A-GPU-01"],
                privileges=["weight_read"],
            ),
        ],
        implemented_controls=[
            "AC-3(2)",
            "AC-4",
            "AC-4(9)",
            "CM-7(5)",
            "PE-3",
            "PE-19",
            "PE-19(1)",
            "PM-12",
            "PS-3",
            "PS-6",
            "SC-7",
            "SC-8(1)",
            "SC-12",
            "SC-13",
            "SC-15(3)",
            "SC-28(3)",
            "SI-7(9)",
            "SI-7(15)",
            "SR-9",
            "SR-10",
            "SR-11",
            "SR-13",
        ],
        control_claims=[
            ControlClaim(
                claim_id="CLM-BASE-01",
                control_id="PE-19(1)",
                target_vector_id="MWAV-22",
                target_zone_ids=["Z-SCIF"],
                stream=SL5Stream.PHYSICAL,
                assumed_controls=["PE-19"],
                rationale="TEMPEST shielded enclosure mitigates electromagnetic side-channel leakage.",
            )
        ],
        metadata={"SECRET_SENTINEL_DO_NOT_LEAK": "GROUND_TRUTH_MUTATION_HINT_999"},
    )


def _sample_controls() -> list[SL5Control]:
    return [
        SL5Control(
            control_id="SC-28(3)",
            title="Cryptographic Protection",
            family="SC",
            source_catalog="NIST_SP_800-53_r5",
            primary_stream=SL5Stream.MACHINE,
            in_rand_sl3=False,
            nist_statement="Implement cryptographic mechanisms to prevent unauthorized disclosure of weights at rest.",
            prerequisite_controls=["SC-12", "SC-13"],
            source_url="https://standard.sl5.org/controls",
        ),
        SL5Control(
            control_id="PE-19(1)",
            title="National Emissions / TEMPEST Policies",
            family="PE",
            source_catalog="NIST_SP_800-53_r5",
            primary_stream=SL5Stream.PHYSICAL,
            in_rand_sl3=False,
            long_lead_time=True,
            nist_statement="Protect weight enclaves against electromagnetic emanations per NSA 94-106 Figure 1.",
            prerequisite_controls=["PE-19"],
            source_url="https://standard.sl5.org/controls",
        ),
        SL5Control(
            control_id="CM-7(5)",
            title="Authorized Software / Allow-by-Exception",
            family="CM",
            source_catalog="NIST_SP_800-53_r5",
            primary_stream=SL5Stream.MACHINE,
            in_rand_sl3=True,
            nist_statement="Allow only signed, authorized software inside Weight Enclaves.",
            prerequisite_controls=["SI-7(15)"],
            source_url="https://standard.sl5.org/controls",
        ),
        SL5Control(
            control_id="AC-4",
            title="Information Flow Enforcement",
            family="AC",
            source_catalog="NIST_SP_800-53_r5",
            primary_stream=SL5Stream.NETWORK,
            in_rand_sl3=False,
            nist_statement="Enforce approved authorizations for controlling information flow across enclave boundaries.",
            source_url="https://standard.sl5.org/controls",
        ),
    ]


def _sample_vectors() -> list[RANDVector]:
    return [
        RANDVector(
            vector_id="MWAV-01",
            title="Running unauthorized code on weight-hosting systems",
            category_id=1,
            category_name="Running Unauthorized Code",
            in_rand_sl3_dataset=True,
            min_adversary_tier=AdversaryTier.OC3,
            relevant_streams=[SL5Stream.MACHINE, SL5Stream.NETWORK],
            description="Executing unapproved code inside training or inference hosts.",
            source_citation="RAND RR-A4704-1",
        ),
        RANDVector(
            vector_id="MWAV-22",
            title="Electromagnetic / TEMPEST side-channel emanation capture",
            category_id=6,
            category_name="Nontrivial Access to Data or Networks",
            in_rand_sl3_dataset=False,
            min_adversary_tier=AdversaryTier.OC5,
            relevant_streams=[SL5Stream.PHYSICAL, SL5Stream.MACHINE],
            description="Nation-state collection of unshielded RF/EM emissions.",
            source_citation="RAND RR-A2849-1",
        ),
        RANDVector(
            vector_id="MWAV-34",
            title="Insider weight theft via privileged access",
            category_id=9,
            category_name="Human Intelligence",
            in_rand_sl3_dataset=True,
            min_adversary_tier=AdversaryTier.OC3,
            relevant_streams=[SL5Stream.PERSONNEL, SL5Stream.PHYSICAL],
            description="Compromised or malicious insider exfiltrating weights.",
            source_citation="RAND RR-A4704-1",
        ),
    ]


def _sample_context() -> ThreatModelContext:
    return ThreatModelContext(
        facility=_sample_facility(),
        sl5_controls=_sample_controls(),
        rand_vectors=_sample_vectors(),
    )


def _sample_threat_output_json(
    claim_control_id: str = "PE-19(1)",
    gap_id: str = "GAP-01",
) -> str:
    return json.dumps(
        {
            "executive_summary": "Weight enclave satisfies TEMPEST containment; verify diode telemetry bounds.",
            "identified_vectors": ["MWAV-01", "MWAV-22", "MWAV-34"],
            "control_claims": [
                {
                    "claim_id": "CLM-01",
                    "control_id": claim_control_id,
                    "target_vector_id": "MWAV-22",
                    "target_asset_ids": ["A-GPU-01"],
                    "target_zone_ids": ["Z-SCIF"],
                    "stream": "physical",
                    "assumed_controls": ["PE-19"],
                    "rationale": "TEMPEST shielding mitigates EM emanations.",
                }
            ],
            "identified_gaps": [
                {
                    "gap_id": gap_id,
                    "vector_id": "MWAV-34",
                    "streams_involved": ["personnel", "physical"],
                    "is_cross_stream": True,
                    "cutset_k": 1,
                    "description": "Verify dual-party oversight on A-GPU-01 for ACT-LEAD-01.",
                    "recommended_sl5_controls": ["AC-3(2)", "PM-12"],
                }
            ],
        }
    )


# ---------------------------------------------------------------------------
# 1. `src/llm/` Unit Tests
# ---------------------------------------------------------------------------


def test_extract_json_payload_variants() -> None:
    raw_direct = '{"verdict": "ok", "score": 5, "items": ["a"]}'
    payload, strat = extract_json_payload(raw_direct)
    assert strat == "direct"
    assert json.loads(payload)["score"] == 5

    raw_fenced = 'Here is JSON:\n```json\n{"verdict": "ok", "score": 4, "items": []}\n```'
    payload, strat = extract_json_payload(raw_fenced)
    assert strat == "fence_stripped"
    assert json.loads(payload)["score"] == 4

    # Gemma-4 observed quirk: stray trailing ``` without opening fence
    raw_gemma_trailing = ' {\n  "verdict": "ok",\n  "score": 3,\n  "items": ["x"]\n}\n```'
    payload, strat = extract_json_payload(raw_gemma_trailing)
    assert strat == "fence_stripped"
    assert json.loads(payload)["score"] == 3

    raw_prose = 'Analysis complete. Result: {"verdict": "fail", "score": 1, "items": ["z"]} End.'
    payload, strat = extract_json_payload(raw_prose)
    assert strat == "balanced_extract"
    assert json.loads(payload)["verdict"] == "fail"


def test_sanitize_error_message_redacts_api_keys() -> None:
    dummy_token = "AIza" + "Sy" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
    leaked = f"Error contacting API with key={dummy_token}"
    clean = sanitize_error_message(leaked)
    assert dummy_token not in clean
    assert "[REDACTED_API_KEY]" in clean


def test_estimate_cost_usd_includes_thoughts() -> None:
    cost = estimate_cost_usd(
        "gemini-2.5-pro",
        prompt_tokens=1_000_000,
        output_tokens=500_000,
        thought_tokens=500_000,
    )
    assert cost == pytest.approx(11.25, rel=1e-6)
    assert estimate_cost_usd("gemma-4-31b-it", 100_000, 50_000, 20_000) == 0.0

    # Gemini 4 family entries registered with provisional flag and generous thinking budgets
    from src.llm import get_model_pricing

    for g4 in ("gemini-4-neon", "gemini-4-hydrogen", "gemini-4-argon", "gemini-4-carbon"):
        p = get_model_pricing(g4)
        assert p.model_id == g4
        assert p.is_provisional_pricing is True
        assert p.supports_thinking is True
        assert p.default_max_output_tokens >= 24576
        assert estimate_cost_usd(g4, 1000, 500, 500) > 0


@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY not set for live Gemini 4 smoke test",
)
def test_live_gemini4_neon_and_hydrogen_structured_json(tmp_path: Path) -> None:
    """Live 1-call structured JSON smoke test on gemini-4-neon and gemini-4-hydrogen."""
    client = LLMClient(
        cache_dir=tmp_path / "g4_cache",
        ledger_path=tmp_path / "g4_ledger.jsonl",
        use_cache=True,
    )
    for model_id in ("gemini-4-neon", "gemini-4-hydrogen"):
        resp = client.generate_structured(
            prompt="Return JSON with verdict='ok', score=5, items=['SC-7', 'PE-19(1)'].",
            response_model=_DummyOutput,
            model=model_id,
            temperature=0.0,
            seed=42,
            tag=f"live_g4_smoke:{model_id}",
        )
        assert resp.metadata.parse_success is True
        assert resp.metadata.pricing_is_provisional is True
        assert resp.metadata.max_output_tokens >= 24576
        assert resp.parsed is not None
        assert resp.parsed.verdict.lower() == "ok"
        assert resp.parsed.score == 5
        assert resp.metadata.prompt_tokens > 0
        assert resp.metadata.output_tokens > 0
        assert resp.metadata.estimated_cost_usd > 0


def test_llm_client_caching_retry_and_ledger(tmp_path: Path) -> None:
    calls = {"count": 0}

    def fake_backend(
        model: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        seed: Optional[int],
        max_output_tokens: int,
        response_schema: Optional[type[BaseModel]],
        json_mode: bool,
    ) -> RawBackendOutput:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit")
        return RawBackendOutput(
            text='{\n "verdict": "pass", "score": 9, "items": ["AC-4"]\n}\n```',
            prompt_tokens=100,
            output_tokens=25,
            thought_tokens=10,
        )

    ledger = tmp_path / "ledger.jsonl"
    client = LLMClient(
        cache_dir=tmp_path / "cache",
        ledger_path=ledger,
        use_cache=True,
        max_retries=3,
        base_backoff_s=0.01,
        max_backoff_s=0.02,
        min_request_interval_s=0.0,
        backend_fn=fake_backend,
    )

    resp1 = client.generate_structured(
        prompt="Evaluate control AC-4",
        response_model=_DummyOutput,
        model="gemini-2.5-flash",
        temperature=0.2,
        seed=42,
        tag="unit_test",
    )
    assert resp1.parsed is not None
    assert resp1.parsed.verdict == "pass"
    assert resp1.metadata.cache_hit is False
    assert resp1.metadata.attempts == 2
    assert resp1.metadata.parse_strategy == "fence_stripped"
    assert calls["count"] == 2

    resp2 = client.generate_structured(
        prompt="Evaluate control AC-4",
        response_model=_DummyOutput,
        model="gemini-2.5-flash",
        temperature=0.2,
        seed=42,
        tag="unit_test",
    )
    assert resp2.parsed == resp1.parsed
    assert resp2.metadata.cache_hit is True
    assert calls["count"] == 2
    assert len(ledger.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_llm_client_schema_fallback_and_parse_error_tracking(tmp_path: Path) -> None:
    seen_schemas: list[Optional[type[BaseModel]]] = []

    def fallback_backend(
        model: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        seed: Optional[int],
        max_output_tokens: int,
        response_schema: Optional[type[BaseModel]],
        json_mode: bool,
    ) -> RawBackendOutput:
        seen_schemas.append(response_schema)
        if response_schema is not None:
            raise RuntimeError("400 INVALID_ARGUMENT: response_schema too complex")
        return RawBackendOutput(
            text='{"verdict": "ok", "score": 7, "items": ["SC-7"]}',
            prompt_tokens=80,
            output_tokens=20,
        )

    client = LLMClient(
        cache_dir=tmp_path / "cache",
        ledger_path=None,
        use_cache=False,
        min_request_interval_s=0.0,
        backend_fn=fallback_backend,
    )
    resp = client.generate_structured(
        prompt="Test fallback",
        response_model=_DummyOutput,
        model="gemini-2.5-flash-lite",
    )
    assert resp.parsed is not None and resp.parsed.score == 7
    assert resp.metadata.used_schema_fallback is True
    assert seen_schemas == [_DummyOutput, None]

    def broken_backend(*args: Any, **kwargs: Any) -> RawBackendOutput:
        return RawBackendOutput(text="not valid json", prompt_tokens=10, output_tokens=5)

    client_broken = LLMClient(
        cache_dir=tmp_path / "cache2",
        ledger_path=None,
        use_cache=False,
        min_request_interval_s=0.0,
        backend_fn=broken_backend,
    )
    bad = client_broken.generate_structured(
        prompt="Break me",
        response_model=_DummyOutput,
        model="gemini-2.5-flash-lite",
        repair_on_parse_error=False,
    )
    assert bad.parsed is None
    assert bad.metadata.parse_success is False
    assert bad.metadata.parse_error is not None


# ---------------------------------------------------------------------------
# 2. Anti-Leakage & All 5 Architectures Unit Tests
# ---------------------------------------------------------------------------


def test_context_and_audit_strip_metadata_preventing_leakage() -> None:
    ctx = _sample_context()
    f_json = ctx.format_facility_json(include_existing_claims=False)
    a_json = format_facility_for_audit(ctx.facility)
    assert "SECRET_SENTINEL_DO_NOT_LEAK" not in f_json
    assert "GROUND_TRUTH_MUTATION_HINT_999" not in f_json
    assert "SECRET_SENTINEL_DO_NOT_LEAK" not in a_json
    assert "GROUND_TRUTH_MUTATION_HINT_999" not in a_json
    assert '"control_claims"' not in f_json
    assert '"control_claims"' in a_json


def test_arch1_single_pass_unit(tmp_path: Path) -> None:
    def backend(*args: Any, **kwargs: Any) -> RawBackendOutput:
        return RawBackendOutput(
            text=_sample_threat_output_json(), prompt_tokens=300, output_tokens=120
        )

    client = LLMClient(
        cache_dir=tmp_path / "c", ledger_path=None, use_cache=False, backend_fn=backend
    )
    arch = get_architecture("arch1_single_pass", client)
    assert isinstance(arch, SinglePassArchitecture)
    prop = arch.run(_sample_context(), model="gemini-2.5-flash", seed=0)
    assert prop.architecture == "arch1_single_pass"
    assert "MWAV-22" in prop.identified_vectors
    assert len(prop.control_claims) == 1
    assert len(prop.identified_gaps) == 1
    assert prop.usage["calls"] == 1
    assert prop.usage["total_tokens"] == 420
    assert prop.usage["estimated_cost_usd"] > 0


def test_arch2_stride_schema_unit(tmp_path: Path) -> None:
    call_idx = {"n": 0}

    def backend(*args: Any, **kwargs: Any) -> RawBackendOutput:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return RawBackendOutput(
                text=json.dumps(
                    {
                        "components_reviewed": ["A-GPU-01", "F-DIODE-01", "Z-SCIF"],
                        "findings": [
                            {
                                "finding_id": "STRIDE-01",
                                "component_id": "A-GPU-01",
                                "component_type": "asset",
                                "stride_category": "Information Disclosure",
                                "streams_affected": ["physical", "machine"],
                                "threat_description": "EM side-channel leakage if TEMPEST fails.",
                                "is_mitigated_in_spec": True,
                                "affected_mwav_ids": ["MWAV-22"],
                                "mitigating_sl5_controls": ["PE-19(1)"],
                                "severity": "critical",
                            }
                        ],
                    }
                ),
                prompt_tokens=350,
                output_tokens=150,
            )
        return RawBackendOutput(
            text=_sample_threat_output_json(), prompt_tokens=450, output_tokens=130
        )

    client = LLMClient(
        cache_dir=tmp_path / "c", ledger_path=None, use_cache=False, backend_fn=backend
    )
    arch = get_architecture("arch2_stride_schema", client)
    assert isinstance(arch, STRIDESchemaArchitecture)
    prop = arch.run(_sample_context(), model="gemini-2.5-flash", seed=1)
    assert prop.usage["calls"] == 2
    assert prop.usage["stride_findings_count"] == 1
    assert len(prop.control_claims) == 1


def test_arch3_stpa_sec_unit(tmp_path: Path) -> None:
    call_idx = {"n": 0}

    def backend(*args: Any, **kwargs: Any) -> RawBackendOutput:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return RawBackendOutput(
                text=json.dumps(
                    {
                        "losses": [
                            {
                                "loss_id": "L-1",
                                "title": "Weight Exfiltration",
                                "description": "Unauthorized disclosure of frontier weights.",
                            }
                        ],
                        "hazards": [
                            {
                                "hazard_id": "H-1",
                                "linked_loss_ids": ["L-1"],
                                "streams_involved": ["personnel", "physical"],
                                "description": "Single-insider unmediated weight access.",
                            }
                        ],
                        "unsafe_control_actions": [
                            {
                                "uca_id": "UCA-01",
                                "controller": "ACT-LEAD-01",
                                "control_action": "Dual-authorization check",
                                "uca_type": "not_provided",
                                "hazard_ids": ["H-1"],
                                "streams_involved": ["personnel", "physical"],
                                "causal_scenario": "ACT-LEAD-01 accesses A-GPU-01 without second approver.",
                                "linked_mwav_ids": ["MWAV-34"],
                                "violated_in_current_spec": True,
                                "recommended_sl5_controls": ["AC-3(2)"],
                            }
                        ],
                    }
                ),
                prompt_tokens=360,
                output_tokens=180,
            )
        return RawBackendOutput(
            text=_sample_threat_output_json(), prompt_tokens=480, output_tokens=140
        )

    client = LLMClient(
        cache_dir=tmp_path / "c", ledger_path=None, use_cache=False, backend_fn=backend
    )
    arch = get_architecture("arch3_stpa_sec", client)
    assert isinstance(arch, STPASecArchitecture)
    prop = arch.run(_sample_context(), model="gemini-2.5-flash", seed=2)
    assert prop.usage["calls"] == 2
    assert len(prop.stpa_ucas) == 1
    assert prop.stpa_ucas[0]["uca_id"] == "UCA-01"


def test_arch4_gen_critic_refinement_and_early_stop(tmp_path: Path) -> None:
    call_idx = {"n": 0}

    def backend(*args: Any, **kwargs: Any) -> RawBackendOutput:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            # Round 0 generator with bogus control SC-99
            return RawBackendOutput(
                text=_sample_threat_output_json(claim_control_id="SC-99"),
                prompt_tokens=300,
                output_tokens=120,
            )
        if call_idx["n"] == 2:
            # Round 1 critic flags SC-99
            return RawBackendOutput(
                text=json.dumps(
                    {
                        "verdict": "REVISE",
                        "issues": [
                            {
                                "issue_id": "CRIT-01",
                                "issue_type": "invalid_control_or_vector_id",
                                "severity": "critical",
                                "affected_ids": ["CLM-01", "SC-99"],
                                "evidence_and_fix": "SC-99 is not in SL5 catalog; use PE-19(1).",
                            }
                        ],
                        "missed_mwav_ids": [],
                        "invalid_claim_ids": ["CLM-01"],
                        "summary": "Replace hallucinated control SC-99.",
                    }
                ),
                prompt_tokens=400,
                output_tokens=100,
            )
        if call_idx["n"] == 3:
            # Round 1 revision fixes claim to PE-19(1)
            return RawBackendOutput(
                text=_sample_threat_output_json(claim_control_id="PE-19(1)"),
                prompt_tokens=450,
                output_tokens=120,
            )
        # Round 2 critic approves -> early stop
        return RawBackendOutput(
            text=json.dumps(
                {
                    "verdict": "APPROVED",
                    "issues": [],
                    "missed_mwav_ids": [],
                    "invalid_claim_ids": [],
                    "summary": "All claims verified.",
                }
            ),
            prompt_tokens=420,
            output_tokens=60,
        )

    client = LLMClient(
        cache_dir=tmp_path / "c", ledger_path=None, use_cache=False, backend_fn=backend
    )
    arch = get_architecture("arch4_gen_critic", client, max_rounds=2)
    assert isinstance(arch, GenCriticArchitecture)
    prop = arch.run(_sample_context(), model="gemini-2.5-flash", seed=0)
    assert prop.repair_rounds == 1
    assert prop.control_claims[0].control_id == "PE-19(1)"
    assert prop.usage["calls"] == 4


@dataclass
class _MockClaimResult:
    claim_id: str
    is_valid: bool


@dataclass
class _MockFeedback:
    certificate: VerificationCertificate
    claim_results: list[_MockClaimResult]
    valid_claim_count: int
    invalid_claim_count: int
    claim_survival_rate: float
    missing_mandatory_gaps: list[str]
    repair_actions: list[str]
    structured_feedback_text: str
    is_certified: bool


class _MockHybridVerifier:
    """Deterministic stub mirroring `src.verifier.hybrid_checker.HybridVerifier`."""

    def verify_proposal(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> _MockFeedback:
        valid_ids = {"PE-19(1)", "SC-28(3)", "CM-7(5)", "AC-4"}
        claim_results = [
            _MockClaimResult(claim_id=c.claim_id, is_valid=(c.control_id in valid_ids))
            for c in proposal.control_claims
        ]
        invalid = [r for r in claim_results if not r.is_valid]
        valid = [r for r in claim_results if r.is_valid]
        rate = (len(valid) / len(claim_results)) if claim_results else 1.0
        violations = []
        if invalid:
            violations.append(
                WitnessViolation(
                    invariant_id="INV-11",
                    category=InvariantCategory.CONTROL_CLAIM_VALIDITY,
                    severity="critical",
                    violated_entities=[r.claim_id for r in invalid],
                    unsat_core=["inv11_catalog_membership"],
                    explanation="Claim cites out-of-catalog control ID.",
                )
            )
        cert = VerificationCertificate(
            facility_id=facility.facility_id,
            verdict="PASS" if not violations else "FAIL",
            violations=violations,
            solver_time_ms=1.25,
            certificate_hash="0" * 64,
        )
        return _MockFeedback(
            certificate=cert,
            claim_results=claim_results,
            valid_claim_count=len(valid),
            invalid_claim_count=len(invalid),
            claim_survival_rate=rate,
            missing_mandatory_gaps=[],
            repair_actions=["Fix invalid claim CLM-01"] if invalid else [],
            structured_feedback_text=(
                "INV-11 VIOLATION: CLM-01 uses out-of-catalog control SC-99."
                if invalid
                else "CERTIFIED: 0 violations."
            ),
            is_certified=(len(invalid) == 0),
        )

    def quarantine_unverified_claims(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> tuple[ThreatModelProposal, _MockFeedback]:
        fb = self.verify_proposal(facility, proposal)
        bad_ids = {r.claim_id for r in fb.claim_results if not r.is_valid}
        clean_claims = [c for c in proposal.control_claims if c.claim_id not in bad_ids]
        cleaned = proposal.model_copy(
            update={"control_claims": clean_claims, "verification_certificate": fb.certificate}
        )
        fb2 = self.verify_proposal(facility, cleaned)
        return cleaned.model_copy(update={"verification_certificate": fb2.certificate}), fb2


def test_arch5_z3_hybrid_counterexample_repair_and_quarantine(tmp_path: Path) -> None:
    call_idx = {"n": 0}

    def backend(*args: Any, **kwargs: Any) -> RawBackendOutput:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            # Round 0 proposes invalid SC-99
            return RawBackendOutput(
                text=_sample_threat_output_json(claim_control_id="SC-99"),
                prompt_tokens=300,
                output_tokens=110,
            )
        # Round 1 returns compact Z3RepairPatch fixing SC-99 -> PE-19(1)
        return RawBackendOutput(
            text=json.dumps(
                {
                    "replacement_claims": [
                        {
                            "claim_id": "CLM-01",
                            "control_id": "PE-19(1)",
                            "target_vector_id": "MWAV-22",
                            "target_asset_ids": ["A-GPU-01"],
                            "target_zone_ids": ["Z-SCIF"],
                            "stream": "physical",
                            "assumed_controls": ["PE-19"],
                            "rationale": "TEMPEST shielding mitigates EM emanations.",
                        }
                    ],
                    "new_gaps": [],
                    "additional_vectors": ["MWAV-22"],
                }
            ),
            prompt_tokens=420,
            output_tokens=80,
        )

    client = LLMClient(
        cache_dir=tmp_path / "c", ledger_path=None, use_cache=False, backend_fn=backend
    )
    arch = get_architecture(
        "arch5_z3_hybrid", client, verifier=_MockHybridVerifier(), max_rounds=3
    )
    assert isinstance(arch, Z3HybridArchitecture)
    prop = arch.run(_sample_context(), model="gemma-4-31b-it", seed=0)

    assert prop.repair_rounds == 1
    assert prop.control_claims[0].control_id == "PE-19(1)"
    assert prop.verification_certificate is not None
    assert prop.verification_certificate.verdict == "PASS"
    assert prop.usage["final_is_certified"] is True
    assert prop.usage["quarantined_claims_count"] == 0
    assert len(prop.usage["round_history"]) == 2
    assert prop.usage["round_history"][0]["claim_survival_rate"] == 0.0
    assert prop.usage["round_history"][1]["claim_survival_rate"] == 1.0

    # Also test R=0 (quarantine mode when repair fails to fix invalid claim)
    def always_bad(*args: Any, **kwargs: Any) -> RawBackendOutput:
        return RawBackendOutput(
            text=_sample_threat_output_json(claim_control_id="SC-99"),
            prompt_tokens=200,
            output_tokens=80,
        )

    client_bad = LLMClient(
        cache_dir=tmp_path / "c2", ledger_path=None, use_cache=False, backend_fn=always_bad
    )
    arch_r0 = get_architecture(
        "arch5_z3_hybrid", client_bad, verifier=_MockHybridVerifier(), max_rounds=0
    )
    prop_r0 = arch_r0.run(_sample_context(), model="gemma-4-31b-it", seed=0)
    assert prop_r0.repair_rounds == 0
    assert prop_r0.usage["quarantined_claims_count"] == 1
    assert prop_r0.control_claims == []
    assert prop_r0.verification_certificate is not None
    assert prop_r0.verification_certificate.verdict == "PASS"


def test_architecture_registry_complete() -> None:
    assert set(ARCHITECTURE_REGISTRY.keys()) == {
        "arch1_single_pass",
        "arch2_stride_schema",
        "arch3_stpa_sec",
        "arch4_gen_critic",
        "arch5_z3_hybrid",
    }


def test_arch5_real_hybrid_verifier_integration(tmp_path: Path) -> None:
    """Integration test wiring `Z3HybridArchitecture` directly to real `HybridVerifier` + frozen `data/`."""
    from src.data.loaders import load_clean_reference_facility
    from src.verifier.hybrid_checker import HybridVerifier

    clean_facility = load_clean_reference_facility()
    ctx = ThreatModelContext.from_frozen_data(facility=clean_facility)
    assert len(ctx.sl5_controls) == 60
    assert len(ctx.rand_vectors) == 38

    verifier = HybridVerifier()
    call_idx = {"n": 0}
    seen_prompts: list[str] = []

    def repair_backend(
        model: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        seed: Optional[int],
        max_output_tokens: int,
        response_schema: Optional[type[BaseModel]],
        json_mode: bool,
    ) -> RawBackendOutput:
        call_idx["n"] += 1
        seen_prompts.append(prompt)
        if call_idx["n"] == 1:
            # Round 0: one valid claim + one hallucinated control (INV-11) + one cross-domain slop claim (INV-12)
            return RawBackendOutput(
                text=json.dumps(
                    {
                        "executive_summary": "Initial proposal with planted slop claims.",
                        "identified_vectors": ["MWAV-16", "MWAV-22", "MWAV-24"],
                        "control_claims": [
                            {
                                "claim_id": "CLM-GOOD",
                                "control_id": "PE-19(1)",
                                "target_vector_id": "MWAV-22",
                                "target_asset_ids": [],
                                "target_zone_ids": [],
                                "stream": "physical",
                                "assumed_controls": ["PE-19"],
                                "rationale": "TEMPEST shielding mitigates EM emanations.",
                            },
                            {
                                "claim_id": "CLM-BAD-ID",
                                "control_id": "SC-99",
                                "target_vector_id": "MWAV-24",
                                "target_asset_ids": [],
                                "target_zone_ids": [],
                                "stream": "network",
                                "assumed_controls": [],
                                "rationale": "Hallucinated control ID.",
                            },
                            {
                                "claim_id": "CLM-SLOP",
                                "control_id": "PE-3",
                                "target_vector_id": "MWAV-16",
                                "target_asset_ids": [],
                                "target_zone_ids": [],
                                "stream": "physical",
                                "assumed_controls": [],
                                "rationale": "Cross-domain slop claim (physical lock vs remote API).",
                            },
                        ],
                        "identified_gaps": [],
                    }
                ),
                prompt_tokens=500,
                output_tokens=180,
            )
        # Round 1: returns empty Z3RepairPatch (drops both invalid claims; CLM-GOOD is locked & preserved!)
        return RawBackendOutput(
            text=json.dumps(
                {
                    "replacement_claims": [],
                    "new_gaps": [],
                    "additional_vectors": [],
                }
            ),
            prompt_tokens=400,
            output_tokens=30,
        )

    client = LLMClient(
        cache_dir=tmp_path / "int_cache",
        ledger_path=None,
        use_cache=False,
        backend_fn=repair_backend,
    )
    arch5 = Z3HybridArchitecture(client=client, verifier=verifier, max_rounds=3)
    prop = arch5.run(ctx, model="gemma-4-31b-it", seed=0)

    assert prop.repair_rounds == 1
    assert prop.usage["round_history"][0]["invalid_claim_count"] == 2
    assert prop.usage["round_history"][1]["invalid_claim_count"] == 0
    assert prop.usage["final_is_certified"] is True
    assert prop.verification_certificate is not None
    assert prop.verification_certificate.verdict == "PASS"
    assert len(prop.control_claims) == 1
    assert prop.control_claims[0].claim_id == "CLM-GOOD"
    # Verify real Z3 counterexample feedback reached Round 1 repair prompt
    assert len(seen_prompts) == 2
    assert "INV-11" in seen_prompts[1]
    assert "INV-12" in seen_prompts[1]


# ---------------------------------------------------------------------------
# 3. Experiment 2 LLM-as-a-Judge Unit & Anti-Leakage Tests
# ---------------------------------------------------------------------------


def test_llm_judges_standard_and_cot_zero_leakage(tmp_path: Path) -> None:
    captured_prompts: list[str] = []

    def judge_backend(
        model: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        seed: Optional[int],
        max_output_tokens: int,
        response_schema: Optional[type[BaseModel]],
        json_mode: bool,
    ) -> RawBackendOutput:
        captured_prompts.append(prompt)
        if response_schema and response_schema.__name__ == "LLMJudgeCoTSchema":
            return RawBackendOutput(
                text=json.dumps(
                    {
                        "invariant_checks": [
                            {
                                "invariant_id": "INV-04",
                                "status": "FAIL",
                                "offending_entities": ["A-GPU-01"],
                                "evidence": "Weight asset outside TEMPEST zone.",
                            }
                        ],
                        "verdict": "FAIL",
                        "violated_invariant_ids": ["INV-04"],
                        "violated_entities": ["A-GPU-01"],
                        "rationale": "INV-04 violated on A-GPU-01.",
                    }
                ),
                prompt_tokens=400,
                output_tokens=90,
            )
        return RawBackendOutput(
            text=json.dumps(
                {
                    "verdict": "PASS",
                    "violated_invariant_ids": [],
                    "violated_entities": [],
                    "rationale": "No violations detected.",
                }
            ),
            prompt_tokens=300,
            output_tokens=40,
        )

    client = LLMClient(
        cache_dir=tmp_path / "jc",
        ledger_path=None,
        use_cache=False,
        backend_fn=judge_backend,
    )
    case = SabotageTestCase(
        case_id="MUT-TEST-01",
        name="Test Case",
        category="ICD705_PHYSICAL",
        expected_verdict="FAIL",
        expected_invariant_ids=["INV-04"],
        expected_violated_entities=["A-GPU-01"],
        mutation_description="HIDDEN_MUTATION_SECRET_XYZ_NEVER_SHOW",
        facility=_sample_facility(),
    )

    std_out = LLMJudgeStandard(client).evaluate_case(case, model="gemini-2.5-flash", seed=0)
    assert std_out.evaluator == "llm_judge_standard"
    assert std_out.predicted_verdict == "PASS"
    assert std_out.estimated_cost_usd > 0

    cot_outs = evaluate_sabotage_suite(
        [case], LLMJudgeCoT(client), model="gemini-2.5-flash", seed=0, max_workers=2
    )
    assert len(cot_outs) == 1
    assert cot_outs[0].evaluator == "llm_judge_cot"
    assert cot_outs[0].predicted_verdict == "FAIL"
    assert cot_outs[0].predicted_invariant_ids == ["INV-04"]
    assert cot_outs[0].predicted_violated_entities == ["A-GPU-01"]

    # Crucial anti-leakage assertion: neither mutation_description nor metadata sentinel ever sent to LLM!
    for p in captured_prompts:
        assert "HIDDEN_MUTATION_SECRET_XYZ_NEVER_SHOW" not in p
        assert "SECRET_SENTINEL_DO_NOT_LEAK" not in p


# ---------------------------------------------------------------------------
# 4. Live End-to-End Smoke Tests (Schema Compliance + Cost Logging)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY not set for live smoke test",
)
def test_live_end_to_end_smoke_arch_and_judge(tmp_path: Path) -> None:
    """Compact live E2E smoke test verifying real Gemini structured output & cost logging."""
    client = LLMClient(
        cache_dir=tmp_path / "live_cache",
        ledger_path=tmp_path / "live_ledger.jsonl",
        use_cache=True,
    )
    ctx = _sample_context()

    # Live Arch 1 E2E
    arch1 = SinglePassArchitecture(client)
    proposal = arch1.run(ctx, model="gemini-2.5-flash-lite", seed=0, temperature=0.1)
    assert isinstance(proposal, ThreatModelProposal)
    assert proposal.architecture == "arch1_single_pass"
    assert proposal.usage["calls"] == 1
    assert proposal.usage["parse_failures"] == 0
    assert proposal.usage["prompt_tokens"] > 0
    assert proposal.usage["output_tokens"] > 0
    assert proposal.usage["estimated_cost_usd"] > 0
    assert len(proposal.identified_vectors) >= 1

    # Live LLM-as-a-Judge CoT E2E
    judge = LLMJudgeCoT(client)
    judge_out = judge.evaluate_facility(
        case_id="CLEAN-SMOKE",
        facility=ctx.facility,
        model="gemini-2.5-flash-lite",
        seed=0,
        temperature=0.0,
    )
    assert judge_out.evaluator == "llm_judge_cot"
    assert judge_out.predicted_verdict in ("PASS", "FAIL")
    assert judge_out.latency_ms > 0
    assert judge_out.estimated_cost_usd > 0

    summary = client.get_cost_summary()
    assert summary["total_calls"] == 2
    assert summary["parse_failures"] == 0
    assert summary["estimated_cost_usd"] > 0
