"""Shard 4 Experiment Runner — Model `gemini-2.5-flash` (Production Mid-Tier).

Owned outputs:
- `results/exp1/gemini-2.5-flash/` (5 architectures x 3 seeds = 15 runs + manifest)
- `results/exp2/gemini-2.5-flash/` (2 LLM judges x 36 sabotage cases x 3 seeds = 216 calls + manifest)
- Shared atomic disk cache via `LLMClient` at `results/cache/`

Follows `DESIGN.md` §5.2–§5.4 and `#24` QA notes:
- Uses `ThreatModelContext.from_frozen_data()` and `load_slop_sabotage_suite()`.
- Per-worker `LLMClient` instances sharing `cache_dir="results/cache"` with shard-local
  JSONL call ledgers to avoid cross-shard file contention.
- Captures exact `R=0..3` pre-quarantine and post-quarantine snapshots for `arch5_z3_hybrid`
  (Exp 3B ablation) via a non-intrusive recording wrapper around `HybridVerifier`.
- Explicit `parse_error: bool` tracking on every Exp 1 & Exp 2 call so parse-error fallbacks
  are never silently counted as True Positives.
- Zero label leakage in Exp 2: `judge.evaluate_case(case, ...)` receives only `case`.
- Atomic JSON checkpointing per completed run/case for full resumability.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.architectures import (
    LLMJudgeCoT,
    LLMJudgeStandard,
    ThreatModelContext,
    get_architecture,
)
from src.data.ir_schema import (
    FacilityIR,
    SabotageJudgeOutput,
    SabotageTestCase,
    ThreatModelProposal,
)
from src.data.loaders import (
    get_valid_control_vector_pairs,
    load_pre_registered_gaps,
    load_rand_38_vectors,
    load_slop_sabotage_suite,
)
from src.llm.client import LLMCallMetadata, LLMClient
from src.verifier.hybrid_checker import HybridVerifier, RepairFeedback

MODEL_NAME = "gemini-2.5-flash"
TEMPERATURE = 0.3
SEEDS = (0, 1, 2)
ARCHITECTURES = (
    "arch1_single_pass",
    "arch2_stride_schema",
    "arch3_stpa_sec",
    "arch4_gen_critic",
    "arch5_z3_hybrid",
)
ARCH5_MAX_ROUNDS = 3
MAX_WORKERS = 3

CACHE_DIR = REPO_ROOT / "results" / "cache"
EXP1_DIR = REPO_ROOT / "results" / "exp1" / MODEL_NAME
EXP2_DIR = REPO_ROOT / "results" / "exp2" / MODEL_NAME


# ---------------------------------------------------------------------------
# Atomic File I/O Helpers
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically write JSONL via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Non-Intrusive Recording Wrapper for Arch 5 Per-Round Snapshots (Exp 3B)
# ---------------------------------------------------------------------------


class RecordingHybridVerifier:
    """Thin pass-through wrapper capturing exact pre-quarantine proposals at R=0..3."""

    def __init__(self, inner: HybridVerifier) -> None:
        self._inner = inner
        self.recorded_rounds: list[tuple[int, ThreatModelProposal, RepairFeedback]] = []

    def verify_proposal(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> RepairFeedback:
        feedback = self._inner.verify_proposal(facility, proposal)
        self.recorded_rounds.append(
            (
                int(proposal.repair_rounds),
                proposal.model_copy(deep=True),
                feedback.model_copy(deep=True),
            )
        )
        return feedback

    def quarantine_unverified_claims(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> tuple[ThreatModelProposal, RepairFeedback]:
        return self._inner.quarantine_unverified_claims(facility, proposal)


# ---------------------------------------------------------------------------
# Serialization & Quick Metric Helpers
# ---------------------------------------------------------------------------


def serialize_feedback(feedback: RepairFeedback, total_claims: int) -> dict[str, Any]:
    return {
        "is_certified": bool(feedback.is_certified),
        "total_claims": total_claims,
        "valid_claim_count": int(feedback.valid_claim_count),
        "invalid_claim_count": int(feedback.invalid_claim_count),
        "claim_survival_rate": round(float(feedback.claim_survival_rate), 6),
        "missing_mandatory_gaps_count": len(feedback.missing_mandatory_gaps),
        "missing_mandatory_gaps": list(feedback.missing_mandatory_gaps),
        "repair_actions_count": len(feedback.repair_actions),
        "claim_results": [cr.model_dump(mode="json") for cr in feedback.claim_results],
        "certificate": feedback.certificate.model_dump(mode="json"),
    }


def normalize_usage(raw_usage: dict[str, Any]) -> dict[str, Any]:
    """Ensure both `output_tokens` and `completion_tokens` plus `parse_errors` are present."""
    usage = dict(raw_usage)
    out_tok = int(usage.get("output_tokens", usage.get("completion_tokens", 0)))
    parse_fail = int(usage.get("parse_failures", usage.get("parse_errors", 0)))
    usage["prompt_tokens"] = int(usage.get("prompt_tokens", 0))
    usage["output_tokens"] = out_tok
    usage["completion_tokens"] = out_tok
    usage["thought_tokens"] = int(usage.get("thought_tokens", 0))
    usage["total_tokens"] = int(
        usage.get(
            "total_tokens",
            usage["prompt_tokens"] + out_tok + usage["thought_tokens"],
        )
    )
    usage["latency_ms"] = round(float(usage.get("latency_ms", 0.0)), 2)
    usage["wall_latency_ms"] = round(
        float(usage.get("wall_latency_ms", usage["latency_ms"])), 2
    )
    usage["estimated_cost_usd"] = round(float(usage.get("estimated_cost_usd", 0.0)), 8)
    usage["parse_failures"] = parse_fail
    usage["parse_errors"] = parse_fail
    return usage


def build_arch5_round_snapshots(
    facility: FacilityIR,
    recorded_rounds: list[tuple[int, ThreatModelProposal, RepairFeedback]],
    real_verifier: HybridVerifier,
    max_rounds: int = ARCH5_MAX_ROUNDS,
) -> list[dict[str, Any]]:
    """Build exact R=0..max_rounds pre-quarantine and post-quarantine snapshots."""
    snapshots: list[dict[str, Any]] = []
    seen_rounds: dict[int, dict[str, Any]] = {}

    for round_idx, pre_prop, pre_fb in recorded_rounds:
        post_prop, post_fb = real_verifier.quarantine_unverified_claims(
            facility, pre_prop
        )
        quarantined_ids = list(post_prop.usage.get("quarantined_claim_ids", []))
        snap = {
            "round": round_idx,
            "carried_forward": False,
            "pre_quarantine": {
                "proposal": pre_prop.model_dump(mode="json"),
                "total_claims": len(pre_prop.control_claims),
                "total_gaps": len(pre_prop.identified_gaps),
                "total_vectors": len(pre_prop.identified_vectors),
                "valid_claim_count": int(pre_fb.valid_claim_count),
                "invalid_claim_count": int(pre_fb.invalid_claim_count),
                "claim_survival_rate": round(float(pre_fb.claim_survival_rate), 6),
                "missing_mandatory_gaps_count": len(pre_fb.missing_mandatory_gaps),
                "missing_mandatory_gaps": list(pre_fb.missing_mandatory_gaps),
                "is_certified": bool(pre_fb.is_certified),
                "solver_time_ms": round(float(pre_fb.certificate.solver_time_ms), 3),
                "claim_results": [
                    cr.model_dump(mode="json") for cr in pre_fb.claim_results
                ],
            },
            "post_quarantine": {
                "proposal": post_prop.model_dump(mode="json"),
                "total_claims": len(post_prop.control_claims),
                "total_gaps": len(post_prop.identified_gaps),
                "total_vectors": len(post_prop.identified_vectors),
                "valid_claim_count": int(post_fb.valid_claim_count),
                "invalid_claim_count": int(post_fb.invalid_claim_count),
                "claim_survival_rate": round(float(post_fb.claim_survival_rate), 6),
                "missing_mandatory_gaps_count": len(post_fb.missing_mandatory_gaps),
                "missing_mandatory_gaps": list(post_fb.missing_mandatory_gaps),
                "is_certified": bool(post_fb.is_certified),
                "quarantined_claims_count": len(quarantined_ids),
                "quarantined_claim_ids": quarantined_ids,
                "solver_time_ms": round(float(post_fb.certificate.solver_time_ms), 3),
                "claim_results": [
                    cr.model_dump(mode="json") for cr in post_fb.claim_results
                ],
            },
        }
        seen_rounds[round_idx] = snap
        snapshots.append(snap)

    # If convergence/stop occurred before max_rounds, carry forward final state for R<=max_rounds
    if snapshots:
        last_snap = snapshots[-1]
        for r in range(last_snap["round"] + 1, max_rounds + 1):
            if r not in seen_rounds:
                cf = dict(last_snap)
                cf["round"] = r
                cf["carried_forward"] = True
                snapshots.append(cf)

    return snapshots


def _compute_prf(pred: set[Any], truth: set[Any]) -> dict[str, float]:
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 6),
        "recall": round(r, 6),
        "f1": round(f1, 6),
    }


def compute_exp1_quick_metrics(
    proposal: ThreatModelProposal,
    feedback: RepairFeedback,
    all_vector_ids: set[str],
    valid_pairs: set[tuple[str, str]],
) -> dict[str, Any]:
    pred_vecs = {v.strip().upper() for v in proposal.identified_vectors if v}
    vec_metrics = _compute_prf(pred_vecs, all_vector_ids)

    pred_edges = {
        (c.control_id.strip().upper(), c.target_vector_id.strip().upper())
        for c in proposal.control_claims
    }
    edge_metrics = _compute_prf(pred_edges, valid_pairs)

    return {
        "vector_prf": vec_metrics,
        "edge_prf": edge_metrics,
        "claim_survival_rate": round(float(feedback.claim_survival_rate), 6),
        "total_claims": len(proposal.control_claims),
        "valid_claim_count": int(feedback.valid_claim_count),
        "invalid_claim_count": int(feedback.invalid_claim_count),
        "total_gaps": len(proposal.identified_gaps),
        "missing_mandatory_gaps_count": len(feedback.missing_mandatory_gaps),
        "is_certified": bool(feedback.is_certified),
    }


# ---------------------------------------------------------------------------
# Experiment 1 Execution
# ---------------------------------------------------------------------------


def run_single_exp1(
    arch_name: str,
    seed: int,
    ctx: ThreatModelContext,
    all_vector_ids: set[str],
    valid_pairs: set[tuple[str, str]],
    force: bool = False,
) -> dict[str, Any]:
    out_path = EXP1_DIR / f"{arch_name}_seed{seed}.json"
    if out_path.exists() and not force:
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if (
                existing.get("architecture") == arch_name
                and existing.get("seed") == seed
                and existing.get("model") == MODEL_NAME
                and "proposal" in existing
                and "verification" in existing
            ):
                print(
                    f"[Exp1][SKIP-CACHED] {arch_name} seed={seed} "
                    f"(claims={existing['quick_metrics']['total_claims']}, "
                    f"surv={existing['quick_metrics']['claim_survival_rate']:.3f}, "
                    f"vecF1={existing['quick_metrics']['vector_prf']['f1']:.3f})",
                    flush=True,
                )
                return existing
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    t0 = time.monotonic()
    # Isolated per-worker LLMClient sharing atomic cache_dir
    client = LLMClient(
        cache_dir=CACHE_DIR,
        ledger_path=EXP1_DIR / f"llm_calls_{arch_name}_seed{seed}.jsonl",
        use_cache=True,
        max_retries=6,
        base_backoff_s=2.0,
        max_backoff_s=60.0,
        min_request_interval_s=0.25,
    )
    real_verifier = HybridVerifier()

    round_snapshots: Optional[list[dict[str, Any]]] = None
    if arch_name == "arch5_z3_hybrid":
        recorder = RecordingHybridVerifier(real_verifier)
        arch = get_architecture(
            arch_name,
            client=client,
            verifier=recorder,
            max_rounds=ARCH5_MAX_ROUNDS,
        )
        proposal = arch.run(
            ctx=ctx,
            model=MODEL_NAME,
            seed=seed,
            temperature=TEMPERATURE,
        )
        round_snapshots = build_arch5_round_snapshots(
            facility=ctx.facility,
            recorded_rounds=recorder.recorded_rounds,
            real_verifier=real_verifier,
            max_rounds=ARCH5_MAX_ROUNDS,
        )
    else:
        arch = get_architecture(arch_name, client=client)
        proposal = arch.run(
            ctx=ctx,
            model=MODEL_NAME,
            seed=seed,
            temperature=TEMPERATURE,
        )

    final_feedback = real_verifier.verify_proposal(ctx.facility, proposal)
    wall_s = round(time.monotonic() - t0, 3)

    usage = normalize_usage(proposal.usage)
    quick = compute_exp1_quick_metrics(
        proposal=proposal,
        feedback=final_feedback,
        all_vector_ids=all_vector_ids,
        valid_pairs=valid_pairs,
    )

    record: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "exp1",
        "model": MODEL_NAME,
        "architecture": arch_name,
        "seed": seed,
        "temperature": TEMPERATURE,
        "facility_id": ctx.facility.facility_id,
        "timestamp_utc": _utc_now(),
        "wall_runtime_s": wall_s,
        "parse_errors": usage["parse_errors"],
        "usage": usage,
        "quick_metrics": quick,
        "verification": serialize_feedback(
            final_feedback, total_claims=len(proposal.control_claims)
        ),
        "proposal": proposal.model_dump(mode="json"),
    }
    if round_snapshots is not None:
        record["round_snapshots"] = round_snapshots

    atomic_write_json(out_path, record)
    print(
        f"[Exp1][DONE] {arch_name} seed={seed} | "
        f"vecF1={quick['vector_prf']['f1']:.3f} "
        f"surv={quick['claim_survival_rate']:.3f} ({quick['valid_claim_count']}/{quick['total_claims']}) "
        f"gaps={quick['total_gaps']} missing_gaps={quick['missing_mandatory_gaps_count']} "
        f"parse_err={record['parse_errors']} "
        f"cost=${usage['estimated_cost_usd']:.4f} wall={wall_s:.1f}s",
        flush=True,
    )
    return record


def run_exp1(max_workers: int = MAX_WORKERS, force: bool = False) -> list[dict[str, Any]]:
    EXP1_DIR.mkdir(parents=True, exist_ok=True)
    ctx = ThreatModelContext.from_frozen_data()
    all_vector_ids = {v.vector_id for v in load_rand_38_vectors()}
    valid_pairs = get_valid_control_vector_pairs()

    jobs = [(arch, seed) for arch in ARCHITECTURES for seed in SEEDS]
    results_map: dict[tuple[str, int], dict[str, Any]] = {}

    print(
        f"=== Starting Exp 1 for {MODEL_NAME}: {len(jobs)} runs (max_workers={max_workers}) ===",
        flush=True,
    )
    t_start = time.monotonic()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_key = {
            pool.submit(
                run_single_exp1,
                arch,
                seed,
                ctx,
                all_vector_ids,
                valid_pairs,
                force,
            ): (arch, seed)
            for arch, seed in jobs
        }
        for fut in as_completed(future_to_key):
            key = future_to_key[fut]
            results_map[key] = fut.result()

    ordered_records = [results_map[k] for k in jobs]
    total_wall_s = round(time.monotonic() - t_start, 2)

    # Build per-architecture summary for manifest
    arch_summary: dict[str, Any] = {}
    for arch in ARCHITECTURES:
        recs = [results_map[(arch, s)] for s in SEEDS]
        n = len(recs)
        arch_summary[arch] = {
            "runs": n,
            "mean_vector_f1": round(
                sum(r["quick_metrics"]["vector_prf"]["f1"] for r in recs) / n, 6
            ),
            "mean_vector_recall": round(
                sum(r["quick_metrics"]["vector_prf"]["recall"] for r in recs) / n, 6
            ),
            "mean_edge_f1": round(
                sum(r["quick_metrics"]["edge_prf"]["f1"] for r in recs) / n, 6
            ),
            "mean_claim_survival_rate": round(
                sum(r["quick_metrics"]["claim_survival_rate"] for r in recs) / n, 6
            ),
            "mean_valid_claims": round(
                sum(r["quick_metrics"]["valid_claim_count"] for r in recs) / n, 2
            ),
            "mean_total_claims": round(
                sum(r["quick_metrics"]["total_claims"] for r in recs) / n, 2
            ),
            "mean_missing_mandatory_gaps": round(
                sum(r["quick_metrics"]["missing_mandatory_gaps_count"] for r in recs)
                / n,
                2,
            ),
            "total_parse_errors": sum(r["parse_errors"] for r in recs),
            "total_cost_usd": round(
                sum(r["usage"]["estimated_cost_usd"] for r in recs), 6
            ),
            "mean_latency_ms": round(
                sum(r["usage"]["latency_ms"] for r in recs) / n, 2
            ),
        }

    manifest = {
        "schema_version": "1.0",
        "experiment": "exp1",
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "seeds": list(SEEDS),
        "architectures": list(ARCHITECTURES),
        "total_runs": len(ordered_records),
        "total_cost_usd": round(
            sum(r["usage"]["estimated_cost_usd"] for r in ordered_records), 6
        ),
        "total_prompt_tokens": sum(
            r["usage"]["prompt_tokens"] for r in ordered_records
        ),
        "total_completion_tokens": sum(
            r["usage"]["completion_tokens"] for r in ordered_records
        ),
        "total_thought_tokens": sum(
            r["usage"]["thought_tokens"] for r in ordered_records
        ),
        "total_parse_errors": sum(r["parse_errors"] for r in ordered_records),
        "wall_runtime_s": total_wall_s,
        "timestamp_utc": _utc_now(),
        "by_architecture": arch_summary,
        "files": [f"{arch}_seed{seed}.json" for arch, seed in jobs],
    }
    atomic_write_json(EXP1_DIR / "manifest.json", manifest)
    print(
        f"=== Finished Exp 1 for {MODEL_NAME}: 15/15 runs | "
        f"cost=${manifest['total_cost_usd']:.4f} | parse_errors={manifest['total_parse_errors']} | "
        f"wall={total_wall_s:.1f}s ===",
        flush=True,
    )
    return ordered_records


# ---------------------------------------------------------------------------
# Experiment 2 Execution
# ---------------------------------------------------------------------------


def _make_judge(judge_name: str, client: LLMClient) -> LLMJudgeStandard | LLMJudgeCoT:
    if judge_name == "llm_judge_standard":
        return LLMJudgeStandard(client=client)
    if judge_name == "llm_judge_cot":
        return LLMJudgeCoT(client=client)
    raise ValueError(f"Unknown judge: {judge_name}")


def run_single_exp2_case(
    judge_name: str,
    seed: int,
    case: SabotageTestCase,
    force: bool = False,
) -> dict[str, Any]:
    ckpt_path = EXP2_DIR / "checkpoints" / f"{judge_name}_seed{seed}" / f"{case.case_id}.json"
    if ckpt_path.exists() and not force:
        try:
            existing = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if (
                existing.get("case_id") == case.case_id
                and existing.get("evaluator") == judge_name
                and existing.get("seed") == seed
                and existing.get("model_name") == MODEL_NAME
                and "parse_error" in existing
            ):
                return existing
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    client = LLMClient(
        cache_dir=CACHE_DIR,
        ledger_path=EXP2_DIR / f"llm_calls_{judge_name}_seed{seed}.jsonl",
        use_cache=True,
        max_retries=6,
        base_backoff_s=2.0,
        max_backoff_s=60.0,
        min_request_interval_s=0.25,
    )
    judge = _make_judge(judge_name, client)

    # STRICT ANTI-LEAKAGE: pass `case` directly to `judge.evaluate_case`;
    # never touch `case.mutation_description`, `case.name`, or `case.category` before inference.
    with client.track_calls() as call_metas:
        output: SabotageJudgeOutput = judge.evaluate_case(
            case,
            model=MODEL_NAME,
            seed=seed,
            temperature=TEMPERATURE,
        )

    meta: Optional[LLMCallMetadata] = call_metas[-1] if call_metas else None
    rationale_indicates_parse_err = output.rationale.startswith("PARSE_ERROR:")
    meta_indicates_parse_err = (meta is not None) and (not meta.parse_success)
    is_parse_error = bool(rationale_indicates_parse_err or meta_indicates_parse_err)

    prompt_tok = int(meta.prompt_tokens) if meta else 0
    out_tok = int(meta.output_tokens) if meta else 0
    thought_tok = int(meta.thought_tokens) if meta else 0
    total_tok = int(meta.total_tokens) if meta else (prompt_tok + out_tok + thought_tok)

    record: dict[str, Any] = {
        **output.model_dump(mode="json"),
        "temperature": TEMPERATURE,
        "parse_error": is_parse_error,
        "parse_error_detail": (
            (meta.parse_error if meta and meta.parse_error else output.rationale)
            if is_parse_error
            else None
        ),
        "parse_strategy": meta.parse_strategy if meta else "unknown",
        "used_schema_fallback": bool(meta.used_schema_fallback) if meta else False,
        "usage": {
            "prompt_tokens": prompt_tok,
            "completion_tokens": out_tok,
            "output_tokens": out_tok,
            "thought_tokens": thought_tok,
            "total_tokens": total_tok,
            "latency_ms": round(float(meta.latency_ms if meta else output.latency_ms), 2),
            "wall_latency_ms": round(
                float(meta.wall_latency_ms if meta else output.latency_ms), 2
            ),
            "estimated_cost_usd": round(
                float(meta.estimated_cost_usd if meta else output.estimated_cost_usd), 8
            ),
            "cache_hit": bool(meta.cache_hit) if meta else False,
            "attempts": int(meta.attempts) if meta else 1,
            "call_id": meta.call_id if meta else None,
        },
        # Post-inference reference metadata (strictly attached AFTER judge.evaluate_case returns)
        "ground_truth": {
            "category": case.category,
            "expected_verdict": case.expected_verdict,
            "expected_invariant_ids": list(case.expected_invariant_ids),
            "expected_violated_entities": list(case.expected_violated_entities),
        },
    }

    atomic_write_json(ckpt_path, record)
    return record


def score_exp2_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute strict (parse_error != TP) and raw Exp 2 metrics for quick reporting."""
    tp_strict = fp_strict = fn_strict = tn_strict = 0
    tp_raw = fp_raw = fn_raw = tn_raw = 0
    parse_errors = 0
    exact_inv_hits = 0
    total_mutations = 0
    total_clean = 0

    for rec in records:
        exp_v = rec["ground_truth"]["expected_verdict"]
        pred_v = rec["predicted_verdict"]
        is_pe = bool(rec["parse_error"])
        if is_pe:
            parse_errors += 1

        if exp_v == "FAIL":
            total_mutations += 1
            if pred_v == "FAIL":
                tp_raw += 1
            else:
                fn_raw += 1
            # Strict per #24: parse_error fallback NEVER counts as TP
            if (not is_pe) and pred_v == "FAIL":
                tp_strict += 1
                exp_invs = set(rec["ground_truth"]["expected_invariant_ids"])
                pred_invs = set(rec["predicted_invariant_ids"])
                if exp_invs and exp_invs.issubset(pred_invs):
                    exact_inv_hits += 1
            else:
                fn_strict += 1
        else:
            total_clean += 1
            if pred_v == "FAIL":
                fp_raw += 1
            else:
                tn_raw += 1
            if (not is_pe) and pred_v == "PASS":
                tn_strict += 1
            else:
                fp_strict += 1

    def _rates(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec_rate / (prec + rec_rate)) if (prec + rec_rate) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 6),
            "recall": round(rec_rate, 6),
            "f1": round(f1, 6),
            "fnr": round(fnr, 6),
            "fpr": round(fpr, 6),
        }

    n = len(records)
    return {
        "total_cases": n,
        "total_clean": total_clean,
        "total_mutations": total_mutations,
        "parse_errors": parse_errors,
        "parse_error_rate": round(parse_errors / n, 6) if n else 0.0,
        "strict_metrics": _rates(tp_strict, fp_strict, fn_strict, tn_strict),
        "raw_metrics": _rates(tp_raw, fp_raw, fn_raw, tn_raw),
        "exact_invariant_recall": round(
            exact_inv_hits / total_mutations, 6
        ) if total_mutations else 0.0,
        "total_cost_usd": round(
            sum(r["usage"]["estimated_cost_usd"] for r in records), 6
        ),
        "mean_latency_ms": round(
            sum(r["usage"]["latency_ms"] for r in records) / n, 2
        ) if n else 0.0,
    }


def run_exp2(max_workers: int = MAX_WORKERS, force: bool = False) -> list[dict[str, Any]]:
    EXP2_DIR.mkdir(parents=True, exist_ok=True)
    cases = list(load_slop_sabotage_suite())
    judges = ("llm_judge_standard", "llm_judge_cot")
    all_records: list[dict[str, Any]] = []
    per_run_summaries: dict[str, Any] = {}
    by_judge_records: dict[str, list[dict[str, Any]]] = {j: [] for j in judges}

    print(
        f"=== Starting Exp 2 for {MODEL_NAME}: {len(judges)} judges x {len(SEEDS)} seeds x "
        f"{len(cases)} cases = {len(judges)*len(SEEDS)*len(cases)} calls (max_workers={max_workers}) ===",
        flush=True,
    )
    t_start = time.monotonic()

    for judge_name in judges:
        for seed in SEEDS:
            t_run = time.monotonic()
            results_by_cid: dict[str, dict[str, Any]] = {}
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_to_cid = {
                    pool.submit(
                        run_single_exp2_case, judge_name, seed, case, force
                    ): case.case_id
                    for case in cases
                }
                done_count = 0
                for fut in as_completed(future_to_cid):
                    cid = future_to_cid[fut]
                    results_by_cid[cid] = fut.result()
                    done_count += 1
                    if done_count % 12 == 0 or done_count == len(cases):
                        print(
                            f"[Exp2] {judge_name} seed={seed}: {done_count}/{len(cases)} cases complete",
                            flush=True,
                        )

            ordered = [results_by_cid[c.case_id] for c in cases]
            summary = score_exp2_records(ordered)
            run_wall_s = round(time.monotonic() - t_run, 2)

            run_payload = {
                "schema_version": "1.0",
                "experiment": "exp2",
                "evaluator": judge_name,
                "model": MODEL_NAME,
                "seed": seed,
                "temperature": TEMPERATURE,
                "timestamp_utc": _utc_now(),
                "wall_runtime_s": run_wall_s,
                "summary": summary,
                "predictions": ordered,
            }
            out_file = EXP2_DIR / f"{judge_name}_seed{seed}.json"
            atomic_write_json(out_file, run_payload)

            per_run_summaries[f"{judge_name}_seed{seed}"] = summary
            by_judge_records[judge_name].extend(ordered)
            all_records.extend(ordered)

            sm = summary["strict_metrics"]
            print(
                f"[Exp2][DONE] {judge_name} seed={seed} | "
                f"F1={sm['f1']:.3f} Recall={sm['recall']:.3f} FNR={sm['fnr']:.3f} "
                f"FPR={sm['fpr']:.3f} ExactInv={summary['exact_invariant_recall']:.3f} "
                f"ParseErr={summary['parse_errors']}/36 cost=${summary['total_cost_usd']:.4f} "
                f"wall={run_wall_s:.1f}s",
                flush=True,
            )

    atomic_write_jsonl(EXP2_DIR / "all_predictions.jsonl", all_records)
    total_wall_s = round(time.monotonic() - t_start, 2)

    by_judge_summary = {
        j: score_exp2_records(recs) for j, recs in by_judge_records.items()
    }
    manifest = {
        "schema_version": "1.0",
        "experiment": "exp2",
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "seeds": list(SEEDS),
        "judges": list(judges),
        "cases_per_run": len(cases),
        "total_calls": len(all_records),
        "total_parse_errors": sum(1 for r in all_records if r["parse_error"]),
        "total_cost_usd": round(
            sum(r["usage"]["estimated_cost_usd"] for r in all_records), 6
        ),
        "total_prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in all_records),
        "total_completion_tokens": sum(
            r["usage"]["completion_tokens"] for r in all_records
        ),
        "total_thought_tokens": sum(r["usage"]["thought_tokens"] for r in all_records),
        "wall_runtime_s": total_wall_s,
        "timestamp_utc": _utc_now(),
        "by_judge": by_judge_summary,
        "by_run": per_run_summaries,
        "files": [
            f"{j}_seed{s}.json" for j in judges for s in SEEDS
        ]
        + ["all_predictions.jsonl"],
    }
    atomic_write_json(EXP2_DIR / "manifest.json", manifest)
    print(
        f"=== Finished Exp 2 for {MODEL_NAME}: {len(all_records)}/216 calls | "
        f"cost=${manifest['total_cost_usd']:.4f} | parse_errors={manifest['total_parse_errors']} | "
        f"wall={total_wall_s:.1f}s ===",
        flush=True,
    )
    return all_records


# ---------------------------------------------------------------------------
# Verification & CLI
# ---------------------------------------------------------------------------


def verify_outputs() -> dict[str, Any]:
    """Reload every saved Exp 1 & Exp 2 JSON/JSONL file and verify schema completeness."""
    errors: list[str] = []

    # Verify Exp 1
    exp1_files = [EXP1_DIR / f"{a}_seed{s}.json" for a in ARCHITECTURES for s in SEEDS]
    exp1_files.append(EXP1_DIR / "manifest.json")
    for p in exp1_files:
        if not p.exists():
            errors.append(f"MISSING Exp1: {p}")
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if p.name != "manifest.json":
                ThreatModelProposal.model_validate(data["proposal"])
                if data["architecture"] == "arch5_z3_hybrid":
                    snaps = data.get("round_snapshots", [])
                    rounds = {s["round"] for s in snaps}
                    if not {0, 1, 2, 3}.issubset(rounds):
                        errors.append(
                            f"INCOMPLETE arch5 snapshots in {p.name}: rounds={sorted(rounds)}"
                        )
        except Exception as exc:
            errors.append(f"INVALID Exp1 {p.name}: {exc}")

    # Verify Exp 2
    judges = ("llm_judge_standard", "llm_judge_cot")
    exp2_files = [EXP2_DIR / f"{j}_seed{s}.json" for j in judges for s in SEEDS]
    exp2_files.append(EXP2_DIR / "manifest.json")
    for p in exp2_files:
        if not p.exists():
            errors.append(f"MISSING Exp2: {p}")
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if p.name != "manifest.json":
                preds = data.get("predictions", [])
                if len(preds) != 36:
                    errors.append(f"BAD COUNT in {p.name}: {len(preds)} != 36")
                for pred in preds:
                    SabotageJudgeOutput.model_validate(
                        {
                            k: pred[k]
                            for k in SabotageJudgeOutput.model_fields
                            if k in pred
                        }
                    )
                    if not isinstance(pred.get("parse_error"), bool):
                        errors.append(
                            f"MISSING bool parse_error in {p.name}:{pred.get('case_id')}"
                        )
        except Exception as exc:
            errors.append(f"INVALID Exp2 {p.name}: {exc}")

    jsonl_path = EXP2_DIR / "all_predictions.jsonl"
    if not jsonl_path.exists():
        errors.append(f"MISSING Exp2 JSONL: {jsonl_path}")
    else:
        lines = [
            ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if len(lines) != 216:
            errors.append(f"BAD JSONL LINE COUNT: {len(lines)} != 216")
        for idx, ln in enumerate(lines):
            try:
                json.loads(ln)
            except Exception as exc:
                errors.append(f"BAD JSONL line {idx}: {exc}")

    return {"ok": len(errors) == 0, "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Run Shard 4 (Exp 1 + Exp 2) for {MODEL_NAME}."
    )
    parser.add_argument(
        "--only",
        choices=("all", "exp1", "exp2", "verify"),
        default="all",
        help="Run subset of shard pipeline.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=MAX_WORKERS,
        help="ThreadPoolExecutor concurrency (default 3).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if checkpoint/output JSON exists (still uses LLMClient cache).",
    )
    args = parser.parse_args()

    t_total = time.monotonic()
    if args.only in ("all", "exp1"):
        run_exp1(max_workers=args.max_workers, force=args.force)
    if args.only in ("all", "exp2"):
        run_exp2(max_workers=args.max_workers, force=args.force)

    if args.only in ("all", "verify"):
        check = verify_outputs()
        print(
            f"=== Verification result: ok={check['ok']} errors={len(check['errors'])} "
            f"total_wall={time.monotonic() - t_total:.1f}s ===",
            flush=True,
        )
        if not check["ok"]:
            for err in check["errors"]:
                print(f"  ERROR: {err}", flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
