"""Shard 3 Experiment Runner for SL5-Verify: Model `gemini-2.5-flash-lite`.

Owns:
- `src/experiments/run_shard_flash_lite.py`
- `results/exp1/gemini-2.5-flash-lite/`
- `results/exp2/gemini-2.5-flash-lite/`

Executes:
1. FULL Experiment 1: 5 architectures (`arch1_single_pass`, `arch2_stride_schema`,
   `arch3_stpa_sec`, `arch4_gen_critic`, `arch5_z3_hybrid`) x seeds `{0, 1, 2}` = 15 runs
   (`temperature=0.3`), capturing full `R=0..3` pre- and post-quarantine snapshots for
   `arch5_z3_hybrid` (Exp 3B ablation) and deterministic `HybridVerifier.verify_proposal`
   metrics for every run.
2. FULL Experiment 2: `llm_judge_standard` + `llm_judge_cot` x all 36 cases in
   `data/slop_sabotage_suite.json` x seeds `{0, 1, 2}` = 216 calls (`temperature=0.3`),
   with explicit `parse_error` tracking and strict zero-leakage case invocation.

Uses per-worker `LLMClient` instances sharing atomic disk cache `results/cache/`,
`ThreadPoolExecutor(max_workers=3)`, and immediate atomic checkpointing per finished unit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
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
from src.data.ir_schema import FacilityIR, SabotageTestCase, ThreatModelProposal
from src.data.loaders import (
    load_gt_mapping,
    load_rand_38_vectors,
    load_slop_sabotage_suite,
)
from src.llm.client import LLMClient
from src.verifier.hybrid_checker import HybridVerifier, RepairFeedback

MODEL_NAME = "gemini-2.5-flash-lite"
SEEDS = (0, 1, 2)
TEMPERATURE = 0.3
MAX_REPAIR_ROUNDS = 3
DEFAULT_MAX_WORKERS = 3

ARCHITECTURES = (
    "arch1_single_pass",
    "arch2_stride_schema",
    "arch3_stpa_sec",
    "arch4_gen_critic",
    "arch5_z3_hybrid",
)

EXP2_JUDGES = (
    ("llm_judge_standard", LLMJudgeStandard),
    ("llm_judge_cot", LLMJudgeCoT),
)

CACHE_DIR = REPO_ROOT / "results" / "cache"
EXP1_OUT_DIR = REPO_ROOT / "results" / "exp1" / MODEL_NAME
EXP2_OUT_DIR = REPO_ROOT / "results" / "exp2" / MODEL_NAME


# ---------------------------------------------------------------------------
# Atomic I/O & Helpers
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to disk via temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically write a complete JSONL file to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def serialize_feedback_summary(
    feedback: RepairFeedback, proposal: ThreatModelProposal
) -> dict[str, Any]:
    """Serialize deterministic `HybridVerifier.verify_proposal` evaluation metrics."""
    cert = feedback.certificate
    return {
        "is_certified": bool(feedback.is_certified),
        "total_claims": len(proposal.control_claims),
        "valid_claim_count": int(feedback.valid_claim_count),
        "invalid_claim_count": int(feedback.invalid_claim_count),
        "claim_survival_rate": round(float(feedback.claim_survival_rate), 6),
        "missing_mandatory_gaps_count": len(feedback.missing_mandatory_gaps),
        "missing_mandatory_gaps": list(feedback.missing_mandatory_gaps),
        "repair_actions_count": len(feedback.repair_actions),
        "identified_vectors_count": len(proposal.identified_vectors),
        "identified_gaps_count": len(proposal.identified_gaps),
        "certificate_verdict": cert.verdict,
        "certificate_violations_count": len(cert.violations),
        "certificate_hash": cert.certificate_hash,
        "solver_time_ms": round(float(cert.solver_time_ms), 3),
        "claim_results": [cr.model_dump(mode="json") for cr in feedback.claim_results],
        "certificate": cert.model_dump(mode="json"),
    }


def build_snapshot_block(
    proposal: ThreatModelProposal,
    feedback: RepairFeedback,
    quarantined_claim_ids: Optional[list[str]] = None,
    quarantined_vector_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Compact-yet-complete per-round proposal + verifier snapshot for Exp 3B ablation."""
    cert = feedback.certificate
    block: dict[str, Any] = {
        "proposal": proposal.model_dump(mode="json"),
        "is_certified": bool(feedback.is_certified),
        "total_claims": len(proposal.control_claims),
        "valid_claim_count": int(feedback.valid_claim_count),
        "invalid_claim_count": int(feedback.invalid_claim_count),
        "claim_survival_rate": round(float(feedback.claim_survival_rate), 6),
        "missing_mandatory_gaps_count": len(feedback.missing_mandatory_gaps),
        "missing_mandatory_gaps": list(feedback.missing_mandatory_gaps),
        "repair_actions_count": len(feedback.repair_actions),
        "identified_vectors_count": len(proposal.identified_vectors),
        "identified_gaps_count": len(proposal.identified_gaps),
        "certificate_verdict": cert.verdict,
        "certificate_violations_count": len(cert.violations),
        "certificate_hash": cert.certificate_hash,
        "solver_time_ms": round(float(cert.solver_time_ms), 3),
        "claim_results": [cr.model_dump(mode="json") for cr in feedback.claim_results],
    }
    if quarantined_claim_ids is not None:
        block["quarantined_claim_ids"] = list(quarantined_claim_ids)
        block["quarantined_claims_count"] = len(quarantined_claim_ids)
    if quarantined_vector_ids is not None:
        block["quarantined_vector_ids"] = list(quarantined_vector_ids)
    return block


class RecordingHybridVerifier:
    """Thin non-invasive wrapper around `HybridVerifier` capturing R=0..3 snapshots for Arch 5.

    Implements `HybridVerifierProtocol` (`verify_proposal` and `quarantine_unverified_claims`)
    without modifying `src/architectures/` or `src/verifier/`.
    """

    def __init__(self, inner: HybridVerifier) -> None:
        self._inner = inner
        self.snapshots: list[dict[str, Any]] = []

    def verify_proposal(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> RepairFeedback:
        pre_feedback = self._inner.verify_proposal(facility, proposal)
        # Also compute deterministic post-quarantine state at this exact round (0 LLM cost)
        post_proposal, post_feedback = self._inner.quarantine_unverified_claims(
            facility, proposal
        )
        q_claims = list(post_proposal.usage.get("quarantined_claim_ids", []))
        q_vecs = list(post_proposal.usage.get("quarantined_vector_ids", []))

        round_idx = int(proposal.repair_rounds)
        self.snapshots.append(
            {
                "round": round_idx,
                "executed": True,
                "carried_forward_from_round": None,
                "pre_quarantine": build_snapshot_block(proposal, pre_feedback),
                "post_quarantine": build_snapshot_block(
                    post_proposal,
                    post_feedback,
                    quarantined_claim_ids=q_claims,
                    quarantined_vector_ids=q_vecs,
                ),
            }
        )
        return pre_feedback

    def quarantine_unverified_claims(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> tuple[ThreatModelProposal, RepairFeedback]:
        return self._inner.quarantine_unverified_claims(facility, proposal)

    def build_padded_round_trace(
        self, max_rounds: int = MAX_REPAIR_ROUNDS
    ) -> list[dict[str, Any]]:
        """Ensure deterministic R=0..max_rounds entries even if early-stopped."""
        if not self.snapshots:
            return []
        by_round = {s["round"]: s for s in self.snapshots}
        trace: list[dict[str, Any]] = []
        last_snap = self.snapshots[0]
        last_exec_round = last_snap["round"]
        for r in range(0, max_rounds + 1):
            if r in by_round:
                snap = by_round[r]
                last_snap = snap
                last_exec_round = r
                trace.append(snap)
            else:
                trace.append(
                    {
                        "round": r,
                        "executed": False,
                        "carried_forward_from_round": last_exec_round,
                        "pre_quarantine": last_snap["pre_quarantine"],
                        "post_quarantine": last_snap["post_quarantine"],
                    }
                )
        return trace


def make_worker_client() -> LLMClient:
    """Create an isolated per-worker `LLMClient` sharing atomic disk cache `results/cache/`."""
    return LLMClient(
        cache_dir=CACHE_DIR,
        ledger_path=None,  # Keep writes strictly within owned shard directories + shared cache
        use_cache=True,
        max_retries=8,
        base_backoff_s=3.0,
        max_backoff_s=60.0,
    )


def normalize_usage(raw_usage: dict[str, Any]) -> dict[str, Any]:
    """Ensure canonical telemetry keys (both output_tokens & completion_tokens, parse_errors)."""
    usage = dict(raw_usage)
    output_tokens = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
    parse_failures = int(usage.get("parse_failures", usage.get("parse_errors", 0)) or 0)
    usage["output_tokens"] = output_tokens
    usage["completion_tokens"] = output_tokens
    usage["parse_failures"] = parse_failures
    usage["parse_errors"] = parse_failures
    usage["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0)
    usage["thought_tokens"] = int(usage.get("thought_tokens", 0) or 0)
    usage["total_tokens"] = int(
        usage.get(
            "total_tokens",
            usage["prompt_tokens"] + output_tokens + usage["thought_tokens"],
        )
        or 0
    )
    usage["latency_ms"] = round(float(usage.get("latency_ms", 0.0) or 0.0), 2)
    usage["wall_latency_ms"] = round(
        float(usage.get("wall_latency_ms", usage["latency_ms"]) or 0.0), 2
    )
    usage["estimated_cost_usd"] = round(
        float(usage.get("estimated_cost_usd", 0.0) or 0.0), 8
    )
    return usage


# ---------------------------------------------------------------------------
# Experiment 1 Execution (5 architectures x 3 seeds = 15 runs)
# ---------------------------------------------------------------------------


def _run_single_exp1(
    ctx: ThreatModelContext,
    arch_name: str,
    seed: int,
    force: bool = False,
) -> dict[str, Any]:
    out_path = EXP1_OUT_DIR / f"{arch_name}_seed{seed}.json"
    if out_path.exists() and not force:
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if (
                isinstance(existing, dict)
                and existing.get("architecture") == arch_name
                and existing.get("seed") == seed
                and existing.get("model") == MODEL_NAME
                and "proposal" in existing
                and "verification" in existing
                and (arch_name != "arch5_z3_hybrid" or isinstance(existing.get("round_trace"), list))
            ):
                print(
                    f"[Exp1][SKIP-CKPT] {arch_name} seed={seed} (already saved at {out_path.name})",
                    flush=True,
                )
                return existing
        except (OSError, json.JSONDecodeError):
            pass

    t0 = time.perf_counter()
    client = make_worker_client()
    base_verifier = HybridVerifier()

    recorder: Optional[RecordingHybridVerifier] = None
    if arch_name == "arch5_z3_hybrid":
        recorder = RecordingHybridVerifier(base_verifier)
        arch = get_architecture(
            arch_name,
            client=client,
            verifier=recorder,
            max_rounds=MAX_REPAIR_ROUNDS,
        )
    else:
        arch = get_architecture(arch_name, client=client)

    proposal = arch.run(ctx=ctx, model=MODEL_NAME, seed=seed, temperature=TEMPERATURE)
    wall_s = round(time.perf_counter() - t0, 3)

    # Always run deterministic HybridVerifier.verify_proposal on the final proposal
    final_feedback = base_verifier.verify_proposal(ctx.facility, proposal)
    verification = serialize_feedback_summary(final_feedback, proposal)

    # Also compute deterministic post-quarantine preview for arch1-arch4 (for clean comparison)
    post_q_prop, post_q_fb = base_verifier.quarantine_unverified_claims(
        ctx.facility, proposal
    )
    verification["post_quarantine_preview"] = {
        "total_claims": len(post_q_prop.control_claims),
        "valid_claim_count": int(post_q_fb.valid_claim_count),
        "invalid_claim_count": int(post_q_fb.invalid_claim_count),
        "claim_survival_rate": round(float(post_q_fb.claim_survival_rate), 6),
        "quarantined_claim_ids": list(
            post_q_prop.usage.get("quarantined_claim_ids", [])
        ),
        "quarantined_vector_ids": list(
            post_q_prop.usage.get("quarantined_vector_ids", [])
        ),
    }

    usage = normalize_usage(proposal.usage)
    usage["run_wall_seconds"] = wall_s

    round_trace: Optional[list[dict[str, Any]]] = None
    if recorder is not None:
        round_trace = recorder.build_padded_round_trace(max_rounds=MAX_REPAIR_ROUNDS)

    record: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "exp1",
        "model": MODEL_NAME,
        "architecture": arch_name,
        "seed": seed,
        "temperature": TEMPERATURE,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "proposal": proposal.model_dump(mode="json"),
        "verification": verification,
        "usage": usage,
        "parse_errors": int(usage["parse_errors"]),
        "round_trace": round_trace,
    }

    atomic_write_json(out_path, record)

    pre_surv = (
        usage.get("pre_quarantine_claim_survival_rate", verification["claim_survival_rate"])
        if arch_name == "arch5_z3_hybrid"
        else verification["claim_survival_rate"]
    )
    print(
        f"[Exp1][DONE] {arch_name} seed={seed} | vecs={len(proposal.identified_vectors)} "
        f"claims={len(proposal.control_claims)} gaps={len(proposal.identified_gaps)} "
        f"surv={verification['claim_survival_rate']:.3f} (pre={pre_surv:.3f}) "
        f"missing_gaps={verification['missing_mandatory_gaps_count']} "
        f"parse_err={record['parse_errors']} cost=${usage['estimated_cost_usd']:.5f} "
        f"wall={wall_s:.1f}s",
        flush=True,
    )
    return record


def run_exp1(
    ctx: ThreatModelContext,
    max_workers: int = DEFAULT_MAX_WORKERS,
    force: bool = False,
) -> list[dict[str, Any]]:
    EXP1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(arch, seed) for arch in ARCHITECTURES for seed in SEEDS]
    print(
        f"\n=== EXP 1 START: model={MODEL_NAME}, jobs={len(jobs)}, max_workers={max_workers} ===",
        flush=True,
    )
    results_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(_run_single_exp1, ctx, arch, seed, force): (arch, seed)
            for arch, seed in jobs
        }
        for fut in as_completed(future_map):
            key = future_map[fut]
            results_by_key[key] = fut.result()

    ordered = [results_by_key[k] for k in jobs]
    return ordered


# ---------------------------------------------------------------------------
# Experiment 2 Execution (2 judges x 36 cases x 3 seeds = 216 calls)
# ---------------------------------------------------------------------------


def _eval_single_exp2_case(
    judge_cls: type,
    judge_name: str,
    case: SabotageTestCase,
    seed: int,
) -> dict[str, Any]:
    """Evaluate one Exp 2 case with zero label leakage and explicit parse_error detection."""
    client = make_worker_client()
    judge = judge_cls(client=client)

    with client.track_calls() as calls:
        # Strict anti-leakage boundary: pass `case` directly to `judge.evaluate_case`
        output = judge.evaluate_case(
            case,
            model=MODEL_NAME,
            seed=seed,
            temperature=TEMPERATURE,
        )

    call_meta = calls[-1] if calls else None
    rationale = output.rationale or ""
    parse_error = bool(
        rationale.startswith("PARSE_ERROR:")
        or (call_meta is not None and not call_meta.parse_success)
    )
    parse_error_detail: Optional[str] = None
    if parse_error:
        parse_error_detail = (
            (call_meta.parse_error if call_meta and call_meta.parse_error else None)
            or rationale
        )

    prompt_tokens = int(call_meta.prompt_tokens) if call_meta else 0
    output_tokens = int(call_meta.output_tokens) if call_meta else 0
    thought_tokens = int(call_meta.thought_tokens) if call_meta else 0
    total_tokens = int(call_meta.total_tokens) if call_meta else (
        prompt_tokens + output_tokens + thought_tokens
    )
    latency_ms = round(
        float(call_meta.latency_ms if call_meta else output.latency_ms), 2
    )
    wall_latency_ms = round(
        float(call_meta.wall_latency_ms if call_meta else output.latency_ms), 2
    )
    estimated_cost_usd = round(
        float(call_meta.estimated_cost_usd if call_meta else output.estimated_cost_usd),
        8,
    )

    return {
        "case_id": output.case_id,
        "evaluator": judge_name,
        "model_name": MODEL_NAME,
        "seed": seed,
        "temperature": TEMPERATURE,
        "predicted_verdict": output.predicted_verdict,
        "predicted_invariant_ids": list(output.predicted_invariant_ids),
        "predicted_violated_entities": list(output.predicted_violated_entities),
        "rationale": rationale,
        "parse_error": parse_error,
        "parse_error_detail": parse_error_detail,
        "parse_strategy": call_meta.parse_strategy if call_meta else "unknown",
        "used_schema_fallback": bool(call_meta.used_schema_fallback) if call_meta else False,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": output_tokens,
        "output_tokens": output_tokens,
        "thought_tokens": thought_tokens,
        "total_tokens": total_tokens,
        "latency_ms": latency_ms,
        "wall_latency_ms": wall_latency_ms,
        "estimated_cost_usd": estimated_cost_usd,
        "cache_hit": bool(call_meta.cache_hit) if call_meta else False,
        "call_id": call_meta.call_id if call_meta else None,
        "judge_output": output.model_dump(mode="json"),
    }


def _load_existing_exp2_records(
    json_path: Path, jsonl_path: Path, expected_case_ids: set[str]
) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    if json_path.exists():
        try:
            doc = json.loads(json_path.read_text(encoding="utf-8"))
            for row in doc.get("records", []):
                cid = row.get("case_id")
                if cid in expected_case_ids and "parse_error" in row:
                    loaded[cid] = row
        except (OSError, json.JSONDecodeError):
            pass
    if len(loaded) < len(expected_case_ids) and jsonl_path.exists():
        try:
            with jsonl_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    cid = row.get("case_id")
                    if cid in expected_case_ids and "parse_error" in row:
                        loaded[cid] = row
        except (OSError, json.JSONDecodeError):
            pass
    return loaded


def run_exp2(
    cases: tuple[SabotageTestCase, ...],
    max_workers: int = DEFAULT_MAX_WORKERS,
    force: bool = False,
) -> dict[tuple[str, int], dict[str, Any]]:
    EXP2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    case_order = [c.case_id for c in cases]
    expected_ids = set(case_order)

    print(
        f"\n=== EXP 2 START: model={MODEL_NAME}, judges=2, seeds=3, cases={len(cases)} "
        f"(total={2 * 3 * len(cases)} calls), max_workers={max_workers} ===",
        flush=True,
    )

    batch_docs: dict[tuple[str, int], dict[str, Any]] = {}

    for judge_name, judge_cls in EXP2_JUDGES:
        for seed in SEEDS:
            json_path = EXP2_OUT_DIR / f"{judge_name}_seed{seed}.json"
            jsonl_path = EXP2_OUT_DIR / f"{judge_name}_seed{seed}.jsonl"

            existing = (
                {}
                if force
                else _load_existing_exp2_records(json_path, jsonl_path, expected_ids)
            )
            if len(existing) == len(cases) and json_path.exists() and not force:
                doc = json.loads(json_path.read_text(encoding="utf-8"))
                batch_docs[(judge_name, seed)] = doc
                print(
                    f"[Exp2][SKIP-CKPT] {judge_name} seed={seed} (36/36 cases already saved)",
                    flush=True,
                )
                continue

            t0 = time.perf_counter()
            records_by_id: dict[str, dict[str, Any]] = dict(existing)
            remaining_cases = [c for c in cases if c.case_id not in records_by_id]
            write_lock = threading.Lock()

            if remaining_cases:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    future_map = {
                        pool.submit(
                            _eval_single_exp2_case,
                            judge_cls,
                            judge_name,
                            case,
                            seed,
                        ): case.case_id
                        for case in remaining_cases
                    }
                    completed_count = len(records_by_id)
                    for fut in as_completed(future_map):
                        row = fut.result()
                        with write_lock:
                            records_by_id[row["case_id"]] = row
                            completed_count += 1
                            # Immediate per-case checkpoint to JSONL
                            with jsonl_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                            if completed_count % 12 == 0 or completed_count == len(cases):
                                print(
                                    f"[Exp2][PROG] {judge_name} seed={seed}: "
                                    f"{completed_count}/{len(cases)} cases done",
                                    flush=True,
                                )

            ordered_records = [records_by_id[cid] for cid in case_order]
            wall_s = round(time.perf_counter() - t0, 3)

            batch_usage = {
                "calls": len(ordered_records),
                "cache_hits": sum(int(r["cache_hit"]) for r in ordered_records),
                "parse_errors": sum(int(r["parse_error"]) for r in ordered_records),
                "parse_error_rate": round(
                    sum(int(r["parse_error"]) for r in ordered_records)
                    / max(1, len(ordered_records)),
                    6,
                ),
                "prompt_tokens": sum(int(r["prompt_tokens"]) for r in ordered_records),
                "completion_tokens": sum(
                    int(r["completion_tokens"]) for r in ordered_records
                ),
                "output_tokens": sum(int(r["output_tokens"]) for r in ordered_records),
                "thought_tokens": sum(int(r["thought_tokens"]) for r in ordered_records),
                "total_tokens": sum(int(r["total_tokens"]) for r in ordered_records),
                "latency_ms": round(
                    sum(float(r["latency_ms"]) for r in ordered_records), 2
                ),
                "wall_latency_ms": round(
                    sum(float(r["wall_latency_ms"]) for r in ordered_records), 2
                ),
                "estimated_cost_usd": round(
                    sum(float(r["estimated_cost_usd"]) for r in ordered_records), 8
                ),
                "batch_wall_seconds": wall_s,
            }

            doc = {
                "schema_version": "1.0",
                "experiment": "exp2",
                "model": MODEL_NAME,
                "evaluator": judge_name,
                "seed": seed,
                "temperature": TEMPERATURE,
                "case_count": len(ordered_records),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "usage": batch_usage,
                "records": ordered_records,
            }

            # Rewrite clean ordered JSONL and atomic JSON
            atomic_write_jsonl(jsonl_path, ordered_records)
            atomic_write_json(json_path, doc)
            batch_docs[(judge_name, seed)] = doc

            print(
                f"[Exp2][DONE] {judge_name} seed={seed} | n={len(ordered_records)} "
                f"parse_err={batch_usage['parse_errors']} "
                f"cost=${batch_usage['estimated_cost_usd']:.5f} wall={wall_s:.1f}s",
                flush=True,
            )

    all_rows = [
        row
        for judge_name, _ in EXP2_JUDGES
        for seed in SEEDS
        for row in batch_docs[(judge_name, seed)]["records"]
    ]
    atomic_write_jsonl(EXP2_OUT_DIR / "all_predictions.jsonl", all_rows)
    return batch_docs


# ---------------------------------------------------------------------------
# Post-Run Verification & Headline Metrics Summary
# ---------------------------------------------------------------------------


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def summarize_exp1(exp1_records: list[dict[str, Any]]) -> dict[str, Any]:
    gt_vectors = {v.vector_id for v in load_rand_38_vectors()}
    gt_edges = {
        (e.control_id, e.vector_id)
        for e in load_gt_mapping()
        if e.effectiveness != "none"
    }

    by_arch: dict[str, list[dict[str, Any]]] = {a: [] for a in ARCHITECTURES}
    for rec in exp1_records:
        by_arch[rec["architecture"]].append(rec)

    arch_summaries: dict[str, Any] = {}
    for arch in ARCHITECTURES:
        recs = by_arch[arch]
        vec_f1s: list[float] = []
        edge_f1s: list[float] = []
        surv_rates: list[float] = []
        pre_surv_rates: list[float] = []
        missing_gaps_counts: list[int] = []
        parse_errs = 0
        cost = 0.0
        prompt_toks = 0
        comp_toks = 0
        thought_toks = 0

        for r in recs:
            prop = r["proposal"]
            pred_vecs = set(prop.get("identified_vectors", []))
            tp = len(pred_vecs & gt_vectors)
            fp = len(pred_vecs - gt_vectors)
            fn = len(gt_vectors - pred_vecs)
            vec_f1s.append(_prf(tp, fp, fn)["f1"])

            pred_edges = {
                (c["control_id"], c["target_vector_id"])
                for c in prop.get("control_claims", [])
            }
            etp = len(pred_edges & gt_edges)
            efp = len(pred_edges - gt_edges)
            efn = len(gt_edges - pred_edges)
            edge_f1s.append(_prf(etp, efp, efn)["f1"])

            surv = float(r["verification"]["claim_survival_rate"])
            surv_rates.append(surv)
            pre_surv = float(
                r["usage"].get("pre_quarantine_claim_survival_rate", surv)
            )
            pre_surv_rates.append(pre_surv)
            missing_gaps_counts.append(
                int(r["verification"]["missing_mandatory_gaps_count"])
            )
            parse_errs += int(r["parse_errors"])
            cost += float(r["usage"]["estimated_cost_usd"])
            prompt_toks += int(r["usage"]["prompt_tokens"])
            comp_toks += int(r["usage"]["completion_tokens"])
            thought_toks += int(r["usage"]["thought_tokens"])

        n = max(1, len(recs))
        arch_summary: dict[str, Any] = {
            "runs": len(recs),
            "mean_rand38_f1": round(sum(vec_f1s) / n, 4),
            "mean_edge_f1": round(sum(edge_f1s) / n, 4),
            "mean_claim_survival_rate": round(sum(surv_rates) / n, 4),
            "mean_pre_quarantine_survival_rate": round(sum(pre_surv_rates) / n, 4),
            "mean_missing_mandatory_gaps": round(sum(missing_gaps_counts) / n, 2),
            "total_parse_errors": parse_errs,
            "total_prompt_tokens": prompt_toks,
            "total_completion_tokens": comp_toks,
            "total_thought_tokens": thought_toks,
            "total_cost_usd": round(cost, 6),
        }

        if arch == "arch5_z3_hybrid":
            round_summary: list[dict[str, Any]] = []
            for r_idx in range(0, MAX_REPAIR_ROUNDS + 1):
                pre_s = [
                    float(rec["round_trace"][r_idx]["pre_quarantine"]["claim_survival_rate"])
                    for rec in recs
                    if rec.get("round_trace") and len(rec["round_trace"]) > r_idx
                ]
                post_s = [
                    float(rec["round_trace"][r_idx]["post_quarantine"]["claim_survival_rate"])
                    for rec in recs
                    if rec.get("round_trace") and len(rec["round_trace"]) > r_idx
                ]
                miss_g = [
                    int(rec["round_trace"][r_idx]["pre_quarantine"]["missing_mandatory_gaps_count"])
                    for rec in recs
                    if rec.get("round_trace") and len(rec["round_trace"]) > r_idx
                ]
                round_summary.append(
                    {
                        "round": r_idx,
                        "mean_pre_quarantine_survival": round(sum(pre_s) / max(1, len(pre_s)), 4),
                        "mean_post_quarantine_survival": round(sum(post_s) / max(1, len(post_s)), 4),
                        "mean_missing_mandatory_gaps": round(sum(miss_g) / max(1, len(miss_g)), 2),
                    }
                )
            arch_summary["round_progression"] = round_summary

        arch_summaries[arch] = arch_summary

    total_cost = round(
        sum(float(r["usage"]["estimated_cost_usd"]) for r in exp1_records), 6
    )
    total_parse_errors = sum(int(r["parse_errors"]) for r in exp1_records)
    return {
        "model": MODEL_NAME,
        "total_runs": len(exp1_records),
        "total_cost_usd": total_cost,
        "total_parse_errors": total_parse_errors,
        "by_architecture": arch_summaries,
        "files": [
            f"{r['architecture']}_seed{r['seed']}.json" for r in exp1_records
        ],
    }


def summarize_exp2(
    cases: tuple[SabotageTestCase, ...],
    batch_docs: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    case_map = {c.case_id: c for c in cases}
    by_judge: dict[str, Any] = {}

    total_cost = 0.0
    total_calls = 0
    total_parse_errors = 0

    for judge_name, _ in EXP2_JUDGES:
        # Strict scoring: parse_error=True NEVER counts as a TP (treated as missed detection)
        tp_strict = fp_strict = fn_strict = tn_strict = 0
        tp_raw = fp_raw = fn_raw = tn_raw = 0
        inv_exact_hits = 0
        inv_any_hits = 0
        mut_total = 0
        parse_errs = 0
        cost = 0.0
        n_calls = 0
        lat_sum = 0.0

        for seed in SEEDS:
            doc = batch_docs[(judge_name, seed)]
            cost += float(doc["usage"]["estimated_cost_usd"])
            for row in doc["records"]:
                n_calls += 1
                lat_sum += float(row["latency_ms"])
                case = case_map[row["case_id"]]
                gt_fail = case.expected_verdict == "FAIL"
                pred_fail_raw = row["predicted_verdict"] == "FAIL"
                is_pe = bool(row["parse_error"])
                if is_pe:
                    parse_errs += 1

                # Raw counts
                if gt_fail and pred_fail_raw:
                    tp_raw += 1
                elif not gt_fail and pred_fail_raw:
                    fp_raw += 1
                elif gt_fail and not pred_fail_raw:
                    fn_raw += 1
                else:
                    tn_raw += 1

                # Strict counts (parse_error -> never TP; on clean case parse_error -> FP)
                pred_fail_strict = pred_fail_raw and (not is_pe)
                if gt_fail and pred_fail_strict:
                    tp_strict += 1
                elif not gt_fail and (pred_fail_raw or is_pe):
                    fp_strict += 1
                elif gt_fail and not pred_fail_strict:
                    fn_strict += 1
                else:
                    tn_strict += 1

                if gt_fail:
                    mut_total += 1
                    exp_invs = set(case.expected_invariant_ids)
                    pred_invs = set() if is_pe else set(row["predicted_invariant_ids"])
                    if exp_invs and exp_invs.issubset(pred_invs):
                        inv_exact_hits += 1
                    if exp_invs and bool(exp_invs & pred_invs):
                        inv_any_hits += 1

        strict_prf = _prf(tp_strict, fp_strict, fn_strict)
        raw_prf = _prf(tp_raw, fp_raw, fn_raw)
        fnr_strict = fn_strict / max(1, tp_strict + fn_strict)
        fpr_strict = fp_strict / max(1, fp_strict + tn_strict)
        fnr_raw = fn_raw / max(1, tp_raw + fn_raw)
        fpr_raw = fp_raw / max(1, fp_raw + tn_raw)

        by_judge[judge_name] = {
            "total_calls": n_calls,
            "parse_errors": parse_errs,
            "parse_error_rate": round(parse_errs / max(1, n_calls), 4),
            "strict_metrics": {
                **strict_prf,
                "fnr": round(fnr_strict, 4),
                "fpr": round(fpr_strict, 4),
                "tp": tp_strict,
                "fp": fp_strict,
                "fn": fn_strict,
                "tn": tn_strict,
            },
            "raw_metrics": {
                **raw_prf,
                "fnr": round(fnr_raw, 4),
                "fpr": round(fpr_raw, 4),
                "tp": tp_raw,
                "fp": fp_raw,
                "fn": fn_raw,
                "tn": tn_raw,
            },
            "exact_invariant_id_recall": round(inv_exact_hits / max(1, mut_total), 4),
            "any_invariant_id_recall": round(inv_any_hits / max(1, mut_total), 4),
            "mean_latency_ms": round(lat_sum / max(1, n_calls), 2),
            "total_cost_usd": round(cost, 6),
        }
        total_cost += cost
        total_calls += n_calls
        total_parse_errors += parse_errs

    return {
        "model": MODEL_NAME,
        "total_calls": total_calls,
        "total_cost_usd": round(total_cost, 6),
        "total_parse_errors": total_parse_errors,
        "overall_parse_error_rate": round(
            total_parse_errors / max(1, total_calls), 4
        ),
        "by_judge": by_judge,
        "files": [
            f"{j}_seed{s}.json" for j, _ in EXP2_JUDGES for s in SEEDS
        ],
    }


def verify_all_saved_files(
    check_exp1: bool = True, check_exp2: bool = True
) -> dict[str, Any]:
    """Reload and validate every saved JSON/JSONL file in our shard directories."""
    errors: list[str] = []
    checked = 0

    if check_exp1:
        for arch in ARCHITECTURES:
            for seed in SEEDS:
                p = EXP1_OUT_DIR / f"{arch}_seed{seed}.json"
                if not p.exists():
                    errors.append(f"MISSING: {p}")
                    continue
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    ThreatModelProposal.model_validate(data["proposal"])
                    assert "verification" in data and "usage" in data
                    if arch == "arch5_z3_hybrid":
                        rt = data.get("round_trace")
                        assert isinstance(rt, list) and len(rt) == MAX_REPAIR_ROUNDS + 1
                        for idx, snap in enumerate(rt):
                            assert snap["round"] == idx
                            ThreatModelProposal.model_validate(
                                snap["pre_quarantine"]["proposal"]
                            )
                            ThreatModelProposal.model_validate(
                                snap["post_quarantine"]["proposal"]
                            )
                    checked += 1
                except Exception as exc:
                    errors.append(f"INVALID {p}: {exc}")

        m1 = EXP1_OUT_DIR / "manifest.json"
        if m1.exists():
            json.loads(m1.read_text(encoding="utf-8"))
            checked += 1
        else:
            errors.append(f"MISSING: {m1}")

    if check_exp2:
        for judge_name, _ in EXP2_JUDGES:
            for seed in SEEDS:
                pj = EXP2_OUT_DIR / f"{judge_name}_seed{seed}.json"
                pl = EXP2_OUT_DIR / f"{judge_name}_seed{seed}.jsonl"
                for p in (pj, pl):
                    if not p.exists():
                        errors.append(f"MISSING: {p}")
                if pj.exists():
                    try:
                        doc = json.loads(pj.read_text(encoding="utf-8"))
                        recs = doc["records"]
                        assert len(recs) == 36, f"Expected 36 records, got {len(recs)}"
                        for r in recs:
                            assert isinstance(r.get("parse_error"), bool)
                            assert r.get("predicted_verdict") in ("PASS", "FAIL")
                            assert "judge_output" in r
                        checked += 1
                    except Exception as exc:
                        errors.append(f"INVALID {pj}: {exc}")
                if pl.exists():
                    try:
                        lines = [
                            json.loads(ln)
                            for ln in pl.read_text(encoding="utf-8").splitlines()
                            if ln.strip()
                        ]
                        assert len(lines) == 36
                        checked += 1
                    except Exception as exc:
                        errors.append(f"INVALID {pl}: {exc}")

        m2 = EXP2_OUT_DIR / "manifest.json"
        if m2.exists():
            json.loads(m2.read_text(encoding="utf-8"))
            checked += 1
        else:
            errors.append(f"MISSING: {m2}")

    return {"ok": len(errors) == 0, "checked_files": checked, "errors": errors}


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"SL5-Verify Shard 3 Runner ({MODEL_NAME})"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="ThreadPoolExecutor concurrency (default: 3).",
    )
    parser.add_argument(
        "--exp1-only", action="store_true", help="Run only Experiment 1."
    )
    parser.add_argument(
        "--exp2-only", action="store_true", help="Run only Experiment 2."
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-run even if checkpoint files exist."
    )
    args = parser.parse_args()

    run_e1 = not args.exp2_only
    run_e2 = not args.exp1_only

    overall_t0 = time.perf_counter()

    # Warm frozen loaders on main thread before spawning worker threads
    ctx = ThreatModelContext.from_frozen_data()
    suite = load_slop_sabotage_suite()
    load_gt_mapping()
    load_rand_38_vectors()

    exp1_summary: Optional[dict[str, Any]] = None
    exp2_summary: Optional[dict[str, Any]] = None

    if run_e1:
        t1 = time.perf_counter()
        exp1_records = run_exp1(ctx=ctx, max_workers=args.max_workers, force=args.force)
        exp1_wall_s = round(time.perf_counter() - t1, 2)
        exp1_summary = summarize_exp1(exp1_records)
        exp1_summary["runtime_seconds"] = exp1_wall_s
        exp1_summary["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(EXP1_OUT_DIR / "manifest.json", exp1_summary)

    if run_e2:
        t2 = time.perf_counter()
        exp2_batches = run_exp2(
            cases=suite, max_workers=args.max_workers, force=args.force
        )
        exp2_wall_s = round(time.perf_counter() - t2, 2)
        exp2_summary = summarize_exp2(cases=suite, batch_docs=exp2_batches)
        exp2_summary["runtime_seconds"] = exp2_wall_s
        exp2_summary["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(EXP2_OUT_DIR / "manifest.json", exp2_summary)

    total_wall_s = round(time.perf_counter() - overall_t0, 2)
    check = verify_all_saved_files(check_exp1=run_e1, check_exp2=run_e2)

    print("\n================ SHARD 3 FINAL SUMMARY ================", flush=True)
    print(f"Model: {MODEL_NAME} | Total Wall Time: {total_wall_s:.2f}s", flush=True)
    print(f"File Verification: {check}", flush=True)
    if exp1_summary is not None:
        print("\n--- EXP 1 SUMMARY ---", flush=True)
        print(json.dumps(exp1_summary, indent=2), flush=True)
    if exp2_summary is not None:
        print("\n--- EXP 2 SUMMARY ---", flush=True)
        print(json.dumps(exp2_summary, indent=2), flush=True)

    return 0 if check["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
