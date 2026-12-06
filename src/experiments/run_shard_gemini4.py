"""Shard 6 Experiment Runner (Frontier Gemini 4 Tier: `gemini-4-neon` & `gemini-4-hydrogen`).

Owns exclusively:
  - `src/experiments/run_shard_gemini4.py`
  - `results/exp1/gemini-4-neon/`
  - `results/exp2/gemini-4-neon/`
  - `results/exp2/gemini-4-hydrogen/`
  (plus shared atomic response cache `results/cache/` via `LLMClient`).

Executes:
  - FULL Experiment 1 (`gemini-4-neon`): 5 architectures x 3 seeds (`{0, 1, 2}`,
    `temperature=0.3`, `max_workers=2`) = 15 runs, including full `R=0..3` pre-quarantine
    and post-quarantine snapshots for `arch5_z3_hybrid`.
  - FULL Experiment 2 (`gemini-4-neon` with `max_workers=2`, and `gemini-4-hydrogen` with
    `max_workers=3`): `llm_judge_standard` + `llm_judge_cot` x 36 zero-leakage cases x
    3 seeds (`{0, 1, 2}`, `temperature=0.3`) = 216 calls per model (432 calls total), with
    explicit `parse_error: bool` tracking (#24) and per-case checkpointing.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional
import uuid

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pydantic import ValidationError

from src.analysis.metrics import score_exp2_predictions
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
    load_rand_38_vectors,
    load_slop_sabotage_suite,
)
from src.llm.client import LLMClient
from src.verifier.hybrid_checker import HybridVerifier, RepairFeedback

MODEL_NEON = "gemini-4-neon"
MODEL_HYDROGEN = "gemini-4-hydrogen"
SEEDS: tuple[int, ...] = (0, 1, 2)
TEMPERATURE = 0.3
NEON_MAX_WORKERS = 2
HYDROGEN_MAX_WORKERS = 3

ARCHITECTURES: tuple[str, ...] = (
    "arch1_single_pass",
    "arch2_stride_schema",
    "arch3_stpa_sec",
    "arch4_gen_critic",
    "arch5_z3_hybrid",
)
JUDGES: tuple[tuple[str, type[LLMJudgeStandard] | type[LLMJudgeCoT]], ...] = (
    ("llm_judge_standard", LLMJudgeStandard),
    ("llm_judge_cot", LLMJudgeCoT),
)

CACHE_DIR = REPO_ROOT / "results" / "cache"
EXP1_NEON_DIR = REPO_ROOT / "results" / "exp1" / MODEL_NEON
EXP2_NEON_DIR = REPO_ROOT / "results" / "exp2" / MODEL_NEON
EXP2_HYDROGEN_DIR = REPO_ROOT / "results" / "exp2" / MODEL_HYDROGEN


# ---------------------------------------------------------------------------
# Atomic Disk I/O Helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=True)
    os.replace(tmp, path)


def _atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    os.replace(tmp, path)


def _make_client(ledger_path: Optional[Path], max_retries: int = 2) -> LLMClient:
    """Create an isolated per-worker LLMClient sharing the atomic disk cache."""
    return LLMClient(
        cache_dir=CACHE_DIR,
        ledger_path=ledger_path,
        use_cache=True,
        max_retries=max_retries,
        base_backoff_s=2.0,
        max_backoff_s=30.0,
        min_request_interval_s=0.5,
    )


class SpendCapError(RuntimeError):
    """Raised immediately when the API returns a project monthly spend-cap 429."""


def _is_spend_cap_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "monthly spending cap" in msg or "project spend cap" in msg


# ---------------------------------------------------------------------------
# Snapshot-Recording Verifier Wrapper (Zero Extra LLM Calls for Exp 3B)
# ---------------------------------------------------------------------------


def _serialize_verification(feedback: RepairFeedback) -> dict[str, Any]:
    cert = feedback.certificate
    total_claims = len(feedback.claim_results)
    return {
        "is_certified": bool(feedback.is_certified),
        "verdict": cert.verdict,
        "total_claim_count": total_claims,
        "valid_claim_count": int(feedback.valid_claim_count),
        "invalid_claim_count": int(feedback.invalid_claim_count),
        "claim_survival_rate": round(float(feedback.claim_survival_rate), 6),
        "missing_mandatory_gaps": list(feedback.missing_mandatory_gaps),
        "missing_mandatory_gaps_count": len(feedback.missing_mandatory_gaps),
        "repair_actions_count": len(feedback.repair_actions),
        "claim_results": [cr.model_dump(mode="json") for cr in feedback.claim_results],
        "certificate_violations_count": len(cert.violations),
        "solver_time_ms": round(float(cert.solver_time_ms), 3),
        "certificate": cert.model_dump(mode="json"),
    }


def _serialize_round_snapshot(
    proposal: ThreatModelProposal,
    feedback: RepairFeedback,
    quarantined_claim_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    cert = feedback.certificate
    snap: dict[str, Any] = {
        "identified_vectors": list(proposal.identified_vectors),
        "control_claims": [c.model_dump(mode="json") for c in proposal.control_claims],
        "identified_gaps": [g.model_dump(mode="json") for g in proposal.identified_gaps],
        "total_vectors": len(proposal.identified_vectors),
        "total_claims": len(proposal.control_claims),
        "total_gaps": len(proposal.identified_gaps),
        "valid_claim_count": int(feedback.valid_claim_count),
        "invalid_claim_count": int(feedback.invalid_claim_count),
        "claim_survival_rate": round(float(feedback.claim_survival_rate), 6),
        "missing_mandatory_gaps": list(feedback.missing_mandatory_gaps),
        "missing_mandatory_gaps_count": len(feedback.missing_mandatory_gaps),
        "repair_actions_count": len(feedback.repair_actions),
        "is_certified": bool(feedback.is_certified),
        "certificate_verdict": cert.verdict,
        "certificate_violations_count": len(cert.violations),
        "solver_time_ms": round(float(cert.solver_time_ms), 3),
    }
    if quarantined_claim_ids is not None:
        snap["quarantined_claim_ids"] = list(quarantined_claim_ids)
        snap["quarantined_claims_count"] = len(quarantined_claim_ids)
    return snap


class SnapshotRecordingVerifier:
    """Transparent proxy around `HybridVerifier` capturing R=0..3 pre/post-quarantine snapshots."""

    def __init__(self, inner: HybridVerifier) -> None:
        self._inner = inner
        self.round_trace: list[dict[str, Any]] = []
        self.last_pre_quarantine_feedback: Optional[RepairFeedback] = None
        self.final_post_quarantine_feedback: Optional[RepairFeedback] = None

    def verify_proposal(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> RepairFeedback:
        pre_fb = self._inner.verify_proposal(facility, proposal)
        self.last_pre_quarantine_feedback = pre_fb
        post_prop, post_fb = self._inner.quarantine_unverified_claims(facility, proposal)
        q_ids = list(post_prop.usage.get("quarantined_claim_ids", []))
        self.round_trace.append(
            {
                "round": int(proposal.repair_rounds),
                "pre_quarantine": _serialize_round_snapshot(proposal, pre_fb),
                "post_quarantine": _serialize_round_snapshot(
                    post_prop, post_fb, quarantined_claim_ids=q_ids
                ),
            }
        )
        return pre_fb

    def quarantine_unverified_claims(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> tuple[ThreatModelProposal, RepairFeedback]:
        cleaned, final_fb = self._inner.quarantine_unverified_claims(facility, proposal)
        self.final_post_quarantine_feedback = final_fb
        return cleaned, final_fb


# ---------------------------------------------------------------------------
# Experiment 1 Execution (`gemini-4-neon`)
# ---------------------------------------------------------------------------


def _normalize_usage(raw_usage: dict[str, Any]) -> dict[str, Any]:
    out_toks = int(raw_usage.get("output_tokens", raw_usage.get("completion_tokens", 0)))
    prompt_toks = int(raw_usage.get("prompt_tokens", 0))
    thought_toks = int(raw_usage.get("thought_tokens", 0))
    total_toks = int(
        raw_usage.get("total_tokens", prompt_toks + out_toks + thought_toks)
    )
    return {
        "calls": int(raw_usage.get("calls", 0)),
        "cache_hits": int(raw_usage.get("cache_hits", 0)),
        "prompt_tokens": prompt_toks,
        "completion_tokens": out_toks,
        "output_tokens": out_toks,
        "thought_tokens": thought_toks,
        "total_tokens": total_toks,
        "latency_ms": round(float(raw_usage.get("latency_ms", 0.0)), 2),
        "wall_latency_ms": round(float(raw_usage.get("wall_latency_ms", 0.0)), 2),
        "estimated_cost_usd": round(float(raw_usage.get("estimated_cost_usd", 0.0)), 8),
        "call_ids": list(raw_usage.get("call_ids", [])),
    }


def _compute_vector_prf(predicted: list[str], ground_truth: set[str]) -> dict[str, float]:
    pred_set = {v.strip().upper() for v in predicted if v and v.strip()}
    tp = len(pred_set & ground_truth)
    fp = len(pred_set - ground_truth)
    fn = len(ground_truth - pred_set)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
    }


def _is_valid_exp1_checkpoint(path: Path, arch: str) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False
        for key in ("proposal", "verification", "usage", "parse_errors"):
            if key not in data:
                return False
        ThreatModelProposal.model_validate(data["proposal"])
        if arch == "arch5_z3_hybrid":
            if not isinstance(data.get("round_trace"), list) or len(data["round_trace"]) == 0:
                return False
        return True
    except (OSError, json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        print(f"[Exp1][WARN] Invalid checkpoint {path.name}: {exc}", flush=True)
        return False


def run_single_exp1(
    arch: str,
    seed: int,
    gt_vectors: set[str],
    force: bool = False,
) -> dict[str, Any]:
    out_path = EXP1_NEON_DIR / f"{arch}_seed{seed}.json"
    if not force and _is_valid_exp1_checkpoint(out_path, arch):
        print(f"[Exp1][SKIP-CACHED] {MODEL_NEON} | {arch} seed={seed}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print(f"[Exp1][START] {MODEL_NEON} | {arch} | seed={seed}", flush=True)

    # Fresh per-worker context, client, and verifier (QA #24 thread isolation)
    ctx = ThreatModelContext.from_frozen_data()
    client = _make_client(EXP1_NEON_DIR / f"llm_calls_{arch}_seed{seed}.jsonl")
    base_verifier = HybridVerifier()

    recorder: Optional[SnapshotRecordingVerifier] = None
    if arch == "arch5_z3_hybrid":
        recorder = SnapshotRecordingVerifier(base_verifier)
        runner = get_architecture(arch, client=client, verifier=recorder, max_rounds=3)
    else:
        runner = get_architecture(arch, client=client)

    proposal = runner.run(ctx=ctx, model=MODEL_NEON, seed=seed, temperature=TEMPERATURE)

    if arch == "arch5_z3_hybrid" and recorder is not None:
        final_feedback = (
            recorder.final_post_quarantine_feedback
            if recorder.final_post_quarantine_feedback is not None
            else base_verifier.verify_proposal(ctx.facility, proposal)
        )
        pre_q_feedback = (
            recorder.last_pre_quarantine_feedback
            if recorder.last_pre_quarantine_feedback is not None
            else final_feedback
        )
        round_trace: Optional[list[dict[str, Any]]] = recorder.round_trace
    else:
        final_feedback = base_verifier.verify_proposal(ctx.facility, proposal)
        pre_q_feedback = final_feedback
        round_trace = None

    wall_s = round(time.perf_counter() - t0, 3)
    norm_usage = _normalize_usage(proposal.usage)
    parse_errors = int(proposal.usage.get("parse_failures", 0))
    session_parse_errors = sum(int(not c.parse_success) for c in client.session_calls)
    parse_errors = max(parse_errors, session_parse_errors)

    vec_metrics = _compute_vector_prf(proposal.identified_vectors, gt_vectors)
    verification_dict = _serialize_verification(final_feedback)
    pre_q_verification_dict = _serialize_verification(pre_q_feedback)

    record: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "exp1",
        "model": MODEL_NEON,
        "architecture": arch,
        "seed": seed,
        "temperature": TEMPERATURE,
        "facility_id": ctx.facility.facility_id,
        "timestamp_utc": _utc_now(),
        "wall_runtime_s": wall_s,
        "parse_errors": parse_errors,
        "usage": norm_usage,
        "quick_metrics": {
            "rand38_vector_precision": vec_metrics["precision"],
            "rand38_vector_recall": vec_metrics["recall"],
            "rand38_vector_f1": vec_metrics["f1"],
            "identified_vectors_count": len(proposal.identified_vectors),
            "control_claims_count": len(proposal.control_claims),
            "identified_gaps_count": len(proposal.identified_gaps),
            "cross_stream_gaps_count": sum(
                int(g.is_cross_stream) for g in proposal.identified_gaps
            ),
            "claim_survival_rate": verification_dict["claim_survival_rate"],
            "pre_quarantine_claim_survival_rate": pre_q_verification_dict[
                "claim_survival_rate"
            ],
            "missing_mandatory_gaps_count": verification_dict[
                "missing_mandatory_gaps_count"
            ],
            "is_certified": verification_dict["is_certified"],
        },
        "verification": verification_dict,
        "pre_quarantine_verification": pre_q_verification_dict,
        "round_trace": round_trace,
        "proposal": proposal.model_dump(mode="json"),
    }

    _atomic_write_json(out_path, record)
    print(
        f"[Exp1][DONE] {MODEL_NEON} | {arch} seed={seed} | F1={vec_metrics['f1']:.3f} "
        f"surv={verification_dict['claim_survival_rate']:.3f} "
        f"(preQ={pre_q_verification_dict['claim_survival_rate']:.3f}) "
        f"gaps={len(proposal.identified_gaps)} miss={verification_dict['missing_mandatory_gaps_count']} "
        f"cost=${norm_usage['estimated_cost_usd']:.4f} parse_err={parse_errors} t={wall_s:.1f}s",
        flush=True,
    )
    return record


def _write_exp1_neon_manifest(
    total_runtime_s: float = 0.0,
    spend_cap_stopped: bool = False,
) -> dict[str, Any]:
    """Scan all valid saved Exp 1 neon JSONs and atomically write manifest.json."""
    EXP1_NEON_DIR.mkdir(parents=True, exist_ok=True)
    results_map: dict[tuple[str, int], dict[str, Any]] = {}
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            p = EXP1_NEON_DIR / f"{arch}_seed{seed}.json"
            if _is_valid_exp1_checkpoint(p, arch):
                results_map[(arch, seed)] = json.loads(p.read_text(encoding="utf-8"))

    ordered_keys = [
        (arch, seed)
        for arch in ARCHITECTURES
        for seed in SEEDS
        if (arch, seed) in results_map
    ]
    ordered_records = [results_map[k] for k in ordered_keys]

    by_arch: dict[str, dict[str, Any]] = {}
    for arch in ARCHITECTURES:
        recs = [results_map[(arch, s)] for s in SEEDS if (arch, s) in results_map]
        if not recs:
            continue
        by_arch[arch] = {
            "runs": len(recs),
            "seeds_completed": [r["seed"] for r in recs],
            "mean_rand38_f1": round(
                sum(r["quick_metrics"]["rand38_vector_f1"] for r in recs) / len(recs), 6
            ),
            "mean_claim_survival_rate": round(
                sum(r["quick_metrics"]["claim_survival_rate"] for r in recs) / len(recs),
                6,
            ),
            "mean_pre_quarantine_survival_rate": round(
                sum(
                    r["quick_metrics"]["pre_quarantine_claim_survival_rate"]
                    for r in recs
                )
                / len(recs),
                6,
            ),
            "mean_identified_gaps": round(
                sum(r["quick_metrics"]["identified_gaps_count"] for r in recs) / len(recs),
                2,
            ),
            "mean_missing_mandatory_gaps": round(
                sum(r["quick_metrics"]["missing_mandatory_gaps_count"] for r in recs)
                / len(recs),
                2,
            ),
            "total_parse_errors": sum(r["parse_errors"] for r in recs),
            "total_cost_usd": round(
                sum(r["usage"]["estimated_cost_usd"] for r in recs), 6
            ),
            "total_tokens": sum(r["usage"]["total_tokens"] for r in recs),
        }

    manifest = {
        "schema_version": "1.0",
        "experiment": "exp1",
        "model": MODEL_NEON,
        "pricing_is_provisional": True,
        "temperature": TEMPERATURE,
        "seeds": list(SEEDS),
        "architectures": list(ARCHITECTURES),
        "total_runs": len(ordered_records),
        "is_partial": len(ordered_records) < len(ARCHITECTURES) * len(SEEDS),
        "spend_cap_stopped": spend_cap_stopped,
        "timestamp_utc": _utc_now(),
        "total_runtime_s": round(total_runtime_s, 3),
        "total_cost_usd": round(
            sum(r["usage"]["estimated_cost_usd"] for r in ordered_records), 6
        ),
        "total_prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in ordered_records),
        "total_completion_tokens": sum(
            r["usage"]["completion_tokens"] for r in ordered_records
        ),
        "total_thought_tokens": sum(
            r["usage"]["thought_tokens"] for r in ordered_records
        ),
        "total_tokens": sum(r["usage"]["total_tokens"] for r in ordered_records),
        "total_parse_errors": sum(r["parse_errors"] for r in ordered_records),
        "by_architecture": by_arch,
        "files": [f"{arch}_seed{seed}.json" for arch, seed in ordered_keys],
    }
    _atomic_write_json(EXP1_NEON_DIR / "manifest.json", manifest)
    return manifest


def run_exp1_neon(
    force: bool = False,
    architectures: tuple[str, ...] = ARCHITECTURES,
    seeds: tuple[int, ...] = SEEDS,
    max_workers: int = NEON_MAX_WORKERS,
) -> dict[str, Any]:
    EXP1_NEON_DIR.mkdir(parents=True, exist_ok=True)
    gt_vectors = {v.vector_id for v in load_rand_38_vectors()}
    tasks = [(arch, seed) for arch in architectures for seed in seeds]

    t0 = time.perf_counter()
    spend_cap_hit = False
    if max_workers <= 1:
        for arch, seed in tasks:
            try:
                run_single_exp1(arch, seed, gt_vectors, force)
            except RuntimeError as exc:
                if _is_spend_cap_error(exc):
                    print(
                        f"[Exp1][SPEND-CAP] Stopping cleanly at {arch} seed={seed}: {exc}",
                        flush=True,
                    )
                    spend_cap_hit = True
                    break
                raise
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(run_single_exp1, arch, seed, gt_vectors, force): (arch, seed)
                for arch, seed in tasks
            }
            for fut in as_completed(futs):
                arch, seed = futs[fut]
                try:
                    fut.result()
                except RuntimeError as exc:
                    if _is_spend_cap_error(exc):
                        print(
                            f"[Exp1][SPEND-CAP] Stopping cleanly at {arch} seed={seed}: {exc}",
                            flush=True,
                        )
                        spend_cap_hit = True
                        for pending_fut in futs:
                            pending_fut.cancel()
                        break
                    raise

    total_runtime_s = round(time.perf_counter() - t0, 3)
    return _write_exp1_neon_manifest(
        total_runtime_s=total_runtime_s,
        spend_cap_stopped=spend_cap_hit,
    )


# ---------------------------------------------------------------------------
# Experiment 2 Execution (`gemini-4-neon` & `gemini-4-hydrogen`)
# ---------------------------------------------------------------------------


def _load_exp2_checkpoint(
    json_path: Path, jsonl_path: Path
) -> dict[str, dict[str, Any]]:
    """Reload already-completed valid case records for resumability."""
    loaded: dict[str, dict[str, Any]] = {}
    if json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            for item in data.get("cases", []):
                if isinstance(item, dict) and "case_id" in item and "parse_error" in item:
                    SabotageJudgeOutput.model_validate(
                        {
                            k: item[k]
                            for k in SabotageJudgeOutput.model_fields
                            if k in item
                        }
                    )
                    loaded[item["case_id"]] = item
        except (OSError, json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            print(f"[Exp2][WARN] Invalid JSON checkpoint {json_path.name}: {exc}", flush=True)
            loaded.clear()
    if jsonl_path.exists():
        try:
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if isinstance(item, dict) and "case_id" in item and "parse_error" in item:
                    SabotageJudgeOutput.model_validate(
                        {
                            k: item[k]
                            for k in SabotageJudgeOutput.model_fields
                            if k in item
                        }
                    )
                    loaded[item["case_id"]] = item
        except (OSError, json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            print(f"[Exp2][WARN] Partial JSONL checkpoint {jsonl_path.name}: {exc}", flush=True)
    return loaded


def _eval_single_exp2_case(
    model: str,
    judge_cls: type[LLMJudgeStandard] | type[LLMJudgeCoT],
    case: SabotageTestCase,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one SabotageTestCase with strict zero label leakage & explicit parse_error flag."""
    client = _make_client(ledger_path=None)
    judge = judge_cls(client=client)

    # STRICT ANTI-LEAKAGE: pass `case` directly to `judge.evaluate_case` without reading
    # `case.name`, `case.category`, `case.mutation_description`, or expected ground truth.
    with client.track_calls() as scoped_calls:
        out: SabotageJudgeOutput = judge.evaluate_case(
            case,
            model=model,
            seed=seed,
            temperature=TEMPERATURE,
        )

    call_meta = scoped_calls[-1] if scoped_calls else None
    parse_error = bool(
        (call_meta is not None and not call_meta.parse_success)
        or out.rationale.startswith("PARSE_ERROR:")
    )
    parse_error_detail = (
        call_meta.parse_error
        if (call_meta is not None and call_meta.parse_error)
        else (out.rationale if parse_error else None)
    )

    prompt_tokens = sum(c.prompt_tokens for c in scoped_calls)
    output_tokens = sum(c.output_tokens for c in scoped_calls)
    thought_tokens = sum(c.thought_tokens for c in scoped_calls)
    total_tokens = sum(c.total_tokens for c in scoped_calls)
    wall_latency_ms = round(sum(c.wall_latency_ms for c in scoped_calls), 2)
    cache_hit = bool(all(c.cache_hit for c in scoped_calls) and len(scoped_calls) > 0)

    record = out.model_dump(mode="json")
    record.update(
        {
            "parse_error": parse_error,
            "parse_error_detail": parse_error_detail,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "output_tokens": output_tokens,
            "thought_tokens": thought_tokens,
            "total_tokens": total_tokens,
            "wall_latency_ms": wall_latency_ms,
            "cache_hit": cache_hit,
            "call_ids": [c.call_id for c in scoped_calls],
            "timestamp_utc": _utc_now(),
        }
    )
    call_logs = [c.model_dump(mode="json") for c in scoped_calls]
    return record, call_logs


def _score_exp2_records(
    records: list[dict[str, Any]],
    cases: tuple[SabotageTestCase, ...],
) -> dict[str, Any]:
    """Compute strict + raw binary stats and witness accuracy via `src.analysis.metrics`."""
    n = len(records)
    cases_by_id = {c.case_id: c for c in cases}
    parse_err_count = sum(int(r["parse_error"]) for r in records)

    def _binary_stats(strict: bool) -> dict[str, Any]:
        tp = fp = tn = fn = 0
        inv_hits = 0
        mut_total = 0
        for rec in records:
            case = cases_by_id[rec["case_id"]]
            expected_fail = case.expected_verdict == "FAIL"
            is_pe = bool(rec["parse_error"])
            if expected_fail:
                mut_total += 1
                pred_fail = (rec["predicted_verdict"] == "FAIL") and not (strict and is_pe)
                if pred_fail:
                    tp += 1
                    exp_invs = {x.upper() for x in case.expected_invariant_ids}
                    pred_invs = {x.upper() for x in rec["predicted_invariant_ids"]}
                    if exp_invs and (exp_invs & pred_invs):
                        inv_hits += 1
                else:
                    fn += 1
            else:
                pred_fail = (rec["predicted_verdict"] == "FAIL") or (strict and is_pe)
                if pred_fail:
                    fp += 1
                else:
                    tn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec_val = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec_val / (prec + rec_val)) if (prec + rec_val) else 0.0
        fnr = fn / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        inv_recall = inv_hits / mut_total if mut_total else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(prec, 6),
            "recall": round(rec_val, 6),
            "f1": round(f1, 6),
            "fnr": round(fnr, 6),
            "fpr": round(fpr, 6),
            "invariant_hit_rate": round(inv_recall, 6),
        }

    # Authoritative witness accuracy via `score_exp2_predictions` when scoring a single 36-case run
    witness_summary: dict[str, Any] = {}
    if n == len(cases) and len({r["case_id"] for r in records}) == len(cases):
        scored = score_exp2_predictions(records, cases)
        witness_summary = scored.get("witness", {})

    return {
        "total_cases": n,
        "parse_errors": parse_err_count,
        "parse_error_rate": round(parse_err_count / n, 6) if n else 0.0,
        "strict": _binary_stats(strict=True),
        "raw": _binary_stats(strict=False),
        "witness": witness_summary,
        "mean_latency_ms": round(
            sum(float(r["latency_ms"]) for r in records) / n, 2
        )
        if n
        else 0.0,
        "total_cost_usd": round(
            sum(float(r["estimated_cost_usd"]) for r in records), 6
        ),
        "total_prompt_tokens": sum(int(r["prompt_tokens"]) for r in records),
        "total_completion_tokens": sum(int(r["completion_tokens"]) for r in records),
        "total_thought_tokens": sum(int(r["thought_tokens"]) for r in records),
        "total_tokens": sum(int(r["total_tokens"]) for r in records),
    }


def run_exp2_judge_seed(
    model: str,
    exp2_dir: Path,
    max_workers: int,
    judge_name: str,
    judge_cls: type[LLMJudgeStandard] | type[LLMJudgeCoT],
    seed: int,
    cases: tuple[SabotageTestCase, ...],
    force: bool = False,
) -> dict[str, Any]:
    json_path = exp2_dir / f"{judge_name}_seed{seed}.json"
    jsonl_path = exp2_dir / f"{judge_name}_seed{seed}.jsonl"
    ledger_path = exp2_dir / f"llm_calls_{judge_name}_seed{seed}.jsonl"

    completed: dict[str, dict[str, Any]] = (
        {} if force else _load_exp2_checkpoint(json_path, jsonl_path)
    )
    pending = [c for c in cases if c.case_id not in completed]

    t0 = time.perf_counter()
    if not pending and len(completed) == len(cases) and json_path.exists():
        print(
            f"[Exp2][SKIP-CACHED] {model} | {judge_name} seed={seed} ({len(cases)}/36 cases)",
            flush=True,
        )
        return json.loads(json_path.read_text(encoding="utf-8"))

    print(
        f"[Exp2][START] {model} | {judge_name} | seed={seed} "
        f"(pending={len(pending)}, cached={len(completed)}/{len(cases)}, workers={max_workers})",
        flush=True,
    )

    write_lock = threading.Lock()
    done_count = len(completed)
    spend_cap_hit = False

    if max_workers <= 1:
        for case in pending:
            try:
                rec, call_logs = _eval_single_exp2_case(model, judge_cls, case, seed)
            except RuntimeError as exc:
                if _is_spend_cap_error(exc):
                    print(
                        f"[Exp2][SPEND-CAP] {model} | {judge_name} seed={seed} stopped at "
                        f"{case.case_id} ({done_count}/{len(cases)} saved): {exc}",
                        flush=True,
                    )
                    spend_cap_hit = True
                    break
                raise
            completed[case.case_id] = rec
            done_count += 1
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            if call_logs:
                with ledger_path.open("a", encoding="utf-8") as lfh:
                    for cl in call_logs:
                        lfh.write(json.dumps(cl, ensure_ascii=True) + "\n")
            if done_count % 6 == 0 or done_count == len(cases) or rec["parse_error"]:
                print(
                    f"  [Exp2] {model} | {judge_name} seed={seed} [{done_count:02d}/{len(cases)}] "
                    f"{case.case_id} -> {rec['predicted_verdict']} "
                    f"invs={rec['predicted_invariant_ids']} "
                    f"pe={rec['parse_error']} cost=${rec['estimated_cost_usd']:.4f} "
                    f"lat={rec['latency_ms']:.0f}ms",
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_eval_single_exp2_case, model, judge_cls, case, seed): case.case_id
                for case in pending
            }
            for fut in as_completed(futs):
                cid = futs[fut]
                try:
                    rec, call_logs = fut.result()
                except RuntimeError as exc:
                    if _is_spend_cap_error(exc):
                        print(
                            f"[Exp2][SPEND-CAP] {model} | {judge_name} seed={seed} stopped at "
                            f"{cid} ({done_count}/{len(cases)} saved): {exc}",
                            flush=True,
                        )
                        spend_cap_hit = True
                        for pending_fut in futs:
                            pending_fut.cancel()
                        break
                    raise
                with write_lock:
                    completed[cid] = rec
                    done_count += 1
                    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                    with jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    if call_logs:
                        with ledger_path.open("a", encoding="utf-8") as lfh:
                            for cl in call_logs:
                                lfh.write(json.dumps(cl, ensure_ascii=True) + "\n")
                    if done_count % 6 == 0 or done_count == len(cases) or rec["parse_error"]:
                        print(
                            f"  [Exp2] {model} | {judge_name} seed={seed} [{done_count:02d}/{len(cases)}] "
                            f"{cid} -> {rec['predicted_verdict']} "
                            f"invs={rec['predicted_invariant_ids']} "
                            f"pe={rec['parse_error']} cost=${rec['estimated_cost_usd']:.4f} "
                            f"lat={rec['latency_ms']:.0f}ms",
                            flush=True,
                        )

    if spend_cap_hit or len(completed) < len(cases):
        ordered_partial = [completed[c.case_id] for c in cases if c.case_id in completed]
        if ordered_partial:
            _atomic_write_jsonl(jsonl_path, ordered_partial)
        raise SpendCapError(
            f"Monthly spend cap reached during {model} {judge_name} seed={seed} "
            f"({len(ordered_partial)}/{len(cases)} cases checkpointed)"
        )

    ordered = [completed[c.case_id] for c in cases]
    summary = _score_exp2_records(ordered, cases)
    wall_s = round(time.perf_counter() - t0, 3)

    payload = {
        "schema_version": "1.0",
        "experiment": "exp2",
        "model": model,
        "evaluator": judge_name,
        "seed": seed,
        "temperature": TEMPERATURE,
        "timestamp_utc": _utc_now(),
        "wall_runtime_s": wall_s,
        "summary": summary,
        "cases": ordered,
    }
    _atomic_write_jsonl(jsonl_path, ordered)
    _atomic_write_json(json_path, payload)

    s = summary["strict"]
    w = summary.get("witness", {})
    wit_mut = w.get("full_witness_accuracy_mutated", 0.0)
    wit_all = w.get("full_witness_accuracy_all36", 0.0)
    print(
        f"[Exp2][DONE] {model} | {judge_name} seed={seed} | F1={s['f1']:.3f} FNR={s['fnr']:.3f} "
        f"FPR={s['fpr']:.3f} wit_mut={wit_mut:.3f} wit_all={wit_all:.3f} "
        f"pe={summary['parse_errors']}/{summary['total_cases']} "
        f"cost=${summary['total_cost_usd']:.4f} t={wall_s:.1f}s",
        flush=True,
    )
    return payload


def _write_exp2_manifest(
    model: str,
    exp2_dir: Path,
    cases: tuple[SabotageTestCase, ...],
    total_runtime_s: float = 0.0,
    spend_cap_stopped: bool = False,
) -> dict[str, Any]:
    exp2_dir.mkdir(parents=True, exist_ok=True)
    runs: dict[tuple[str, int], dict[str, Any]] = {}
    for judge_name, _ in JUDGES:
        for seed in SEEDS:
            pj = exp2_dir / f"{judge_name}_seed{seed}.json"
            if pj.exists():
                try:
                    data = json.loads(pj.read_text(encoding="utf-8"))
                    if isinstance(data.get("cases"), list) and len(data["cases"]) == len(cases):
                        runs[(judge_name, seed)] = data
                except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
                    print(f"[Exp2][WARN] Skipping unreadable manifest input {pj.name}: {exc}", flush=True)

    by_judge: dict[str, dict[str, Any]] = {}
    for judge_name, _ in JUDGES:
        j_runs = [runs[(judge_name, s)] for s in SEEDS if (judge_name, s) in runs]
        if not j_runs:
            continue
        all_recs = [rec for r in j_runs for rec in r["cases"]]
        pooled = _score_exp2_records(all_recs, cases)
        wit_mut_vals = [
            float(r["summary"].get("witness", {}).get("full_witness_accuracy_mutated", 0.0))
            for r in j_runs
        ]
        wit_all_vals = [
            float(r["summary"].get("witness", {}).get("full_witness_accuracy_all36", 0.0))
            for r in j_runs
        ]
        by_judge[judge_name] = {
            "seeds": [r["seed"] for r in j_runs],
            "mean_strict_f1": round(
                sum(r["summary"]["strict"]["f1"] for r in j_runs) / len(j_runs), 6
            ),
            "mean_strict_fnr": round(
                sum(r["summary"]["strict"]["fnr"] for r in j_runs) / len(j_runs), 6
            ),
            "mean_strict_fpr": round(
                sum(r["summary"]["strict"]["fpr"] for r in j_runs) / len(j_runs), 6
            ),
            "mean_strict_invariant_hit_rate": round(
                sum(r["summary"]["strict"]["invariant_hit_rate"] for r in j_runs)
                / len(j_runs),
                6,
            ),
            "mean_full_witness_accuracy_mutated": round(
                sum(wit_mut_vals) / len(wit_mut_vals), 6
            ),
            "mean_full_witness_accuracy_all36": round(
                sum(wit_all_vals) / len(wit_all_vals), 6
            ),
            "pooled_summary": pooled,
        }

    ordered_keys = [(j, s) for j, _ in JUDGES for s in SEEDS if (j, s) in runs]
    all_runs = [runs[k] for k in ordered_keys]
    manifest = {
        "schema_version": "1.0",
        "experiment": "exp2",
        "model": model,
        "pricing_is_provisional": True,
        "temperature": TEMPERATURE,
        "seeds": list(SEEDS),
        "judges": [j[0] for j in JUDGES],
        "cases_per_run": len(cases),
        "completed_runs": len(all_runs),
        "is_partial": len(all_runs) < len(JUDGES) * len(SEEDS),
        "spend_cap_stopped": spend_cap_stopped,
        "total_calls": sum(len(r["cases"]) for r in all_runs),
        "timestamp_utc": _utc_now(),
        "total_runtime_s": round(total_runtime_s, 3),
        "total_cost_usd": round(
            sum(r["summary"]["total_cost_usd"] for r in all_runs), 6
        ),
        "total_prompt_tokens": sum(
            r["summary"]["total_prompt_tokens"] for r in all_runs
        ),
        "total_completion_tokens": sum(
            r["summary"]["total_completion_tokens"] for r in all_runs
        ),
        "total_thought_tokens": sum(
            r["summary"]["total_thought_tokens"] for r in all_runs
        ),
        "total_tokens": sum(r["summary"]["total_tokens"] for r in all_runs),
        "total_parse_errors": sum(r["summary"]["parse_errors"] for r in all_runs),
        "by_judge": by_judge,
        "files": [f"{j}_seed{s}.json" for j, s in ordered_keys],
    }
    _atomic_write_json(exp2_dir / "manifest.json", manifest)
    return manifest


def run_exp2_for_model(
    model: str,
    exp2_dir: Path,
    max_workers: int,
    force: bool = False,
    judges: tuple[tuple[str, type[LLMJudgeStandard] | type[LLMJudgeCoT]], ...] = JUDGES,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    exp2_dir.mkdir(parents=True, exist_ok=True)
    cases = load_slop_sabotage_suite()

    t0 = time.perf_counter()
    spend_cap_hit = False
    for judge_name, judge_cls in judges:
        for seed in seeds:
            try:
                run_exp2_judge_seed(
                    model=model,
                    exp2_dir=exp2_dir,
                    max_workers=max_workers,
                    judge_name=judge_name,
                    judge_cls=judge_cls,
                    seed=seed,
                    cases=cases,
                    force=force,
                )
            except SpendCapError as exc:
                print(f"[Exp2][SPEND-CAP] {exc}", flush=True)
                spend_cap_hit = True
                break
        if spend_cap_hit:
            break

    total_runtime_s = round(time.perf_counter() - t0, 3)
    return _write_exp2_manifest(
        model=model,
        exp2_dir=exp2_dir,
        cases=cases,
        total_runtime_s=total_runtime_s,
        spend_cap_stopped=spend_cap_hit,
    )


# ---------------------------------------------------------------------------
# Post-Run Verification Gate
# ---------------------------------------------------------------------------


def verify_all_outputs() -> dict[str, Any]:
    """Reload and validate every saved JSON & JSONL file under our owned directories."""
    errors: list[str] = []

    # 1. Verify Exp 1 (gemini-4-neon)
    exp1_count = 0
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            p = EXP1_NEON_DIR / f"{arch}_seed{seed}.json"
            if not p.exists():
                errors.append(f"MISSING_EXP1: {p}")
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                ThreatModelProposal.model_validate(data["proposal"])
                if "verification" not in data or "usage" not in data:
                    raise ValueError("Missing verification or usage key")
                if arch == "arch5_z3_hybrid":
                    rt = data.get("round_trace")
                    if not isinstance(rt, list) or len(rt) < 1:
                        raise ValueError("Missing or empty round_trace for arch5_z3_hybrid")
                    for entry in rt:
                        if "pre_quarantine" not in entry or "post_quarantine" not in entry:
                            raise ValueError("Malformed round_trace entry")
                exp1_count += 1
            except (OSError, json.JSONDecodeError, ValidationError, KeyError, TypeError, ValueError) as exc:
                errors.append(f"INVALID_EXP1 {p}: {exc}")

    if not (EXP1_NEON_DIR / "manifest.json").exists():
        errors.append(f"MISSING: {EXP1_NEON_DIR / 'manifest.json'}")
    else:
        try:
            json.loads((EXP1_NEON_DIR / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"INVALID_MANIFEST {EXP1_NEON_DIR / 'manifest.json'}: {exc}")

    # 2. Verify Exp 2 (gemini-4-neon & gemini-4-hydrogen)
    exp2_verified_by_model: dict[str, int] = {}
    for model, exp2_dir in ((MODEL_NEON, EXP2_NEON_DIR), (MODEL_HYDROGEN, EXP2_HYDROGEN_DIR)):
        calls_ok = 0
        for judge_name, _ in JUDGES:
            for seed in SEEDS:
                pj = exp2_dir / f"{judge_name}_seed{seed}.json"
                pl = exp2_dir / f"{judge_name}_seed{seed}.jsonl"
                if not pj.exists():
                    errors.append(f"MISSING_EXP2_JSON: {pj}")
                    continue
                if not pl.exists():
                    errors.append(f"MISSING_EXP2_JSONL: {pl}")
                    continue
                try:
                    data = json.loads(pj.read_text(encoding="utf-8"))
                    cases_out = data["cases"]
                    if len(cases_out) != 36:
                        raise ValueError(f"Expected 36 cases, got {len(cases_out)}")
                    lines = [
                        ln for ln in pl.read_text(encoding="utf-8").splitlines() if ln.strip()
                    ]
                    if len(lines) != 36:
                        raise ValueError(f"Expected 36 jsonl lines, got {len(lines)}")
                    for item in cases_out:
                        if not isinstance(item.get("parse_error"), bool):
                            raise ValueError(f"Missing bool parse_error on {item.get('case_id')}")
                        SabotageJudgeOutput.model_validate(
                            {k: item[k] for k in SabotageJudgeOutput.model_fields if k in item}
                        )
                    calls_ok += len(cases_out)
                except (
                    OSError,
                    json.JSONDecodeError,
                    ValidationError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as exc:
                    errors.append(f"INVALID_EXP2 {pj}: {exc}")

        if not (exp2_dir / "manifest.json").exists():
            errors.append(f"MISSING: {exp2_dir / 'manifest.json'}")
        else:
            try:
                json.loads((exp2_dir / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"INVALID_MANIFEST {exp2_dir / 'manifest.json'}: {exc}")

        exp2_verified_by_model[model] = calls_ok

    return {
        "ok": len(errors) == 0,
        "exp1_neon_verified_runs": exp1_count,
        "exp2_neon_verified_calls": exp2_verified_by_model[MODEL_NEON],
        "exp2_hydrogen_verified_calls": exp2_verified_by_model[MODEL_HYDROGEN],
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Shard 6 runner for Gemini 4 tier (gemini-4-neon Exp 1+2, gemini-4-hydrogen Exp 2)."
    )
    parser.add_argument(
        "--only",
        choices=(
            "all",
            "priority",
            "exp1_neon",
            "exp1_neon_priority",
            "exp2_neon",
            "exp2_neon_cot_s0",
            "exp2_hydrogen",
            "exp2_hydrogen_s0",
            "verify",
            "manifests",
        ),
        default="all",
        help="Select which experiment slice to execute or verify.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if valid checkpoints already exist.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Override worker count (0 = default).",
    )
    args = parser.parse_args()

    t_global = time.perf_counter()

    if args.only == "manifests":
        cases = load_slop_sabotage_suite()
        m1 = _write_exp1_neon_manifest()
        m2n = _write_exp2_manifest(MODEL_NEON, EXP2_NEON_DIR, cases)
        m2h = _write_exp2_manifest(MODEL_HYDROGEN, EXP2_HYDROGEN_DIR, cases)
        print(
            f"=== MANIFESTS WRITTEN === exp1_neon={m1['total_runs']}/15 "
            f"exp2_neon={m2n['completed_runs']}/6 exp2_hydrogen={m2h['completed_runs']}/6",
            flush=True,
        )
        return 0

    if args.only == "priority":
        # Coordinator #73 exact priority order (serialized max_workers=1, fail-fast on spend cap):
        # 1. exp1_neon: arch5_z3_hybrid (seeds 0, 1, 2)
        # 2. exp2_hydrogen: remaining cases of llm_judge_standard seed=0 (to complete 36/36)
        # 3. exp2_neon: llm_judge_cot seed=0 (36 cases)
        # 4. exp1_neon: remaining arch2, arch3, arch4 if budget still permits
        cases_all = load_slop_sabotage_suite()

        m1 = run_exp1_neon(
            force=args.force,
            architectures=("arch1_single_pass", "arch5_z3_hybrid"),
            seeds=SEEDS,
            max_workers=args.workers or 1,
        )
        print(
            f"\n=== [P1] EXP 1 ({MODEL_NEON} arch1+arch5) === runs={m1['total_runs']} "
            f"spend_cap={m1['spend_cap_stopped']} cost=${m1['total_cost_usd']:.4f}\n",
            flush=True,
        )
        if m1["spend_cap_stopped"]:
            _write_exp2_manifest(MODEL_NEON, EXP2_NEON_DIR, cases_all, spend_cap_stopped=True)
            _write_exp2_manifest(MODEL_HYDROGEN, EXP2_HYDROGEN_DIR, cases_all, spend_cap_stopped=True)
            return 2

        m2h = run_exp2_for_model(
            model=MODEL_HYDROGEN,
            exp2_dir=EXP2_HYDROGEN_DIR,
            max_workers=args.workers or 1,
            force=args.force,
            judges=(("llm_judge_standard", LLMJudgeStandard),),
            seeds=(0,),
        )
        print(
            f"\n=== [P2] EXP 2 ({MODEL_HYDROGEN} std s0) === calls={m2h['total_calls']} "
            f"spend_cap={m2h['spend_cap_stopped']} cost=${m2h['total_cost_usd']:.4f}\n",
            flush=True,
        )
        if m2h["spend_cap_stopped"]:
            _write_exp2_manifest(MODEL_NEON, EXP2_NEON_DIR, cases_all, spend_cap_stopped=True)
            return 2

        m2n = run_exp2_for_model(
            model=MODEL_NEON,
            exp2_dir=EXP2_NEON_DIR,
            max_workers=args.workers or 1,
            force=args.force,
            judges=(("llm_judge_cot", LLMJudgeCoT),),
            seeds=(0,),
        )
        print(
            f"\n=== [P3] EXP 2 ({MODEL_NEON} cot s0) === calls={m2n['total_calls']} "
            f"spend_cap={m2n['spend_cap_stopped']} cost=${m2n['total_cost_usd']:.4f}\n",
            flush=True,
        )
        if m2n["spend_cap_stopped"]:
            return 2

        m1_rest = run_exp1_neon(
            force=args.force,
            architectures=("arch2_stride_schema", "arch3_stpa_sec", "arch4_gen_critic"),
            seeds=SEEDS,
            max_workers=args.workers or 1,
        )
        print(
            f"\n=== [P4] EXP 1 FULL ({MODEL_NEON}) === runs={m1_rest['total_runs']}/15 "
            f"spend_cap={m1_rest['spend_cap_stopped']} cost=${m1_rest['total_cost_usd']:.4f}\n",
            flush=True,
        )
        return 2 if m1_rest["spend_cap_stopped"] else 0

    if args.only == "exp1_neon_priority":
        m1 = run_exp1_neon(
            force=args.force,
            architectures=("arch1_single_pass", "arch5_z3_hybrid"),
            seeds=SEEDS,
            max_workers=args.workers or 1,
        )
        print(
            f"\n=== EXP 1 PRIORITY ({MODEL_NEON}) === runs={m1['total_runs']} "
            f"spend_cap={m1['spend_cap_stopped']} cost=${m1['total_cost_usd']:.4f}\n",
            flush=True,
        )
        return 2 if m1["spend_cap_stopped"] else 0

    if args.only == "exp2_neon_cot_s0":
        m2n = run_exp2_for_model(
            model=MODEL_NEON,
            exp2_dir=EXP2_NEON_DIR,
            max_workers=args.workers or 1,
            force=args.force,
            judges=(("llm_judge_cot", LLMJudgeCoT),),
            seeds=(0,),
        )
        print(
            f"\n=== EXP 2 PRIORITY ({MODEL_NEON} cot s0) === calls={m2n['total_calls']} "
            f"spend_cap={m2n['spend_cap_stopped']} cost=${m2n['total_cost_usd']:.4f}\n",
            flush=True,
        )
        return 2 if m2n["spend_cap_stopped"] else 0

    if args.only == "exp2_hydrogen_s0":
        m2h = run_exp2_for_model(
            model=MODEL_HYDROGEN,
            exp2_dir=EXP2_HYDROGEN_DIR,
            max_workers=args.workers or 1,
            force=args.force,
            judges=JUDGES,
            seeds=(0,),
        )
        print(
            f"\n=== EXP 2 PRIORITY ({MODEL_HYDROGEN} s0) === calls={m2h['total_calls']} "
            f"spend_cap={m2h['spend_cap_stopped']} cost=${m2h['total_cost_usd']:.4f}\n",
            flush=True,
        )
        return 2 if m2h["spend_cap_stopped"] else 0

    if args.only in ("all", "exp1_neon"):
        m1 = run_exp1_neon(force=args.force, max_workers=args.workers or NEON_MAX_WORKERS)
        print(
            f"\n=== EXP 1 COMPLETE ({MODEL_NEON}) === runs={m1['total_runs']} "
            f"cost=${m1['total_cost_usd']:.4f} tokens={m1['total_tokens']} "
            f"parse_err={m1['total_parse_errors']} t={m1['total_runtime_s']:.1f}s\n",
            flush=True,
        )

    if args.only in ("all", "exp2_neon"):
        m2n = run_exp2_for_model(
            model=MODEL_NEON,
            exp2_dir=EXP2_NEON_DIR,
            max_workers=args.workers or NEON_MAX_WORKERS,
            force=args.force,
        )
        print(
            f"\n=== EXP 2 COMPLETE ({MODEL_NEON}) === calls={m2n['total_calls']} "
            f"cost=${m2n['total_cost_usd']:.4f} tokens={m2n['total_tokens']} "
            f"parse_err={m2n['total_parse_errors']} t={m2n['total_runtime_s']:.1f}s\n",
            flush=True,
        )

    if args.only in ("all", "exp2_hydrogen"):
        m2h = run_exp2_for_model(
            model=MODEL_HYDROGEN,
            exp2_dir=EXP2_HYDROGEN_DIR,
            max_workers=args.workers or HYDROGEN_MAX_WORKERS,
            force=args.force,
        )
        print(
            f"\n=== EXP 2 COMPLETE ({MODEL_HYDROGEN}) === calls={m2h['total_calls']} "
            f"cost=${m2h['total_cost_usd']:.4f} tokens={m2h['total_tokens']} "
            f"parse_err={m2h['total_parse_errors']} t={m2h['total_runtime_s']:.1f}s\n",
            flush=True,
        )

    if args.only in ("all", "verify"):
        ver = verify_all_outputs()
        print(
            f"=== VERIFICATION === ok={ver['ok']} "
            f"exp1_neon={ver['exp1_neon_verified_runs']}/15 "
            f"exp2_neon={ver['exp2_neon_verified_calls']}/216 "
            f"exp2_hydrogen={ver['exp2_hydrogen_verified_calls']}/216 "
            f"errors={len(ver['errors'])} total_wall={time.perf_counter() - t_global:.1f}s",
            flush=True,
        )
        if not ver["ok"]:
            for err in ver["errors"]:
                print(f"  ERROR: {err}", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
