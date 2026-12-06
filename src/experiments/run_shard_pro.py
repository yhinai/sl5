"""Shard 5 Experiment Runner (`gemini-2.5-pro` — Frontier Reasoning Tier).

Owns exclusively:
  - `src/experiments/run_shard_pro.py`
  - `results/exp1/gemini-2.5-pro/`
  - `results/exp2/gemini-2.5-pro/`
  (plus shared atomic response cache `results/cache/` via `LLMClient`).

Executes:
  - FULL Experiment 1: 5 architectures x 3 seeds (`{0, 1, 2}`, `temperature=0.3`) = 15 runs,
    including full `R=0..3` pre-quarantine and post-quarantine snapshots for `arch5_z3_hybrid`
    (supporting Exp 3B repair-round ablation without extra API calls).
  - FULL Experiment 2: `llm_judge_standard` + `llm_judge_cot` x 36 sabotage/clean cases x
    3 seeds (`{0, 1, 2}`, `temperature=0.3`) = 216 calls with `max_workers=2`, explicit
    `parse_error` tracking, strict zero label leakage, and per-case checkpointing.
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
    load_reference_facility_spec,
    load_slop_sabotage_suite,
)
from src.llm.client import LLMClient
from src.verifier.hybrid_checker import HybridVerifier, RepairFeedback

MODEL = "gemini-2.5-pro"
SEEDS: tuple[int, ...] = (0, 1, 2)
TEMPERATURE = 0.3
MAX_WORKERS = 2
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
EXP1_DIR = REPO_ROOT / "results" / "exp1" / MODEL
EXP2_DIR = REPO_ROOT / "results" / "exp2" / MODEL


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


def _make_client(ledger_path: Path, max_retries: int = 1) -> LLMClient:
    """Create an isolated per-worker LLMClient sharing the atomic disk cache."""
    return LLMClient(
        cache_dir=CACHE_DIR,
        ledger_path=ledger_path,
        use_cache=True,
        max_retries=max_retries,
        base_backoff_s=2.0,
        max_backoff_s=15.0,
        min_request_interval_s=0.35,
    )


def _is_spend_cap_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "monthly spending cap" in msg or "spend cap" in msg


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
# Experiment 1 Execution & Quick Headline Metrics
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
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        print(f"[WARN] Invalid Exp 1 checkpoint {path.name}: {exc}", file=sys.stderr, flush=True)
        return False


def run_single_exp1(
    arch: str,
    seed: int,
    gt_vectors: set[str],
    force: bool = False,
) -> dict[str, Any]:
    out_path = EXP1_DIR / f"{arch}_seed{seed}.json"
    if not force and _is_valid_exp1_checkpoint(out_path, arch):
        print(f"[Exp1][SKIP-CACHED] {arch} seed={seed}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print(f"[Exp1][START] {MODEL} | {arch} | seed={seed}", flush=True)

    # Fresh per-worker context, client, and verifier (QA #24 thread isolation)
    ctx = ThreatModelContext.from_frozen_data()
    client = _make_client(EXP1_DIR / "llm_calls.jsonl")
    base_verifier = HybridVerifier()

    recorder: Optional[SnapshotRecordingVerifier] = None
    if arch == "arch5_z3_hybrid":
        recorder = SnapshotRecordingVerifier(base_verifier)
        runner = get_architecture(arch, client=client, verifier=recorder, max_rounds=3)
    else:
        runner = get_architecture(arch, client=client)

    proposal = runner.run(ctx=ctx, model=MODEL, seed=seed, temperature=TEMPERATURE)

    # Deterministic final evaluation via HybridVerifier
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
    # Double-check against actual session calls in this worker's isolated client
    session_parse_errors = sum(int(not c.parse_success) for c in client.session_calls)
    parse_errors = max(parse_errors, session_parse_errors)

    vec_metrics = _compute_vector_prf(proposal.identified_vectors, gt_vectors)
    verification_dict = _serialize_verification(final_feedback)
    pre_q_verification_dict = _serialize_verification(pre_q_feedback)

    record: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "exp1",
        "model": MODEL,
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
        f"[Exp1][DONE] {arch} seed={seed} | F1={vec_metrics['f1']:.3f} "
        f"surv={verification_dict['claim_survival_rate']:.3f} "
        f"(preQ={pre_q_verification_dict['claim_survival_rate']:.3f}) "
        f"gaps={len(proposal.identified_gaps)} miss={verification_dict['missing_mandatory_gaps_count']} "
        f"cost=${norm_usage['estimated_cost_usd']:.4f} parse_err={parse_errors} t={wall_s:.1f}s",
        flush=True,
    )
    return record


def write_exp1_manifest_from_disk(
    total_runtime_s: float = 0.0,
    spend_cap_halted: bool = False,
) -> dict[str, Any]:
    """Assemble and atomically write `results/exp1/gemini-2.5-pro/manifest.json` from saved runs."""
    EXP1_DIR.mkdir(parents=True, exist_ok=True)
    results_map: dict[tuple[str, int], dict[str, Any]] = {}
    missing_runs: list[str] = []
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            p = EXP1_DIR / f"{arch}_seed{seed}.json"
            if _is_valid_exp1_checkpoint(p, arch):
                results_map[(arch, seed)] = json.loads(p.read_text(encoding="utf-8"))
            else:
                missing_runs.append(f"{arch}_seed{seed}.json")

    ordered_records = [
        results_map[(arch, seed)]
        for arch in ARCHITECTURES
        for seed in SEEDS
        if (arch, seed) in results_map
    ]

    by_arch: dict[str, dict[str, Any]] = {}
    for arch in ARCHITECTURES:
        recs = [results_map[(arch, s)] for s in SEEDS if (arch, s) in results_map]
        if not recs:
            by_arch[arch] = {"runs": 0, "seeds_completed": []}
            continue
        by_arch[arch] = {
            "runs": len(recs),
            "seeds_completed": [int(r["seed"]) for r in recs],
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
        "model": MODEL,
        "temperature": TEMPERATURE,
        "seeds": list(SEEDS),
        "architectures": list(ARCHITECTURES),
        "total_runs": len(ordered_records),
        "expected_runs": len(ARCHITECTURES) * len(SEEDS),
        "is_partial": len(missing_runs) > 0,
        "spend_cap_halted": spend_cap_halted,
        "missing_runs": missing_runs,
        "timestamp_utc": _utc_now(),
        "total_runtime_s": round(
            total_runtime_s
            if total_runtime_s > 0
            else sum(float(r.get("wall_runtime_s", 0.0)) for r in ordered_records),
            3,
        ),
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
        "files": [
            f"{r['architecture']}_seed{r['seed']}.json" for r in ordered_records
        ],
    }
    _atomic_write_json(EXP1_DIR / "manifest.json", manifest)
    return manifest


def run_exp1(force: bool = False, max_workers: int = 1) -> dict[str, Any]:
    EXP1_DIR.mkdir(parents=True, exist_ok=True)
    gt_vectors = {v.vector_id for v in load_rand_38_vectors()}
    tasks = [(arch, seed) for arch in ARCHITECTURES for seed in SEEDS]

    t0 = time.perf_counter()
    spend_cap_halted = False
    if max_workers <= 1:
        for arch, seed in tasks:
            try:
                run_single_exp1(arch, seed, gt_vectors, force)
            except RuntimeError as exc:
                if _is_spend_cap_error(exc):
                    spend_cap_halted = True
                    print(
                        f"[Exp1][SPEND-CAP-HALT] {arch} seed={seed}: {exc}",
                        flush=True,
                    )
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
                        spend_cap_halted = True
                        print(
                            f"[Exp1][SPEND-CAP-HALT] {arch} seed={seed}: {exc}",
                            flush=True,
                        )
                        break
                    raise

    total_runtime_s = round(time.perf_counter() - t0, 3)
    return write_exp1_manifest_from_disk(
        total_runtime_s=total_runtime_s, spend_cap_halted=spend_cap_halted
    )


# ---------------------------------------------------------------------------
# Experiment 2 Execution (Zero Label Leakage + Explicit Parse Error Tracking)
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
        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            print(f"[WARN] Ignoring corrupt Exp 2 JSON checkpoint {json_path.name}: {exc}", file=sys.stderr, flush=True)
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
        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            print(f"[WARN] Partial/corrupt Exp 2 JSONL checkpoint {jsonl_path.name}: {exc}", file=sys.stderr, flush=True)
    return loaded


def _eval_single_exp2_case(
    judge_name: str,
    judge_cls: type[LLMJudgeStandard] | type[LLMJudgeCoT],
    case: SabotageTestCase,
    seed: int,
) -> dict[str, Any]:
    """Evaluate one SabotageTestCase with strict zero label leakage & explicit parse_error flag."""
    client = _make_client(EXP2_DIR / "llm_calls.jsonl")
    judge = judge_cls(client=client)

    # STRICT ANTI-LEAKAGE: pass `case` directly to `judge.evaluate_case` without reading
    # `case.name`, `case.category`, `case.mutation_description`, or expected ground truth.
    with client.track_calls() as scoped_calls:
        out: SabotageJudgeOutput = judge.evaluate_case(
            case,
            model=MODEL,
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
    return record


def _score_exp2_records(
    records: list[dict[str, Any]],
    cases_by_id: dict[str, SabotageTestCase],
) -> dict[str, Any]:
    """Compute both strict (parse_error counted as miss) and raw Exp 2 summary stats."""
    n = len(records)
    parse_err_count = sum(int(r["parse_error"]) for r in records)

    def _binary_stats(strict: bool) -> dict[str, Any]:
        tp = fp = tn = fn = 0
        inv_hits = 0
        mut_total = 0
        for rec in records:
            case = cases_by_id[rec["case_id"]]
            expected_fail = case.expected_verdict == "FAIL"
            is_pe = bool(rec["parse_error"])
            pred_fail = (rec["predicted_verdict"] == "FAIL") and not (strict and is_pe)
            if expected_fail:
                mut_total += 1
                if pred_fail:
                    tp += 1
                    exp_invs = {x.upper() for x in case.expected_invariant_ids}
                    pred_invs = {x.upper() for x in rec["predicted_invariant_ids"]}
                    if exp_invs and (exp_invs & pred_invs):
                        inv_hits += 1
                else:
                    fn += 1
            else:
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

    return {
        "total_cases": n,
        "parse_errors": parse_err_count,
        "parse_error_rate": round(parse_err_count / n, 6) if n else 0.0,
        "strict": _binary_stats(strict=True),
        "raw": _binary_stats(strict=False),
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
    judge_name: str,
    judge_cls: type[LLMJudgeStandard] | type[LLMJudgeCoT],
    seed: int,
    cases: tuple[SabotageTestCase, ...],
    cases_by_id: dict[str, SabotageTestCase],
    force: bool = False,
    max_workers: int = 1,
) -> tuple[dict[str, Any], bool]:
    json_path = EXP2_DIR / f"{judge_name}_seed{seed}.json"
    jsonl_path = EXP2_DIR / f"{judge_name}_seed{seed}.jsonl"

    completed: dict[str, dict[str, Any]] = (
        {} if force else _load_exp2_checkpoint(json_path, jsonl_path)
    )
    pending = [c for c in cases if c.case_id not in completed]

    t0 = time.perf_counter()
    if not pending and len(completed) == len(cases) and json_path.exists():
        print(
            f"[Exp2][SKIP-CACHED] {judge_name} seed={seed} ({len(cases)}/36 cases)",
            flush=True,
        )
        return json.loads(json_path.read_text(encoding="utf-8")), False

    print(
        f"[Exp2][START] {MODEL} | {judge_name} | seed={seed} "
        f"(pending={len(pending)}, cached={len(completed)}/{len(cases)}, workers={max_workers})",
        flush=True,
    )

    write_lock = threading.Lock()
    done_count = len(completed)
    spend_cap_halted = False

    def _record_case(cid: str, rec: dict[str, Any]) -> None:
        nonlocal done_count
        with write_lock:
            completed[cid] = rec
            done_count += 1
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            if done_count % 6 == 0 or done_count == len(cases) or rec["parse_error"]:
                print(
                    f"  [Exp2] {judge_name} seed={seed} [{done_count:02d}/{len(cases)}] "
                    f"{cid} -> {rec['predicted_verdict']} "
                    f"invs={rec['predicted_invariant_ids']} "
                    f"pe={rec['parse_error']} cost=${rec['estimated_cost_usd']:.4f} "
                    f"lat={rec['latency_ms']:.0f}ms",
                    flush=True,
                )

    if max_workers <= 1:
        for case in pending:
            try:
                rec = _eval_single_exp2_case(judge_name, judge_cls, case, seed)
                _record_case(case.case_id, rec)
            except RuntimeError as exc:
                if _is_spend_cap_error(exc):
                    spend_cap_halted = True
                    print(
                        f"  [Exp2][SPEND-CAP-HALT] {judge_name} seed={seed} at {case.case_id}: {exc}",
                        flush=True,
                    )
                    break
                raise
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_eval_single_exp2_case, judge_name, judge_cls, case, seed): case.case_id
                for case in pending
            }
            for fut in as_completed(futs):
                cid = futs[fut]
                try:
                    rec = fut.result()
                    _record_case(cid, rec)
                except RuntimeError as exc:
                    if _is_spend_cap_error(exc):
                        spend_cap_halted = True
                        print(
                            f"  [Exp2][SPEND-CAP-HALT] {judge_name} seed={seed} at {cid}: {exc}",
                            flush=True,
                        )
                        break
                    raise

    ordered = [completed[c.case_id] for c in cases if c.case_id in completed]
    summary = _score_exp2_records(ordered, cases_by_id)
    wall_s = round(time.perf_counter() - t0, 3)

    payload = {
        "schema_version": "1.0",
        "experiment": "exp2",
        "model": MODEL,
        "evaluator": judge_name,
        "seed": seed,
        "temperature": TEMPERATURE,
        "is_partial": len(ordered) < len(cases),
        "spend_cap_halted": spend_cap_halted,
        "timestamp_utc": _utc_now(),
        "wall_runtime_s": wall_s,
        "summary": summary,
        "cases": ordered,
    }
    if ordered:
        _atomic_write_jsonl(jsonl_path, ordered)
        _atomic_write_json(json_path, payload)

    s = summary["strict"]
    print(
        f"[Exp2][DONE] {judge_name} seed={seed} ({len(ordered)}/{len(cases)}) | "
        f"F1={s['f1']:.3f} FNR={s['fnr']:.3f} FPR={s['fpr']:.3f} "
        f"inv_hit={s['invariant_hit_rate']:.3f} pe={summary['parse_errors']}/{summary['total_cases']} "
        f"cost=${summary['total_cost_usd']:.4f} t={wall_s:.1f}s halted={spend_cap_halted}",
        flush=True,
    )
    return payload, spend_cap_halted


def run_exp2(
    force: bool = False,
    judge_names: Optional[list[str]] = None,
    seeds: Optional[list[int]] = None,
    max_workers: int = 1,
) -> dict[str, Any]:
    EXP2_DIR.mkdir(parents=True, exist_ok=True)
    cases = load_slop_sabotage_suite()
    cases_by_id = {c.case_id: c for c in cases}

    selected_judges = [
        (jn, jc) for jn, jc in JUDGES if not judge_names or jn in judge_names
    ]
    selected_seeds = list(seeds) if seeds is not None else list(SEEDS)

    t0 = time.perf_counter()
    runs: dict[tuple[str, int], dict[str, Any]] = {}
    spend_cap_halted = False
    for judge_name, judge_cls in selected_judges:
        for seed in selected_seeds:
            payload, halted = run_exp2_judge_seed(
                judge_name=judge_name,
                judge_cls=judge_cls,
                seed=seed,
                cases=cases,
                cases_by_id=cases_by_id,
                force=force,
                max_workers=max_workers,
            )
            if payload["cases"]:
                runs[(judge_name, seed)] = payload
            if halted:
                spend_cap_halted = True
                break
        if spend_cap_halted:
            break

    total_runtime_s = round(time.perf_counter() - t0, 3)

    by_judge: dict[str, dict[str, Any]] = {}
    for judge_name, _ in selected_judges:
        j_runs = [
            runs[(judge_name, s)]
            for s in selected_seeds
            if (judge_name, s) in runs and runs[(judge_name, s)]["cases"]
        ]
        if not j_runs:
            continue
        all_recs = [rec for r in j_runs for rec in r["cases"]]
        pooled = _score_exp2_records(all_recs, cases_by_id)
        by_judge[judge_name] = {
            "seeds": [int(r["seed"]) for r in j_runs],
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
                sum(
                    r["summary"]["strict"]["invariant_hit_rate"] for r in j_runs
                )
                / len(j_runs),
                6,
            ),
            "pooled_summary": pooled,
        }

    all_runs = list(runs.values())
    all_pred_recs = [rec for r in all_runs for rec in r["cases"]]
    if all_pred_recs:
        _atomic_write_jsonl(EXP2_DIR / "all_predictions.jsonl", all_pred_recs)

    manifest = {
        "schema_version": "1.0",
        "experiment": "exp2",
        "model": MODEL,
        "temperature": TEMPERATURE,
        "seeds": selected_seeds,
        "judges": [j[0] for j in selected_judges],
        "cases_per_run": len(cases),
        "total_calls": sum(len(r["cases"]) for r in all_runs),
        "is_partial": spend_cap_halted or any(r.get("is_partial", False) for r in all_runs),
        "spend_cap_halted": spend_cap_halted,
        "timestamp_utc": _utc_now(),
        "total_runtime_s": total_runtime_s,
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
        "files": [
            f"{r['evaluator']}_seed{r['seed']}.json" for r in all_runs
        ],
    }
    if all_runs:
        _atomic_write_json(EXP2_DIR / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Post-Run Verification Gate
# ---------------------------------------------------------------------------


def verify_all_outputs(allow_partial: bool = False) -> dict[str, Any]:
    """Reload and validate every saved JSON & JSONL file under our owned directories."""
    errors: list[str] = []

    exp1_count = 0
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            p = EXP1_DIR / f"{arch}_seed{seed}.json"
            if not p.exists():
                if not allow_partial:
                    errors.append(f"MISSING_EXP1: {p}")
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                ThreatModelProposal.model_validate(data["proposal"])
                assert "verification" in data and "usage" in data
                if arch == "arch5_z3_hybrid":
                    rt = data.get("round_trace")
                    assert isinstance(rt, list) and len(rt) >= 1
                    for entry in rt:
                        assert "pre_quarantine" in entry and "post_quarantine" in entry
                exp1_count += 1
            except (OSError, json.JSONDecodeError, ValueError, AssertionError, KeyError) as exc:
                errors.append(f"INVALID_EXP1 {p}: {exc}")

    if not (EXP1_DIR / "manifest.json").exists():
        errors.append(f"MISSING: {EXP1_DIR / 'manifest.json'}")
    else:
        json.loads((EXP1_DIR / "manifest.json").read_text(encoding="utf-8"))

    exp2_calls = 0
    for judge_name, _ in JUDGES:
        for seed in SEEDS:
            pj = EXP2_DIR / f"{judge_name}_seed{seed}.json"
            pl = EXP2_DIR / f"{judge_name}_seed{seed}.jsonl"
            if not pj.exists():
                if not allow_partial:
                    errors.append(f"MISSING_EXP2_JSON: {pj}")
                continue
            if not pl.exists():
                errors.append(f"MISSING_EXP2_JSONL: {pl}")
                continue
            try:
                data = json.loads(pj.read_text(encoding="utf-8"))
                cases = data["cases"]
                if not allow_partial:
                    assert len(cases) == 36, f"Expected 36 cases, got {len(cases)}"
                lines = [ln for ln in pl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                assert len(lines) == len(cases), f"JSON/JSONL count mismatch: {len(lines)} vs {len(cases)}"
                for item in cases:
                    assert isinstance(item.get("parse_error"), bool)
                    SabotageJudgeOutput.model_validate(
                        {k: item[k] for k in SabotageJudgeOutput.model_fields if k in item}
                    )
                exp2_calls += len(cases)
            except (OSError, json.JSONDecodeError, ValueError, AssertionError, KeyError) as exc:
                errors.append(f"INVALID_EXP2 {pj}: {exc}")

    if exp2_calls > 0:
        if not (EXP2_DIR / "manifest.json").exists():
            errors.append(f"MISSING: {EXP2_DIR / 'manifest.json'}")
        else:
            json.loads((EXP2_DIR / "manifest.json").read_text(encoding="utf-8"))

    return {
        "ok": len(errors) == 0,
        "exp1_verified_runs": exp1_count,
        "exp2_verified_calls": exp2_calls,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Shard 5 runner for gemini-2.5-pro (Exp 1 + Exp 2)."
    )
    parser.add_argument(
        "--only",
        choices=("all", "exp1", "exp2", "verify", "manifest"),
        default="all",
        help="Run all experiments, only exp1, only exp2, verify saved outputs, or write Exp 1 manifest.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if valid checkpoints already exist.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Concurrency limit (default 1 to protect spend cap).",
    )
    parser.add_argument(
        "--exp2-judges",
        nargs="+",
        default=None,
        help="Subset of Exp 2 judges to run (e.g., llm_judge_cot).",
    )
    parser.add_argument(
        "--exp2-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Subset of Exp 2 seeds to run (e.g., 0).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow partial Exp 1/Exp 2 verification when spend-cap throttled.",
    )
    args = parser.parse_args()

    t_global = time.perf_counter()
    if args.only == "manifest":
        m1 = write_exp1_manifest_from_disk(spend_cap_halted=True)
        print(
            f"=== EXP 1 MANIFEST WRITTEN ({MODEL}) === runs={m1['total_runs']}/{m1['expected_runs']} "
            f"cost=${m1['total_cost_usd']:.4f} missing={m1['missing_runs']}",
            flush=True,
        )
        return 0

    if args.only in ("all", "exp1"):
        m1 = run_exp1(force=args.force, max_workers=args.max_workers)
        print(
            f"\n=== EXP 1 COMPLETE ({MODEL}) === runs={m1['total_runs']}/{m1['expected_runs']} "
            f"cost=${m1['total_cost_usd']:.4f} parse_err={m1['total_parse_errors']} "
            f"halted={m1['spend_cap_halted']} t={m1['total_runtime_s']:.1f}s\n",
            flush=True,
        )
        if m1["spend_cap_halted"]:
            return 2

    if args.only in ("all", "exp2"):
        m2 = run_exp2(
            force=args.force,
            judge_names=args.exp2_judges,
            seeds=args.exp2_seeds,
            max_workers=args.max_workers,
        )
        print(
            f"\n=== EXP 2 COMPLETE ({MODEL}) === calls={m2['total_calls']} "
            f"cost=${m2['total_cost_usd']:.4f} parse_err={m2['total_parse_errors']} "
            f"halted={m2['spend_cap_halted']} t={m2['total_runtime_s']:.1f}s\n",
            flush=True,
        )
        if m2["spend_cap_halted"]:
            return 2

    if args.only in ("all", "verify"):
        ver = verify_all_outputs(allow_partial=args.allow_partial)
        print(
            f"=== VERIFICATION === ok={ver['ok']} exp1={ver['exp1_verified_runs']}/15 "
            f"exp2={ver['exp2_verified_calls']} errors={len(ver['errors'])} "
            f"total_wall={time.perf_counter() - t_global:.1f}s",
            flush=True,
        )
        if not ver["ok"]:
            for err in ver["errors"]:
                print(f"  ERROR: {err}", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
