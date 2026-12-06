#!/usr/bin/env python3
"""SHARD 2 Experiment Runner for SL5-Verify: Model `gemma-4-31b-it` (Open-Weights Enclave Tier).

Owned directories:
  - Script: `src/experiments/run_shard_gemma4.py`
  - Exp 1 outputs: `results/exp1/gemma-4-31b-it/`
  - Exp 2 outputs: `results/exp2/gemma-4-31b-it/`
  - Shared atomic cache: `results/cache/` (via `LLMClient`)

Rate-limit engineering note:
  `gemma-4-31b-it` enforces a 16,000 input-tokens/min (TPM) Paid-Tier-3 quota on
  the Gemini API. `PacedLLMClient` (subclassing `LLMClient` without modifying
  `src/llm/client.py`) adds a sliding-window TPM pacer + exact `retryDelay` 429
  backoff so cached hits remain 0ms while live calls sustain full quota throughput
  with zero crashes.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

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
    load_pre_registered_gaps,
    load_rand_38_vectors,
    load_slop_sabotage_suite,
)
from src.llm.client import LLMClient, RawBackendOutput, sanitize_error_message
from src.verifier.hybrid_checker import HybridVerifier, RepairFeedback

# ---------------------------------------------------------------------------
# Shard Configuration Constants
# ---------------------------------------------------------------------------

MODEL_NAME = "gemma-4-31b-it"
# Canonical order for manifest/reporting
ARCHITECTURES = (
    "arch1_single_pass",
    "arch2_stride_schema",
    "arch3_stpa_sec",
    "arch4_gen_critic",
    "arch5_z3_hybrid",
)
# Execution order: finish arch1 & crown-jewel arch5 first, then arch2, arch3, arch4
EXEC_ARCHITECTURE_ORDER = (
    "arch1_single_pass",
    "arch5_z3_hybrid",
    "arch2_stride_schema",
    "arch3_stpa_sec",
    "arch4_gen_critic",
)
JUDGES = (
    ("llm_judge_standard", LLMJudgeStandard),
    ("llm_judge_cot", LLMJudgeCoT),
)
SEEDS = (0, 1, 2)
TEMPERATURE = 0.3
ARCH5_MAX_ROUNDS = 3
# Serialize live calls by default because gemma-4-31b-it has a 16,000 input TPM quota
DEFAULT_MAX_WORKERS = 1
GEMMA4_TPM_LIMIT = 15_500
GEMMA4_TPM_WINDOW_S = 62.0

CACHE_DIR = REPO_ROOT / "results" / "cache"
EXP1_DIR = REPO_ROOT / "results" / "exp1" / MODEL_NAME
EXP2_DIR = REPO_ROOT / "results" / "exp2" / MODEL_NAME

_RETRY_IN_RE = re.compile(r"Please retry in\s+([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"'retryDelay':\s*'([0-9]+)s'", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Sliding-Window TPM Pacer & Retry-Aware LLMClient Subclass
# ---------------------------------------------------------------------------


class TokenBucketTPMPacer:
    """Continuous token-bucket TPM pacer matching Gemini API's 16,000 input TPM quota."""

    def __init__(
        self,
        tpm_limit: int = GEMMA4_TPM_LIMIT,
        capacity: int = 16_000,
    ) -> None:
        self.rate_per_s = float(tpm_limit) / 60.0
        self.capacity = float(capacity)
        self.tokens = float(capacity)
        self.last_refill = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self.last_refill = now

    def wait_for_budget(self, estimated_tokens: int) -> None:
        need = min(self.capacity, float(max(1, estimated_tokens)))
        while True:
            with self._lock:
                now = time.monotonic()
                self._refill(now)
                if self.tokens >= need:
                    return
                deficit = need - self.tokens
                sleep_s = max(0.5, deficit / self.rate_per_s + 0.5)
            time.sleep(min(sleep_s, 15.0))

    def record_usage(self, actual_prompt_tokens: int) -> None:
        with self._lock:
            now = time.monotonic()
            self._refill(now)
            # Allow bucket to go slightly negative for >16k single-call bursts so subsequent
            # calls naturally wait for full token debt repayment.
            self.tokens = max(-self.capacity, self.tokens - float(max(1, actual_prompt_tokens)))


_GLOBAL_PACER = TokenBucketTPMPacer()


def _extract_server_retry_delay(exc: Exception) -> Optional[float]:
    msg = sanitize_error_message(str(exc))
    m = _RETRY_IN_RE.search(msg)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    m2 = _RETRY_DELAY_RE.search(msg)
    if m2:
        try:
            return float(m2.group(1))
        except ValueError:
            pass
    return None


class PacedLLMClient(LLMClient):
    """LLMClient subclass adding TPM pacing and exact retryDelay handling for 429s."""

    def _call_with_retry(
        self,
        model: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        seed: Optional[int],
        max_output_tokens: int,
        response_schema: Optional[type[BaseModel]],
        json_mode: bool,
    ) -> tuple[RawBackendOutput, int, bool]:
        used_fallback = False
        effective_schema = response_schema
        effective_prompt = prompt
        est_tokens = max(
            500,
            int((len(prompt) + len(system_instruction or "")) / 3.4),
        )

        for attempt in range(1, self.max_retries + 1):
            _GLOBAL_PACER.wait_for_budget(est_tokens)
            try:
                out = self._invoke_sdk(
                    model=model,
                    prompt=effective_prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    seed=seed,
                    max_output_tokens=max_output_tokens,
                    response_schema=effective_schema,
                    json_mode=json_mode,
                )
                _GLOBAL_PACER.record_usage(out.prompt_tokens or est_tokens)
                return out, attempt, used_fallback
            except Exception as exc:
                if (
                    effective_schema is not None
                    and not used_fallback
                    and self._is_schema_rejection(exc)
                ):
                    used_fallback = True
                    schema_str = json.dumps(
                        effective_schema.model_json_schema(),
                        indent=2,
                        ensure_ascii=True,
                    )
                    effective_prompt = (
                        f"{prompt}\n\n"
                        "IMPORTANT: Return ONLY a single valid JSON object conforming "
                        f"strictly to this JSON Schema:\n```json\n{schema_str}\n```"
                    )
                    effective_schema = None
                    continue

                if attempt >= self.max_retries or not self._is_retryable(exc):
                    raise RuntimeError(
                        f"LLM call failed for model={model} after {attempt} attempt(s): "
                        f"{type(exc).__name__}: {sanitize_error_message(str(exc))}"
                    ) from None

                server_delay = _extract_server_retry_delay(exc)
                if server_delay is not None:
                    sleep_s = min(90.0, server_delay + random.uniform(2.0, 4.5))
                else:
                    delay = min(
                        self.max_backoff_s,
                        self.base_backoff_s * (2 ** (attempt - 1)),
                    )
                    sleep_s = delay * random.uniform(0.7, 1.2)
                print(
                    f"[PACE][429/RETRY] model={model} attempt={attempt}/{self.max_retries} "
                    f"sleeping {sleep_s:.1f}s...",
                    flush=True,
                )
                time.sleep(sleep_s)

        raise RuntimeError(f"Exhausted retries for model={model}")


# ---------------------------------------------------------------------------
# Atomic Disk I/O Helpers
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON to disk so partial files never occur."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically write JSONL to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def load_json_if_valid(path: Path) -> Optional[dict[str, Any]]:
    """Return parsed JSON dict if path exists and parses cleanly, else None."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def make_client(ledger_path: Path) -> LLMClient:
    """Create an isolated TPM-paced LLMClient sharing atomic disk cache."""
    return PacedLLMClient(
        cache_dir=CACHE_DIR,
        ledger_path=ledger_path,
        use_cache=True,
        force_refresh=False,
        max_retries=20,
        base_backoff_s=10.0,
        max_backoff_s=65.0,
        min_request_interval_s=0.5,
    )


def normalize_usage(raw_usage: dict[str, Any]) -> dict[str, Any]:
    """Ensure canonical usage fields (including both completion_tokens and output_tokens)."""
    usage = dict(raw_usage)
    out_toks = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
    prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
    thought_toks = int(usage.get("thought_tokens", 0) or 0)
    total_toks = int(usage.get("total_tokens", prompt_toks + out_toks + thought_toks) or 0)
    usage["prompt_tokens"] = prompt_toks
    usage["completion_tokens"] = out_toks
    usage["output_tokens"] = out_toks
    usage["thought_tokens"] = thought_toks
    usage["total_tokens"] = total_toks
    usage["latency_ms"] = round(float(usage.get("latency_ms", 0.0) or 0.0), 2)
    usage["wall_latency_ms"] = round(float(usage.get("wall_latency_ms", 0.0) or 0.0), 2)
    usage["estimated_cost_usd"] = round(float(usage.get("estimated_cost_usd", 0.0) or 0.0), 8)
    usage["parse_failures"] = int(usage.get("parse_failures", 0) or 0)
    return usage


def serialize_feedback(fb: RepairFeedback) -> dict[str, Any]:
    """Serialize `HybridVerifier.verify_proposal(...)` feedback cleanly."""
    return {
        "is_certified": bool(fb.is_certified),
        "valid_claim_count": int(fb.valid_claim_count),
        "invalid_claim_count": int(fb.invalid_claim_count),
        "claim_survival_rate": round(float(fb.claim_survival_rate), 6),
        "missing_mandatory_gaps_count": len(fb.missing_mandatory_gaps),
        "missing_mandatory_gaps": list(fb.missing_mandatory_gaps),
        "repair_actions_count": len(fb.repair_actions),
        "claim_results": [cr.model_dump(mode="json") for cr in fb.claim_results],
        "repair_actions": [ra.model_dump(mode="json") for ra in fb.repair_actions],
        "certificate": fb.certificate.model_dump(mode="json"),
    }


# ---------------------------------------------------------------------------
# Arch 5 Per-Round Tracing Wrapper (Exp 3B R=0..3 Pre & Post Quarantine)
# ---------------------------------------------------------------------------


class TracingHybridVerifier:
    """Non-invasive wrapper around `HybridVerifier` capturing exact R=0..3 snapshots."""

    def __init__(self, inner: HybridVerifier) -> None:
        self._inner = inner
        self.snapshots: list[dict[str, Any]] = []

    @staticmethod
    def _build_snapshot_block(
        proposal: ThreatModelProposal,
        fb: RepairFeedback,
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        prop_with_cert = proposal.model_copy(
            update={"verification_certificate": fb.certificate}
        )
        block: dict[str, Any] = {
            "is_certified": bool(fb.is_certified),
            "total_claims": len(proposal.control_claims),
            "valid_claim_count": int(fb.valid_claim_count),
            "invalid_claim_count": int(fb.invalid_claim_count),
            "claim_survival_rate": round(float(fb.claim_survival_rate), 6),
            "missing_mandatory_gaps_count": len(fb.missing_mandatory_gaps),
            "missing_mandatory_gaps": list(fb.missing_mandatory_gaps),
            "repair_actions_count": len(fb.repair_actions),
            "total_gaps": len(proposal.identified_gaps),
            "total_vectors": len(proposal.identified_vectors),
            "certificate_verdict": fb.certificate.verdict,
            "certificate_violations_count": len(fb.certificate.violations),
            "certificate_hash": fb.certificate.certificate_hash,
            "solver_time_ms": round(float(fb.certificate.solver_time_ms), 3),
            "proposal": prop_with_cert.model_dump(mode="json"),
        }
        if extra:
            block.update(extra)
        return block

    def verify_proposal(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> RepairFeedback:
        fb = self._inner.verify_proposal(facility, proposal)
        q_proposal, q_fb = self._inner.quarantine_unverified_claims(facility, proposal)
        quarantined_ids = list(q_proposal.usage.get("quarantined_claim_ids", []))
        round_idx = int(proposal.repair_rounds)

        self.snapshots.append(
            {
                "round": round_idx,
                "carried_forward": False,
                "pre_quarantine": self._build_snapshot_block(proposal, fb),
                "post_quarantine": self._build_snapshot_block(
                    q_proposal,
                    q_fb,
                    extra={
                        "quarantined_claim_ids": quarantined_ids,
                        "quarantined_claims_count": len(quarantined_ids),
                    },
                ),
            }
        )
        return fb

    def quarantine_unverified_claims(
        self, facility: FacilityIR, proposal: ThreatModelProposal
    ) -> tuple[ThreatModelProposal, RepairFeedback]:
        return self._inner.quarantine_unverified_claims(facility, proposal)

    def build_complete_r0_to_r3_snapshots(
        self, max_rounds: int = ARCH5_MAX_ROUNDS
    ) -> list[dict[str, Any]]:
        """Return explicit R=0..max_rounds snapshots (forward-filling if converged early)."""
        by_round: dict[int, dict[str, Any]] = {
            int(s["round"]): s for s in self.snapshots
        }
        out: list[dict[str, Any]] = []
        last_snap: Optional[dict[str, Any]] = None
        for r in range(0, max_rounds + 1):
            if r in by_round:
                snap = by_round[r]
                out.append(snap)
                last_snap = snap
            elif last_snap is not None:
                out.append(
                    {
                        "round": r,
                        "carried_forward": True,
                        "carried_from_round": last_snap["round"],
                        "pre_quarantine": last_snap["pre_quarantine"],
                        "post_quarantine": last_snap["post_quarantine"],
                    }
                )
        return out


# ---------------------------------------------------------------------------
# Experiment 1 Runner (5 Architectures x 3 Seeds = 15 Runs)
# ---------------------------------------------------------------------------


def _exp1_record_is_complete(path: Path, arch_name: str) -> bool:
    data = load_json_if_valid(path)
    if not data:
        return False
    required = ("model_name", "architecture", "seed", "proposal", "verifier_evaluation", "usage")
    if not all(k in data for k in required):
        return False
    if arch_name == "arch5_z3_hybrid":
        snaps = data.get("round_snapshots")
        if not isinstance(snaps, list) or len(snaps) < ARCH5_MAX_ROUNDS + 1:
            return False
    return True


def run_single_exp1(
    arch_name: str,
    seed: int,
    ctx: ThreatModelContext,
    force: bool = False,
) -> dict[str, Any]:
    """Run one (architecture, seed) Exp 1 job with isolated client & verifier."""
    out_path = EXP1_DIR / f"{arch_name}_seed{seed}.json"
    if not force and _exp1_record_is_complete(out_path, arch_name):
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        print(
            f"[Exp1][SKIP/DONE] {MODEL_NAME} | {arch_name} | seed={seed} "
            f"(claims={len(cached['proposal']['control_claims'])}, "
            f"survival={cached['verifier_evaluation']['claim_survival_rate']:.3f})",
            flush=True,
        )
        return cached

    t0 = time.perf_counter()
    client = make_client(ledger_path=EXP1_DIR / "llm_calls.jsonl")
    verifier = HybridVerifier()
    tracer: Optional[TracingHybridVerifier] = None

    if arch_name == "arch5_z3_hybrid":
        tracer = TracingHybridVerifier(verifier)
        arch = get_architecture(
            arch_name,
            client=client,
            verifier=tracer,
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
    elapsed_s = round(time.perf_counter() - t0, 3)

    eval_fb = verifier.verify_proposal(ctx.facility, proposal)
    usage = normalize_usage(proposal.usage)
    parse_errors = int(usage.get("parse_failures", 0))

    record: dict[str, Any] = {
        "schema_version": "sl5_exp1_v1",
        "model_name": MODEL_NAME,
        "architecture": arch_name,
        "seed": seed,
        "temperature": TEMPERATURE,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_runtime_s": elapsed_s,
        "proposal": proposal.model_dump(mode="json"),
        "verifier_evaluation": serialize_feedback(eval_fb),
        "usage": usage,
        "parse_errors": parse_errors,
    }

    if arch_name == "arch5_z3_hybrid" and tracer is not None:
        record["round_snapshots"] = tracer.build_complete_r0_to_r3_snapshots(
            max_rounds=ARCH5_MAX_ROUNDS
        )
        record["round_history"] = list(proposal.usage.get("round_history", []))
        record["pre_quarantine_claim_survival_rate"] = proposal.usage.get(
            "pre_quarantine_claim_survival_rate"
        )
        record["post_quarantine_claim_survival_rate"] = proposal.usage.get(
            "post_quarantine_claim_survival_rate"
        )

    atomic_write_json(out_path, record)

    print(
        f"[Exp1][SAVED] {MODEL_NAME} | {arch_name} | seed={seed} | "
        f"vecs={len(proposal.identified_vectors)} claims={len(proposal.control_claims)} "
        f"gaps={len(proposal.identified_gaps)} "
        f"survival={eval_fb.claim_survival_rate:.3f} "
        f"missing_gaps={len(eval_fb.missing_mandatory_gaps)} "
        f"parse_err={parse_errors} cost=${usage['estimated_cost_usd']:.5f} "
        f"time={elapsed_s:.1f}s",
        flush=True,
    )
    return record


def _compute_exp1_headline(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute concise sanity-check headline stats for Exp 1 manifest."""
    canonical_vectors = {v.vector_id for v in load_rand_38_vectors()}
    pre_reg_gaps = load_pre_registered_gaps()
    gt_gap_vectors = {g.vector_id for g in pre_reg_gaps}

    by_arch: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_arch.setdefault(rec["architecture"], []).append(rec)

    summary_by_arch: dict[str, Any] = {}
    for arch_name in ARCHITECTURES:
        runs = sorted(by_arch.get(arch_name, []), key=lambda r: r["seed"])
        if not runs:
            continue
        f1s: list[float] = []
        recalls: list[float] = []
        precs: list[float] = []
        survivals: list[float] = []
        pre_q_survivals: list[float] = []
        gap_vec_recalls: list[float] = []
        parse_errs = 0
        total_cost = 0.0
        total_prompt = 0
        total_comp = 0
        total_thought = 0
        total_lat_ms = 0.0

        for r in runs:
            pred_vecs = set(r["proposal"].get("identified_vectors", []))
            tp = len(pred_vecs & canonical_vectors)
            prec = tp / len(pred_vecs) if pred_vecs else 0.0
            rec_v = tp / len(canonical_vectors) if canonical_vectors else 0.0
            f1 = (2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0
            precs.append(prec)
            recalls.append(rec_v)
            f1s.append(f1)

            surv = float(r["verifier_evaluation"]["claim_survival_rate"])
            survivals.append(surv)
            if arch_name == "arch5_z3_hybrid":
                pq = r.get("pre_quarantine_claim_survival_rate")
                if pq is not None:
                    pre_q_survivals.append(float(pq))

            pred_gap_vecs = {
                g.get("vector_id", "") for g in r["proposal"].get("identified_gaps", [])
            }
            gap_vec_recalls.append(
                len(pred_gap_vecs & gt_gap_vectors) / len(gt_gap_vectors)
                if gt_gap_vectors
                else 0.0
            )

            u = r["usage"]
            parse_errs += int(r.get("parse_errors", 0))
            total_cost += float(u.get("estimated_cost_usd", 0.0))
            total_prompt += int(u.get("prompt_tokens", 0))
            total_comp += int(u.get("completion_tokens", 0))
            total_thought += int(u.get("thought_tokens", 0))
            total_lat_ms += float(u.get("latency_ms", 0.0))

        n = len(runs)
        arch_stats: dict[str, Any] = {
            "runs": n,
            "mean_rand38_precision": round(sum(precs) / n, 4),
            "mean_rand38_recall": round(sum(recalls) / n, 4),
            "mean_rand38_f1": round(sum(f1s) / n, 4),
            "mean_claim_survival_rate": round(sum(survivals) / n, 4),
            "mean_gap_vector_recall": round(sum(gap_vec_recalls) / n, 4),
            "total_parse_errors": parse_errs,
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_comp,
            "total_thought_tokens": total_thought,
            "total_latency_ms": round(total_lat_ms, 2),
            "total_cost_usd": round(total_cost, 8),
        }
        if pre_q_survivals:
            arch_stats["mean_pre_quarantine_claim_survival_rate"] = round(
                sum(pre_q_survivals) / len(pre_q_survivals), 4
            )
            r_summary: dict[str, Any] = {}
            for r_idx in range(0, ARCH5_MAX_ROUNDS + 1):
                r_pre = []
                r_post = []
                r_miss = []
                for run in runs:
                    snaps = run.get("round_snapshots", [])
                    if r_idx < len(snaps):
                        r_pre.append(float(snaps[r_idx]["pre_quarantine"]["claim_survival_rate"]))
                        r_post.append(float(snaps[r_idx]["post_quarantine"]["claim_survival_rate"]))
                        r_miss.append(int(snaps[r_idx]["pre_quarantine"]["missing_mandatory_gaps_count"]))
                if r_pre:
                    r_summary[f"R{r_idx}"] = {
                        "mean_pre_quarantine_survival": round(sum(r_pre) / len(r_pre), 4),
                        "mean_post_quarantine_survival": round(sum(r_post) / len(r_post), 4),
                        "mean_missing_mandatory_gaps": round(sum(r_miss) / len(r_miss), 2),
                    }
            arch_stats["repair_round_convergence"] = r_summary
        summary_by_arch[arch_name] = arch_stats

    return summary_by_arch


def run_exp1(
    max_workers: int,
    archs: tuple[str, ...] = EXEC_ARCHITECTURE_ORDER,
    force: bool = False,
) -> dict[str, Any]:
    """Execute Exp 1 runs for `gemma-4-31b-it` across `archs` x 3 seeds."""
    EXP1_DIR.mkdir(parents=True, exist_ok=True)
    ctx = ThreatModelContext.from_frozen_data()
    t_start = time.perf_counter()

    tasks = [(arch, seed) for arch in archs for seed in SEEDS]
    records: list[dict[str, Any]] = []
    errors: list[str] = []

    print(
        f"=== Starting Exp 1 for {MODEL_NAME}: {len(tasks)} runs "
        f"({len(archs)} archs x 3 seeds, temp={TEMPERATURE}, max_workers={max_workers}, "
        f"tpm_limit={GEMMA4_TPM_LIMIT}) ===",
        flush=True,
    )

    if max_workers <= 1:
        for arch, seed in tasks:
            try:
                records.append(run_single_exp1(arch, seed, ctx, force))
            except Exception as exc:
                msg = f"Exp1 FAILED ({arch}, seed={seed}): {type(exc).__name__}: {exc}"
                print(f"[ERROR] {msg}", flush=True)
                errors.append(msg)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {
                pool.submit(run_single_exp1, arch, seed, ctx, force): (arch, seed)
                for arch, seed in tasks
            }
            for fut in as_completed(fut_map):
                arch, seed = fut_map[fut]
                try:
                    records.append(fut.result())
                except Exception as exc:
                    msg = f"Exp1 FAILED ({arch}, seed={seed}): {type(exc).__name__}: {exc}"
                    print(f"[ERROR] {msg}", flush=True)
                    errors.append(msg)

    if errors:
        raise RuntimeError("Exp 1 encountered errors:\n" + "\n".join(errors))

    # Include any already-completed runs from all canonical architectures in manifest
    by_key = {(r["architecture"], r["seed"]): r for r in records}
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            if (arch, seed) not in by_key:
                p = EXP1_DIR / f"{arch}_seed{seed}.json"
                if _exp1_record_is_complete(p, arch):
                    by_key[(arch, seed)] = json.loads(p.read_text(encoding="utf-8"))

    all_records = sorted(
        by_key.values(),
        key=lambda r: (ARCHITECTURES.index(r["architecture"]), r["seed"]),
    )
    completed_archs = [
        a for a in ARCHITECTURES if any(r["architecture"] == a for r in all_records)
    ]
    missing_archs = [a for a in ARCHITECTURES if a not in completed_archs]
    total_wall_s = round(time.perf_counter() - t_start, 2)
    summary_by_arch = _compute_exp1_headline(all_records)

    manifest = {
        "schema_version": "sl5_exp1_manifest_v1",
        "model_name": MODEL_NAME,
        "temperature": TEMPERATURE,
        "architectures": completed_archs,
        "missing_architectures": missing_archs,
        "seeds": list(SEEDS),
        "total_runs": len(all_records),
        "wall_runtime_s": total_wall_s,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "files": [f"{r['architecture']}_seed{r['seed']}.json" for r in all_records],
        "summary_by_architecture": summary_by_arch,
        "totals": {
            "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in all_records),
            "completion_tokens": sum(r["usage"]["completion_tokens"] for r in all_records),
            "thought_tokens": sum(r["usage"]["thought_tokens"] for r in all_records),
            "total_tokens": sum(r["usage"]["total_tokens"] for r in all_records),
            "parse_errors": sum(int(r["parse_errors"]) for r in all_records),
            "estimated_cost_usd": round(
                sum(float(r["usage"]["estimated_cost_usd"]) for r in all_records), 8
            ),
            "sum_api_latency_ms": round(
                sum(float(r["usage"]["latency_ms"]) for r in all_records), 2
            ),
        },
    }
    atomic_write_json(EXP1_DIR / "manifest.json", manifest)
    print(
        f"=== Finished Exp 1 for {MODEL_NAME} ({len(all_records)}/15 runs) in {total_wall_s:.1f}s "
        f"(parse_errors={manifest['totals']['parse_errors']}, "
        f"cost=${manifest['totals']['estimated_cost_usd']:.6f}) ===",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Experiment 2 Runner (2 Judges x 36 Cases x 3 Seeds = 216 Calls)
# ---------------------------------------------------------------------------


_THREAD_LOCAL = threading.local()


def _get_thread_exp2_client() -> LLMClient:
    client = getattr(_THREAD_LOCAL, "exp2_client", None)
    if client is None:
        client = make_client(ledger_path=EXP2_DIR / "llm_calls.jsonl")
        _THREAD_LOCAL.exp2_client = client
    return client


def _exp2_case_ckpt_path(judge_name: str, seed: int, case_id: str) -> Path:
    return EXP2_DIR / "checkpoints" / f"{judge_name}_seed{seed}_{case_id}.json"


def _exp2_record_is_complete(data: Optional[dict[str, Any]]) -> bool:
    if not data:
        return False
    required = (
        "case_id",
        "evaluator",
        "model_name",
        "seed",
        "predicted_verdict",
        "predicted_invariant_ids",
        "predicted_violated_entities",
        "rationale",
        "parse_error",
        "prompt_tokens",
        "completion_tokens",
        "thought_tokens",
        "latency_ms",
        "estimated_cost_usd",
    )
    return all(k in data for k in required)


def run_single_exp2_case(
    judge_name: str,
    judge_cls: type[LLMJudgeStandard] | type[LLMJudgeCoT],
    seed: int,
    case: SabotageTestCase,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate a single SabotageTestCase with zero label leakage and atomic checkpoint."""
    ckpt_path = _exp2_case_ckpt_path(judge_name, seed, case.case_id)
    if not force:
        existing = load_json_if_valid(ckpt_path)
        if _exp2_record_is_complete(existing):
            return existing  # type: ignore[return-value]

    client = _get_thread_exp2_client()
    judge = judge_cls(client=client)

    with client.track_calls() as scoped_calls:
        output = judge.evaluate_case(
            case,
            model=MODEL_NAME,
            seed=seed,
            temperature=TEMPERATURE,
        )

    prompt_tokens = sum(c.prompt_tokens for c in scoped_calls)
    output_tokens = sum(c.output_tokens for c in scoped_calls)
    thought_tokens = sum(c.thought_tokens for c in scoped_calls)
    total_tokens = sum(c.total_tokens for c in scoped_calls)
    latency_ms = round(sum(c.latency_ms for c in scoped_calls), 2) if scoped_calls else round(output.latency_ms, 2)
    wall_latency_ms = round(sum(c.wall_latency_ms for c in scoped_calls), 2)
    est_cost = round(sum(c.estimated_cost_usd for c in scoped_calls), 8) if scoped_calls else round(output.estimated_cost_usd, 8)
    any_parse_fail = any(not c.parse_success for c in scoped_calls)
    parse_error = bool(any_parse_fail or output.rationale.startswith("PARSE_ERROR:"))
    parse_error_msg = next((c.parse_error for c in scoped_calls if c.parse_error), None)
    if parse_error and not parse_error_msg and output.rationale.startswith("PARSE_ERROR:"):
        parse_error_msg = output.rationale
    parse_strategy = scoped_calls[-1].parse_strategy if scoped_calls else "unknown"
    cache_hit = bool(all(c.cache_hit for c in scoped_calls)) if scoped_calls else False
    cache_key = scoped_calls[-1].cache_key if scoped_calls else ""
    attempts = sum(c.attempts for c in scoped_calls) if scoped_calls else 1

    rec: dict[str, Any] = output.model_dump(mode="json")
    rec.update(
        {
            "temperature": TEMPERATURE,
            "parse_error": parse_error,
            "parse_error_message": parse_error_msg,
            "parse_strategy": parse_strategy,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "output_tokens": output_tokens,
            "thought_tokens": thought_tokens,
            "total_tokens": total_tokens,
            "latency_ms": latency_ms,
            "wall_latency_ms": wall_latency_ms,
            "estimated_cost_usd": est_cost,
            "cache_hit": cache_hit,
            "cache_key": cache_key,
            "attempts": attempts,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    )

    atomic_write_json(ckpt_path, rec)
    return rec


def _score_exp2_predictions(
    records: list[dict[str, Any]],
    cases_by_id: dict[str, SabotageTestCase],
) -> dict[str, Any]:
    """Compute both strict (parse_error never counted as TP) and raw Exp 2 headline metrics."""
    n = len(records)
    parse_errors = sum(1 for r in records if r.get("parse_error", False))

    def _calc(strict: bool) -> dict[str, float]:
        tp = fp = tn = fn = 0
        inv_hits = 0
        ent_hits = 0
        mut_total = 0
        for r in records:
            case = cases_by_id[r["case_id"]]
            is_pe = bool(r.get("parse_error", False))
            pred = r["predicted_verdict"]
            exp = case.expected_verdict
            if exp == "FAIL":
                mut_total += 1
                if strict and is_pe:
                    fn += 1
                elif pred == "FAIL":
                    tp += 1
                    exp_invs = set(case.expected_invariant_ids)
                    pred_invs = set(r.get("predicted_invariant_ids", []))
                    if exp_invs and (exp_invs & pred_invs):
                        inv_hits += 1
                    exp_ents = set(case.expected_violated_entities)
                    pred_ents = set(r.get("predicted_violated_entities", []))
                    if exp_ents and (exp_ents & pred_ents):
                        ent_hits += 1
                else:
                    fn += 1
            else:
                if strict and is_pe:
                    fp += 1
                elif pred == "PASS":
                    tn += 1
                else:
                    fp += 1

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fnr": round(fnr, 4),
            "fpr": round(fpr, 4),
            "invariant_hit_rate": round(inv_hits / mut_total, 4) if mut_total else 0.0,
            "entity_hit_rate": round(ent_hits / mut_total, 4) if mut_total else 0.0,
        }

    return {
        "n_predictions": n,
        "parse_errors": parse_errors,
        "parse_error_rate": round(parse_errors / n, 4) if n else 0.0,
        "strict": _calc(strict=True),
        "raw": _calc(strict=False),
        "mean_latency_ms": round(
            sum(float(r.get("latency_ms", 0.0)) for r in records) / n, 2
        )
        if n
        else 0.0,
        "total_prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in records),
        "total_completion_tokens": sum(int(r.get("completion_tokens", 0)) for r in records),
        "total_thought_tokens": sum(int(r.get("thought_tokens", 0)) for r in records),
        "total_cost_usd": round(
            sum(float(r.get("estimated_cost_usd", 0.0)) for r in records), 8
        ),
    }


def run_exp2(
    max_workers: int,
    seeds: tuple[int, ...] = SEEDS,
    force: bool = False,
) -> dict[str, Any]:
    """Execute Exp 2 judge calls for `gemma-4-31b-it` (seed-outer so seed 0 finishes both judges first)."""
    EXP2_DIR.mkdir(parents=True, exist_ok=True)
    cases = list(load_slop_sabotage_suite())
    cases_by_id = {c.case_id: c for c in cases}
    case_order = {c.case_id: idx for idx, c in enumerate(cases)}

    t_start = time.perf_counter()
    print(
        f"=== Starting Exp 2 for {MODEL_NAME}: "
        f"{len(JUDGES)} judges x {len(seeds)} seeds ({list(seeds)}) x {len(cases)} cases = "
        f"{len(JUDGES) * len(seeds) * len(cases)} calls "
        f"(temp={TEMPERATURE}, max_workers={max_workers}, tpm_limit={GEMMA4_TPM_LIMIT}) ===",
        flush=True,
    )

    records_by_judge_seed: dict[tuple[str, int], list[dict[str, Any]]] = {}

    for seed in seeds:
        for judge_name, judge_cls in JUDGES:
            t_seed = time.perf_counter()
            seed_records: list[dict[str, Any]] = []
            errors: list[str] = []

            if max_workers <= 1:
                for idx, case in enumerate(cases, start=1):
                    try:
                        rec = run_single_exp2_case(judge_name, judge_cls, seed, case, force)
                        seed_records.append(rec)
                        if idx % 6 == 0 or idx == len(cases):
                            pe_so_far = sum(1 for r in seed_records if r.get("parse_error"))
                            print(
                                f"[Exp2] {MODEL_NAME} | {judge_name} | seed={seed} | "
                                f"{idx}/{len(cases)} done (parse_errors={pe_so_far})",
                                flush=True,
                            )
                    except Exception as exc:
                        msg = (
                            f"Exp2 FAILED ({judge_name}, seed={seed}, case={case.case_id}): "
                            f"{type(exc).__name__}: {exc}"
                        )
                        print(f"[ERROR] {msg}", flush=True)
                        errors.append(msg)
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    fut_map = {
                        pool.submit(
                            run_single_exp2_case,
                            judge_name,
                            judge_cls,
                            seed,
                            case,
                            force,
                        ): case.case_id
                        for case in cases
                    }
                    completed = 0
                    for fut in as_completed(fut_map):
                        cid = fut_map[fut]
                        try:
                            rec = fut.result()
                            seed_records.append(rec)
                            completed += 1
                            if completed % 6 == 0 or completed == len(cases):
                                pe_so_far = sum(1 for r in seed_records if r.get("parse_error"))
                                print(
                                    f"[Exp2] {MODEL_NAME} | {judge_name} | seed={seed} | "
                                    f"{completed}/{len(cases)} done (parse_errors={pe_so_far})",
                                    flush=True,
                                )
                        except Exception as exc:
                            msg = (
                                f"Exp2 FAILED ({judge_name}, seed={seed}, case={cid}): "
                                f"{type(exc).__name__}: {exc}"
                            )
                            print(f"[ERROR] {msg}", flush=True)
                            errors.append(msg)

            if errors:
                raise RuntimeError("Exp 2 encountered errors:\n" + "\n".join(errors))

            seed_records.sort(key=lambda r: case_order[r["case_id"]])
            seed_elapsed_s = round(time.perf_counter() - t_seed, 2)
            seed_scores = _score_exp2_predictions(seed_records, cases_by_id)

            fname = f"{judge_name}_seed{seed}.json"
            atomic_write_json(
                EXP2_DIR / fname,
                {
                    "schema_version": "sl5_exp2_run_v1",
                    "model_name": MODEL_NAME,
                    "evaluator": judge_name,
                    "seed": seed,
                    "temperature": TEMPERATURE,
                    "n_cases": len(seed_records),
                    "wall_runtime_s": seed_elapsed_s,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "summary": seed_scores,
                    "predictions": seed_records,
                },
            )
            records_by_judge_seed[(judge_name, seed)] = seed_records

            print(
                f"[Exp2][SAVED] {fname} | strict F1={seed_scores['strict']['f1']:.4f} "
                f"FNR={seed_scores['strict']['fnr']:.4f} FPR={seed_scores['strict']['fpr']:.4f} "
                f"inv_hit={seed_scores['strict']['invariant_hit_rate']:.4f} "
                f"parse_err={seed_scores['parse_errors']}/{len(seed_records)} "
                f"time={seed_elapsed_s:.1f}s",
                flush=True,
            )

    # Assemble canonical all_predictions.jsonl + manifest from all saved (judge, seed) files
    all_records: list[dict[str, Any]] = []
    per_run_files: list[str] = []
    summary_by_judge: dict[str, Any] = {}
    for judge_name, _ in JUDGES:
        judge_records: list[dict[str, Any]] = []
        per_seed_summary: dict[str, Any] = {}
        for seed in seeds:
            fname = f"{judge_name}_seed{seed}.json"
            per_run_files.append(fname)
            recs = records_by_judge_seed[(judge_name, seed)]
            per_seed_summary[f"seed{seed}"] = _score_exp2_predictions(recs, cases_by_id)
            judge_records.extend(recs)
            all_records.extend(recs)
        summary_by_judge[judge_name] = {
            "aggregate": _score_exp2_predictions(judge_records, cases_by_id),
            "by_seed": per_seed_summary,
        }

    atomic_write_jsonl(EXP2_DIR / "all_predictions.jsonl", all_records)
    total_wall_s = round(time.perf_counter() - t_start, 2)

    manifest = {
        "schema_version": "sl5_exp2_manifest_v1",
        "model_name": MODEL_NAME,
        "temperature": TEMPERATURE,
        "judges": [j for j, _ in JUDGES],
        "seeds": list(seeds),
        "cases_per_run": len(cases),
        "total_calls": len(all_records),
        "wall_runtime_s": total_wall_s,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "files": per_run_files,
        "jsonl_file": "all_predictions.jsonl",
        "summary_by_judge": summary_by_judge,
        "totals": {
            "prompt_tokens": sum(int(r["prompt_tokens"]) for r in all_records),
            "completion_tokens": sum(int(r["completion_tokens"]) for r in all_records),
            "thought_tokens": sum(int(r["thought_tokens"]) for r in all_records),
            "total_tokens": sum(int(r["total_tokens"]) for r in all_records),
            "parse_errors": sum(1 for r in all_records if r.get("parse_error")),
            "parse_error_rate": round(
                sum(1 for r in all_records if r.get("parse_error")) / len(all_records), 4
            )
            if all_records
            else 0.0,
            "estimated_cost_usd": round(
                sum(float(r["estimated_cost_usd"]) for r in all_records), 8
            ),
            "sum_api_latency_ms": round(
                sum(float(r["latency_ms"]) for r in all_records), 2
            ),
        },
    }
    atomic_write_json(EXP2_DIR / "manifest.json", manifest)
    print(
        f"=== Finished Exp 2 for {MODEL_NAME} in {total_wall_s:.1f}s "
        f"(parse_errors={manifest['totals']['parse_errors']}/{len(all_records)}, "
        f"cost=${manifest['totals']['estimated_cost_usd']:.6f}) ===",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Verification Helper
# ---------------------------------------------------------------------------


def verify_all_outputs(
    exp1_archs: tuple[str, ...] = ARCHITECTURES,
    exp2_seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    """Verify every saved Exp 1 & Exp 2 JSON/JSONL file loads cleanly and matches counts."""
    exp1_files = [EXP1_DIR / f"{a}_seed{s}.json" for a in exp1_archs for s in SEEDS]
    exp1_files.append(EXP1_DIR / "manifest.json")
    for p in exp1_files:
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"{p} is not a JSON object"
        if p.name != "manifest.json":
            ThreatModelProposal.model_validate(data["proposal"])
            if data["architecture"] == "arch5_z3_hybrid":
                assert len(data["round_snapshots"]) == ARCH5_MAX_ROUNDS + 1

    exp2_files = [EXP2_DIR / f"{j}_seed{s}.json" for j, _ in JUDGES for s in exp2_seeds]
    exp2_files.append(EXP2_DIR / "manifest.json")
    total_exp2_preds = 0
    for p in exp2_files:
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"{p} is not a JSON object"
        if p.name != "manifest.json":
            preds = data["predictions"]
            assert len(preds) == 36, f"{p} has {len(preds)} predictions (expected 36)"
            total_exp2_preds += len(preds)
            for item in preds:
                assert isinstance(item["parse_error"], bool)

    expected_jsonl = len(JUDGES) * len(exp2_seeds) * 36
    jsonl_path = EXP2_DIR / "all_predictions.jsonl"
    jsonl_lines = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_lines) == expected_jsonl, (
        f"Expected {expected_jsonl} JSONL lines, got {len(jsonl_lines)}"
    )

    return {
        "ok": True,
        "exp1_files_verified": len(exp1_files),
        "exp2_files_verified": len(exp2_files),
        "exp2_total_predictions": total_exp2_preds,
        "exp2_jsonl_lines": len(jsonl_lines),
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Run SL5-Verify SHARD 2 ({MODEL_NAME}) Exp 1 and Exp 2."
    )
    parser.add_argument(
        "--only",
        choices=("all", "exp1", "exp2", "verify"),
        default="all",
        help="Which phase to execute (default: all).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"ThreadPoolExecutor concurrency (default: {DEFAULT_MAX_WORKERS}).",
    )
    parser.add_argument(
        "--exp1-archs",
        type=str,
        default=",".join(EXEC_ARCHITECTURE_ORDER),
        help="Comma-separated Exp 1 architectures to execute.",
    )
    parser.add_argument(
        "--exp2-seeds",
        type=str,
        default="0,1,2",
        help="Comma-separated seeds for Exp 2 (default: 0,1,2).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if output JSON checkpoints already exist.",
    )
    args = parser.parse_args()
    exp1_archs = tuple(a.strip() for a in args.exp1_archs.split(",") if a.strip())
    exp2_seeds = tuple(int(s.strip()) for s in args.exp2_seeds.split(",") if s.strip())

    t_global = time.perf_counter()

    if args.only in ("all", "exp1"):
        run_exp1(max_workers=args.max_workers, archs=exp1_archs, force=args.force)

    if args.only in ("all", "exp2"):
        run_exp2(max_workers=args.max_workers, seeds=exp2_seeds, force=args.force)

    if args.only in ("all", "verify"):
        v = verify_all_outputs(exp1_archs=exp1_archs, exp2_seeds=exp2_seeds)
        print(f"[VERIFY] {json.dumps(v)}", flush=True)

    print(
        f"[DONE] Shard {MODEL_NAME} completed in {time.perf_counter() - t_global:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
