"""Unified multi-model LLM client for SL5-Verify using `google-genai`.

Features:
- Supports Gemini 2.5/3.x and Gemma 4 models via `v1beta` API (`response_schema` + `seed`).
- Disk-backed deterministic SHA-256 response cache (`results/cache/`) with atomic writes.
- Exponential backoff with jitter and rate-limit (HTTP 429 / 5xx) retry handling.
- Strict Pydantic v2 JSON structured output parsing with multi-layer extraction, automatic
  fallback when a model rejects a complex `response_schema`, and explicit parse-error tracking.
- Exact token, thought-token, latency, and estimated-USD cost logging to memory + JSONL ledger.
- Strict API-key hygiene: never prints, logs, serializes, or includes `$GEMINI_API_KEY` in errors.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generic, Iterator, Optional, TypeVar

from pydantic import BaseModel, Field, ValidationError

from src.llm.pricing import (
    MODEL_PRICING,
    estimate_cost_usd,
    get_model_pricing,
    normalize_model_id,
)

T = TypeVar("T", bound=BaseModel)

_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
_ACTIVE_CALL_SCOPES: ContextVar[tuple[list["LLMCallMetadata"], ...]] = ContextVar(
    "_ACTIVE_CALL_SCOPES", default=()
)
_FENCE_BLOCK_PATTERN = re.compile(
    r"```(?:json|JSON)?\s*(.*?)\s*```",
    flags=re.DOTALL,
)

# Retryable HTTP / RPC substrings for google-genai exceptions
_RETRYABLE_MARKERS = (
    "429",
    "RESOURCE_EXHAUSTED",
    "500",
    "502",
    "503",
    "504",
    "UNAVAILABLE",
    "INTERNAL",
    "DEADLINE_EXCEEDED",
    "timed out",
    "Timeout",
    "ConnectionReset",
    "RemoteProtocolError",
)

# Schema-rejection markers triggering prompt-injected JSON fallback
_SCHEMA_REJECT_MARKERS = (
    "INVALID_ARGUMENT",
    "response_schema",
    "additionalProperties",
    "too many states",
    "too complex",
    "JSON mode is not enabled",
)


def sanitize_error_message(message: str) -> str:
    """Redact any accidental Google API key pattern from error text."""
    return _API_KEY_PATTERN.sub("[REDACTED_API_KEY]", str(message))


def extract_json_payload(raw_text: str) -> tuple[str, str]:
    """Extract a JSON object or array string from raw LLM output.

    Returns:
        (candidate_json_str, strategy) where strategy is one of:
        - "direct": raw_text.strip() already starts with '{' or '[' and parses as JSON
        - "fence_stripped": extracted from markdown ```json ... ``` or stray trailing fence
        - "balanced_extract": first balanced {...} or [...] slice parsed as JSON
        - "unparsed": could not isolate valid JSON (returns stripped raw text)
    """
    stripped = (raw_text or "").strip()
    if not stripped:
        return "", "unparsed"

    # 1. Direct parse check
    if stripped[0] in ("{", "["):
        try:
            json.loads(stripped)
            return stripped, "direct"
        except json.JSONDecodeError:
            pass

    # 2. Markdown code fence extraction (including stray trailing ``` observed on Gemma 4)
    fence_match = _FENCE_BLOCK_PATTERN.search(stripped)
    if fence_match:
        inner = fence_match.group(1).strip()
        try:
            json.loads(inner)
            return inner, "fence_stripped"
        except json.JSONDecodeError:
            pass

    # Strip leading ```json / ``` and stray trailing ```
    cleaned = re.sub(r"^```(?:json|JSON)?\s*", "", stripped)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned).strip()
    if cleaned and cleaned != stripped:
        try:
            json.loads(cleaned)
            return cleaned, "fence_stripped"
        except json.JSONDecodeError:
            pass

    # 3. Balanced brace / bracket scan (respecting JSON string literals & escapes)
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = stripped.find(open_ch)
        while start != -1:
            depth = 0
            in_str = False
            escape = False
            for idx in range(start, len(stripped)):
                ch = stripped[idx]
                if in_str:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        candidate = stripped[start : idx + 1]
                        try:
                            json.loads(candidate)
                            return candidate, "balanced_extract"
                        except json.JSONDecodeError:
                            break
            start = stripped.find(open_ch, start + 1)

    return cleaned or stripped, "unparsed"


class LLMCallMetadata(BaseModel):
    """Exact telemetry logged for every LLM API call (cached or live)."""

    call_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    cache_key: str
    cache_hit: bool = False
    model: str
    temperature: float
    seed: Optional[int] = None
    max_output_tokens: int
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    wall_latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    pricing_is_provisional: bool = False
    parse_success: bool = True
    parse_error: Optional[str] = None
    parse_strategy: str = "text"
    schema_name: Optional[str] = None
    used_schema_fallback: bool = False
    attempts: int = 1
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    tag: Optional[str] = None


@dataclass
class LLMResponse(Generic[T]):
    """Structured return envelope from `LLMClient`."""

    raw_text: str
    parsed: Optional[T]
    metadata: LLMCallMetadata


@dataclass
class RawBackendOutput:
    """Minimal raw response returned by the underlying SDK or test double."""

    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0


# Signature for pluggable backend (used in unit tests to inject deterministic fakes)
BackendFn = Callable[
    [
        str,  # model
        str,  # prompt
        Optional[str],  # system_instruction
        float,  # temperature
        Optional[int],  # seed
        int,  # max_output_tokens
        Optional[type[BaseModel]],  # response_schema
        bool,  # json_mode
    ],
    RawBackendOutput,
]


class LLMClient:
    """Multi-model Gemini/Gemma runner with disk caching, retries, schema parsing, and cost logging."""

    def __init__(
        self,
        cache_dir: str | Path = "results/cache",
        ledger_path: Optional[str | Path] = "results/llm_calls.jsonl",
        use_cache: bool = True,
        force_refresh: bool = False,
        max_retries: int = 5,
        base_backoff_s: float = 1.5,
        max_backoff_s: float = 45.0,
        min_request_interval_s: float = 0.15,
        api_version: str = "v1beta",
        backend_fn: Optional[BackendFn] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self.use_cache = use_cache
        self.force_refresh = force_refresh
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s
        self.min_request_interval_s = min_request_interval_s
        self.api_version = api_version
        self._backend_fn = backend_fn

        self._genai_client: Any = None
        self._lock = threading.Lock()
        self._last_call_ts: dict[str, float] = {}
        self.session_calls: list[LLMCallMetadata] = []

        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def __repr__(self) -> str:
        return (
            f"LLMClient(cache_dir={str(self.cache_dir)!r}, "
            f"use_cache={self.use_cache}, calls={len(self.session_calls)})"
        )

    def _get_genai_client(self) -> Any:
        if self._genai_client is None:
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY environment variable is not set; cannot make live LLM calls."
                )
            from google import genai
            from google.genai import types

            self._genai_client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(api_version=self.api_version),
            )
        return self._genai_client

    @staticmethod
    def build_cache_key(
        model: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        seed: Optional[int],
        max_output_tokens: int,
        schema_fingerprint: Optional[str],
        json_mode: bool,
    ) -> str:
        """Compute deterministic SHA-256 cache key for a request."""
        payload = {
            "v": 1,
            "model": normalize_model_id(model),
            "system_instruction": system_instruction or "",
            "prompt": prompt,
            "temperature": round(float(temperature), 6),
            "seed": seed,
            "max_output_tokens": int(max_output_tokens),
            "schema_fingerprint": schema_fingerprint or "",
            "json_mode": bool(json_mode),
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _schema_fingerprint(response_model: Optional[type[BaseModel]]) -> Optional[str]:
        if response_model is None:
            return None
        schema_json = json.dumps(
            response_model.model_json_schema(),
            sort_keys=True,
            ensure_ascii=True,
        )
        return f"{response_model.__name__}:{hashlib.sha256(schema_json.encode('utf-8')).hexdigest()[:16]}"

    def _cache_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def _read_cache(self, cache_key: str) -> Optional[dict[str, Any]]:
        if not self.use_cache or self.force_refresh:
            return None
        path = self._cache_path(cache_key)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and "raw_text" in data and "usage" in data:
                return data
        except (OSError, json.JSONDecodeError):
            return None
        return None

    def _write_cache(self, cache_key: str, entry: dict[str, Any]) -> None:
        if not self.use_cache:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_path(cache_key)
        tmp_path = self.cache_dir / f".{cache_key}.{uuid.uuid4().hex[:8]}.tmp"
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(entry, fh, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)

    def _append_ledger(self, meta: LLMCallMetadata) -> None:
        with self._lock:
            self.session_calls.append(meta)
            for scope_list in _ACTIVE_CALL_SCOPES.get():
                scope_list.append(meta)
            if self.ledger_path is not None:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(meta.model_dump_json() + "\n")

    @contextmanager
    def track_calls(self) -> Iterator[list[LLMCallMetadata]]:
        """Thread- and async-safe context manager capturing ONLY calls made within this scope."""
        scoped: list[LLMCallMetadata] = []
        current = _ACTIVE_CALL_SCOPES.get()
        token = _ACTIVE_CALL_SCOPES.set(current + (scoped,))
        try:
            yield scoped
        finally:
            _ACTIVE_CALL_SCOPES.reset(token)

    def _throttle(self, model: str) -> None:
        if self.min_request_interval_s <= 0 or self._backend_fn is not None:
            return
        with self._lock:
            now = time.monotonic()
            last = self._last_call_ts.get(model, 0.0)
            wait = self.min_request_interval_s - (now - last)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts[model] = time.monotonic()

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        msg = sanitize_error_message(str(exc))
        if any(m in msg for m in _RETRYABLE_MARKERS):
            return True
        code = getattr(exc, "code", None)
        if code in (429, 500, 502, 503, 504):
            return True
        return False

    @staticmethod
    def _is_schema_rejection(exc: Exception) -> bool:
        msg = sanitize_error_message(str(exc))
        code = getattr(exc, "code", None)
        return (code == 400 or "400" in msg) and any(
            m in msg for m in _SCHEMA_REJECT_MARKERS
        )

    def _invoke_sdk(
        self,
        model: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        seed: Optional[int],
        max_output_tokens: int,
        response_schema: Optional[type[BaseModel]],
        json_mode: bool,
    ) -> RawBackendOutput:
        if self._backend_fn is not None:
            return self._backend_fn(
                model,
                prompt,
                system_instruction,
                temperature,
                seed,
                max_output_tokens,
                response_schema,
                json_mode,
            )

        from google.genai import types

        client = self._get_genai_client()
        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if seed is not None:
            config_kwargs["seed"] = seed
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"
        if response_schema is not None:
            config_kwargs["response_schema"] = response_schema

        self._throttle(model)
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        um = getattr(resp, "usage_metadata", None)
        prompt_tokens = int(getattr(um, "prompt_token_count", 0) or 0) if um else 0
        output_tokens = int(getattr(um, "candidates_token_count", 0) or 0) if um else 0
        thought_tokens = int(getattr(um, "thoughts_token_count", 0) or 0) if um else 0

        text = ""
        try:
            text = resp.text or ""
        except Exception:
            # Some SDK responses expose parts without `.text` when blocked/empty
            candidates = getattr(resp, "candidates", None) or []
            parts_text: list[str] = []
            for cand in candidates:
                content = getattr(cand, "content", None)
                for part in (getattr(content, "parts", None) or []):
                    if getattr(part, "text", None):
                        parts_text.append(part.text)
            text = "".join(parts_text)

        return RawBackendOutput(
            text=text,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            thought_tokens=thought_tokens,
        )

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
        """Execute backend call with exponential backoff and optional schema fallback."""
        used_fallback = False
        effective_schema = response_schema
        effective_prompt = prompt

        for attempt in range(1, self.max_retries + 1):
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
                return out, attempt, used_fallback
            except Exception as exc:
                # If native response_schema is rejected by the API, fall back once to
                # JSON mode with explicit JSON schema injected into the prompt.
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

                delay = min(
                    self.max_backoff_s,
                    self.base_backoff_s * (2 ** (attempt - 1)),
                )
                # Full jitter in [0.6 * delay, 1.2 * delay]
                time.sleep(delay * random.uniform(0.6, 1.2))

        raise RuntimeError(f"Exhausted retries for model={model}")

    def _parse_pydantic(
        self,
        raw_text: str,
        response_model: type[T],
    ) -> tuple[Optional[T], bool, Optional[str], str]:
        """Parse raw text into `response_model` with explicit strategy & error reporting."""
        candidate, strategy = extract_json_payload(raw_text)
        if not candidate:
            return None, False, "Empty response text from model", "failed"
        try:
            parsed = response_model.model_validate_json(candidate)
            return parsed, True, None, strategy
        except (ValidationError, ValueError) as exc:
            err = sanitize_error_message(str(exc))[:500]
            return None, False, err, "failed"

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        model: str = "gemini-2.5-flash",
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        seed: Optional[int] = 42,
        max_output_tokens: Optional[int] = None,
        tag: Optional[str] = None,
        repair_on_parse_error: bool = True,
    ) -> LLMResponse[T]:
        """Generate and validate a Pydantic-structured response with caching & telemetry."""
        norm_model = normalize_model_id(model)
        pricing = get_model_pricing(norm_model)
        effective_max_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else pricing.default_max_output_tokens
        )
        # Gemini 4 thinking models consume output budget on internal thoughts;
        # enforce a generous floor when callers pass small budgets so JSON isn't truncated.
        if norm_model.startswith("gemini-4-") and effective_max_tokens < 16384:
            effective_max_tokens = max(16384, pricing.default_max_output_tokens)
        schema_fp = self._schema_fingerprint(response_model)
        cache_key = self.build_cache_key(
            model=norm_model,
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            seed=seed,
            max_output_tokens=effective_max_tokens,
            schema_fingerprint=schema_fp,
            json_mode=True,
        )

        t_wall_start = time.perf_counter()
        cached = self._read_cache(cache_key)
        if cached is not None:
            raw_text = str(cached["raw_text"])
            usage = cached["usage"]
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            output_tokens = int(usage.get("output_tokens", 0))
            thought_tokens = int(usage.get("thought_tokens", 0))
            orig_latency_ms = float(usage.get("latency_ms", 0.0))
            used_fallback = bool(cached.get("used_schema_fallback", False))
            attempts = int(cached.get("attempts", 1))
            parsed, ok, parse_err, strategy = self._parse_pydantic(
                raw_text, response_model
            )
            wall_ms = (time.perf_counter() - t_wall_start) * 1000.0
            meta = LLMCallMetadata(
                cache_key=cache_key,
                cache_hit=True,
                model=norm_model,
                temperature=temperature,
                seed=seed,
                max_output_tokens=effective_max_tokens,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                thought_tokens=thought_tokens,
                total_tokens=prompt_tokens + output_tokens + thought_tokens,
                latency_ms=round(orig_latency_ms, 2),
                wall_latency_ms=round(wall_ms, 2),
                estimated_cost_usd=estimate_cost_usd(
                    norm_model, prompt_tokens, output_tokens, thought_tokens
                ),
                pricing_is_provisional=pricing.is_provisional_pricing,
                parse_success=ok,
                parse_error=parse_err,
                parse_strategy=strategy,
                schema_name=response_model.__name__,
                used_schema_fallback=used_fallback,
                attempts=attempts,
                tag=tag,
            )
            self._append_ledger(meta)
            return LLMResponse(raw_text=raw_text, parsed=parsed, metadata=meta)

        # Live invocation
        t_api_start = time.perf_counter()
        raw_out, attempts, used_fallback = self._call_with_retry(
            model=norm_model,
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            seed=seed,
            max_output_tokens=effective_max_tokens,
            response_schema=response_model,
            json_mode=True,
        )
        api_latency_ms = (time.perf_counter() - t_api_start) * 1000.0
        parsed, ok, parse_err, strategy = self._parse_pydantic(
            raw_out.text, response_model
        )

        # Optional 1-shot parse repair if initial JSON failed schema validation
        if not ok and repair_on_parse_error and raw_out.text.strip():
            repair_prompt = (
                "The previous JSON output failed Pydantic schema validation.\n"
                f"Validation error:\n{parse_err}\n\n"
                f"Broken output:\n{raw_out.text[:4000]}\n\n"
                "Fix ONLY the JSON structure/types so it strictly matches the required schema, "
                "preserving all security content."
            )
            t_rep = time.perf_counter()
            rep_out, rep_attempts, rep_fb = self._call_with_retry(
                model=norm_model,
                prompt=repair_prompt,
                system_instruction=system_instruction,
                temperature=0.0,
                seed=seed,
                max_output_tokens=effective_max_tokens,
                response_schema=response_model,
                json_mode=True,
            )
            api_latency_ms += (time.perf_counter() - t_rep) * 1000.0
            attempts += rep_attempts
            used_fallback = used_fallback or rep_fb
            raw_out = RawBackendOutput(
                text=rep_out.text,
                prompt_tokens=raw_out.prompt_tokens + rep_out.prompt_tokens,
                output_tokens=raw_out.output_tokens + rep_out.output_tokens,
                thought_tokens=raw_out.thought_tokens + rep_out.thought_tokens,
            )
            parsed, ok, parse_err, strategy = self._parse_pydantic(
                raw_out.text, response_model
            )
            if ok:
                strategy = f"repaired:{strategy}"

        wall_ms = (time.perf_counter() - t_wall_start) * 1000.0
        total_tokens = (
            raw_out.prompt_tokens + raw_out.output_tokens + raw_out.thought_tokens
        )
        est_cost = estimate_cost_usd(
            norm_model,
            raw_out.prompt_tokens,
            raw_out.output_tokens,
            raw_out.thought_tokens,
        )

        # Only cache responses that either parsed cleanly or returned non-empty text
        if raw_out.text.strip():
            self._write_cache(
                cache_key,
                {
                    "cache_key": cache_key,
                    "model": norm_model,
                    "schema_name": response_model.__name__,
                    "schema_fingerprint": schema_fp,
                    "temperature": temperature,
                    "seed": seed,
                    "max_output_tokens": effective_max_tokens,
                    "raw_text": raw_out.text,
                    "used_schema_fallback": used_fallback,
                    "attempts": attempts,
                    "parse_success": ok,
                    "usage": {
                        "prompt_tokens": raw_out.prompt_tokens,
                        "output_tokens": raw_out.output_tokens,
                        "thought_tokens": raw_out.thought_tokens,
                        "latency_ms": round(api_latency_ms, 2),
                        "estimated_cost_usd": est_cost,
                    },
                    "cached_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )

        meta = LLMCallMetadata(
            cache_key=cache_key,
            cache_hit=False,
            model=norm_model,
            temperature=temperature,
            seed=seed,
            max_output_tokens=effective_max_tokens,
            prompt_tokens=raw_out.prompt_tokens,
            output_tokens=raw_out.output_tokens,
            thought_tokens=raw_out.thought_tokens,
            total_tokens=total_tokens,
            latency_ms=round(api_latency_ms, 2),
            wall_latency_ms=round(wall_ms, 2),
            estimated_cost_usd=est_cost,
            pricing_is_provisional=pricing.is_provisional_pricing,
            parse_success=ok,
            parse_error=parse_err,
            parse_strategy=strategy,
            schema_name=response_model.__name__,
            used_schema_fallback=used_fallback,
            attempts=attempts,
            tag=tag,
        )
        self._append_ledger(meta)
        return LLMResponse(raw_text=raw_out.text, parsed=parsed, metadata=meta)

    def generate_text(
        self,
        prompt: str,
        model: str = "gemini-2.5-flash",
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        seed: Optional[int] = 42,
        max_output_tokens: Optional[int] = None,
        tag: Optional[str] = None,
    ) -> LLMResponse[Any]:
        """Generate an unstructured text response with caching & telemetry."""
        norm_model = normalize_model_id(model)
        pricing = get_model_pricing(norm_model)
        effective_max_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else pricing.default_max_output_tokens
        )
        # Gemini 4 thinking models consume output budget on internal thoughts;
        # enforce a generous floor when callers pass small budgets so JSON isn't truncated.
        if norm_model.startswith("gemini-4-") and effective_max_tokens < 16384:
            effective_max_tokens = max(16384, pricing.default_max_output_tokens)
        cache_key = self.build_cache_key(
            model=norm_model,
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            seed=seed,
            max_output_tokens=effective_max_tokens,
            schema_fingerprint=None,
            json_mode=False,
        )

        t_wall_start = time.perf_counter()
        cached = self._read_cache(cache_key)
        if cached is not None:
            raw_text = str(cached["raw_text"])
            usage = cached["usage"]
            pt = int(usage.get("prompt_tokens", 0))
            ot = int(usage.get("output_tokens", 0))
            tt = int(usage.get("thought_tokens", 0))
            meta = LLMCallMetadata(
                cache_key=cache_key,
                cache_hit=True,
                model=norm_model,
                temperature=temperature,
                seed=seed,
                max_output_tokens=effective_max_tokens,
                prompt_tokens=pt,
                output_tokens=ot,
                thought_tokens=tt,
                total_tokens=pt + ot + tt,
                latency_ms=round(float(usage.get("latency_ms", 0.0)), 2),
                wall_latency_ms=round((time.perf_counter() - t_wall_start) * 1000.0, 2),
                estimated_cost_usd=estimate_cost_usd(norm_model, pt, ot, tt),
                parse_success=True,
                parse_strategy="text",
                attempts=int(cached.get("attempts", 1)),
                tag=tag,
            )
            self._append_ledger(meta)
            return LLMResponse(raw_text=raw_text, parsed=None, metadata=meta)

        t_api = time.perf_counter()
        raw_out, attempts, _ = self._call_with_retry(
            model=norm_model,
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            seed=seed,
            max_output_tokens=effective_max_tokens,
            response_schema=None,
            json_mode=False,
        )
        api_ms = (time.perf_counter() - t_api) * 1000.0
        est_cost = estimate_cost_usd(
            norm_model,
            raw_out.prompt_tokens,
            raw_out.output_tokens,
            raw_out.thought_tokens,
        )
        if raw_out.text.strip():
            self._write_cache(
                cache_key,
                {
                    "cache_key": cache_key,
                    "model": norm_model,
                    "schema_name": None,
                    "temperature": temperature,
                    "seed": seed,
                    "max_output_tokens": effective_max_tokens,
                    "raw_text": raw_out.text,
                    "attempts": attempts,
                    "usage": {
                        "prompt_tokens": raw_out.prompt_tokens,
                        "output_tokens": raw_out.output_tokens,
                        "thought_tokens": raw_out.thought_tokens,
                        "latency_ms": round(api_ms, 2),
                        "estimated_cost_usd": est_cost,
                    },
                    "cached_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
        meta = LLMCallMetadata(
            cache_key=cache_key,
            cache_hit=False,
            model=norm_model,
            temperature=temperature,
            seed=seed,
            max_output_tokens=effective_max_tokens,
            prompt_tokens=raw_out.prompt_tokens,
            output_tokens=raw_out.output_tokens,
            thought_tokens=raw_out.thought_tokens,
            total_tokens=(
                raw_out.prompt_tokens + raw_out.output_tokens + raw_out.thought_tokens
            ),
            latency_ms=round(api_ms, 2),
            wall_latency_ms=round((time.perf_counter() - t_wall_start) * 1000.0, 2),
            estimated_cost_usd=est_cost,
            parse_success=True,
            parse_strategy="text",
            attempts=attempts,
            tag=tag,
        )
        self._append_ledger(meta)
        return LLMResponse(raw_text=raw_out.text, parsed=None, metadata=meta)

    def get_cost_summary(self, tag_prefix: Optional[str] = None) -> dict[str, Any]:
        """Aggregate tokens, cost, latency, cache hit rate, and parse rate for this session."""
        calls = [
            c
            for c in self.session_calls
            if tag_prefix is None or (c.tag or "").startswith(tag_prefix)
        ]
        by_model: dict[str, dict[str, Any]] = {}
        for c in calls:
            bucket = by_model.setdefault(
                c.model,
                {
                    "calls": 0,
                    "cache_hits": 0,
                    "parse_failures": 0,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "thought_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "total_latency_ms": 0.0,
                },
            )
            bucket["calls"] += 1
            bucket["cache_hits"] += int(c.cache_hit)
            bucket["parse_failures"] += int(not c.parse_success)
            bucket["prompt_tokens"] += c.prompt_tokens
            bucket["output_tokens"] += c.output_tokens
            bucket["thought_tokens"] += c.thought_tokens
            bucket["total_tokens"] += c.total_tokens
            bucket["estimated_cost_usd"] = round(
                bucket["estimated_cost_usd"] + c.estimated_cost_usd, 8
            )
            bucket["total_latency_ms"] = round(
                bucket["total_latency_ms"] + c.latency_ms, 2
            )

        total_calls = len(calls)
        return {
            "total_calls": total_calls,
            "cache_hits": sum(int(c.cache_hit) for c in calls),
            "parse_failures": sum(int(not c.parse_success) for c in calls),
            "prompt_tokens": sum(c.prompt_tokens for c in calls),
            "output_tokens": sum(c.output_tokens for c in calls),
            "thought_tokens": sum(c.thought_tokens for c in calls),
            "total_tokens": sum(c.total_tokens for c in calls),
            "estimated_cost_usd": round(
                sum(c.estimated_cost_usd for c in calls), 8
            ),
            "total_latency_ms": round(sum(c.latency_ms for c in calls), 2),
            "by_model": by_model,
        }

    @staticmethod
    def list_supported_models() -> list[str]:
        return sorted(MODEL_PRICING.keys())
