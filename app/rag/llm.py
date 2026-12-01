"""
Single gateway for all LLM calls (strict single-LLM Gemini architecture via google-genai).
Model and API key come from environment variables only.
No other file in this project may call an LLM provider directly.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import random
import re
import time
from collections.abc import Generator
from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
from typing import Any

from app.config import settings

_logger = logging.getLogger("chatbot.rag.llm")

_TRANSIENT_MARKERS: tuple[str, ...] = (
    "timeout",
    "timed out",
    "deadline",
    "unavailable",
    "503",
    "502",
    "504",
    "500",
    "connection reset",
    "connection closed",
    "disconnected",
    "remoteprotocol",
    "protocolerror",
    "temporarily",
)

_DAILY_QUOTA_MARKERS: tuple[str, ...] = (
    "generate_content_free_tier_requests",
    "free_tier_requests",
    "per day",
    "per_day",
    "daily limit",
    "requests per day",
)

_MAX_SAME_MODEL_ATTEMPTS: int = 3
_BACKOFF_BASE_S: float = 0.25
_BACKOFF_CAP_S: float = 4.0
_MAX_RETRY_AFTER_S: float = 12.0


class LLMProviderError(RuntimeError):
    """Raised on upstream Gemini API errors, quota exhaustion, content filtering, or missing API keys."""


# Standard per-1M token pricing estimates in USD (input, output) for cost monitoring
_GEMINI_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.6-flash": (0.30, 2.50),
    "gemini-3.8-flash": (0.30, 2.50),
}
_DEFAULT_GEMINI_PRICING_PER_1M: tuple[float, float] = (0.10, 0.40)


def estimate_gemini_cost_usd(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimates USD model cost from token counts for cost observability."""
    if prompt_tokens <= 0 and completion_tokens <= 0:
        return 0.0
    in_rate, out_rate = _GEMINI_PRICING_PER_1M.get(
        (model_name or "").strip().lower(),
        _DEFAULT_GEMINI_PRICING_PER_1M,
    )
    cost = (max(0, prompt_tokens) * in_rate + max(0, completion_tokens) * out_rate) / 1_000_000.0
    return round(cost, 8)


@dataclass
class LLMStreamMeta:
    """Tracks finish reason, truncation, filtering, token usage, cost, and latency."""

    provider: str = "gemini"
    model: str = ""
    finish_reason: str | None = None
    truncated: bool = False
    content_filtered: bool = False
    max_output_tokens: int = 8192
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    temperature: float = 0.3
    top_p: float = 0.9


_STREAM_META_VAR: contextvars.ContextVar[LLMStreamMeta | None] = contextvars.ContextVar(
    "chatbot_llm_stream_meta", default=None
)


def get_last_stream_meta() -> dict[str, object]:
    """Returns metadata dict for the most recent stream_llm call in this execution context."""
    meta = _STREAM_META_VAR.get()
    return asdict(meta) if meta is not None else asdict(LLMStreamMeta(model=settings.llm_model))


def reset_stream_meta() -> None:
    """Clears execution-local stream metadata so prior calls never bleed into subsequent turns."""
    _STREAM_META_VAR.set(None)


def _resolved_max_output_tokens() -> int:
    """Resolves model-aware output token ceiling cleanly above safety minimum from model profile."""
    from app.rag.history_budget import get_model_token_profile  # noqa: PLC0415

    _, allowed = get_model_token_profile(settings.llm_provider, settings.llm_model)
    return max(64, int(allowed))


def _has_valid_key(key: str) -> bool:
    """Verifies that key is non-empty and not a default template placeholder."""
    cleaned = key.strip()
    return bool(cleaned and not cleaned.startswith("your-") and not cleaned.startswith("your_"))


def _resolve_gemini_model() -> str:
    """Returns the single configured Gemini model without automatic fallback models."""
    model_name = (settings.llm_model or "").strip()
    if not model_name:
        raise LLMProviderError("LLM_MODEL is not configured.")
    return model_name


def get_active_llm_provider() -> str:
    """Returns active LLM provider ('gemini', 'unconfigured', or 'mock' in isolated tests)."""
    raw = settings.llm_provider.lower().strip()
    if raw == "mock":
        return "mock"
    if raw == "gemini":
        return "gemini" if _has_valid_key(settings.gemini_api_key) else "unconfigured"
    return "unsupported"


def _extract_http_status_code(exc: Exception) -> int | None:
    """Extracts numeric HTTP status code from google-genai APIError or underlying response."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    resp = getattr(exc, "response", None)
    resp_code = getattr(resp, "status_code", None) if resp is not None else None
    if isinstance(resp_code, int) and 100 <= resp_code <= 599:
        return resp_code
    match = re.match(r"^\s*(400|401|403|404|408|429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def _is_daily_quota_exhausted(exc: Exception) -> bool:
    """Returns True when error reflects non-retryable daily quota exhaustion rather than transient RPM limits."""
    msg = str(exc).lower()
    if any(tok in msg for tok in ("per minute", "per_minute", "requests per minute", "rpm limit")):
        return False
    return any(marker in msg for marker in _DAILY_QUOTA_MARKERS)


def _is_quota_or_rate_limit_error(exc: Exception) -> bool:
    """Returns True for HTTP 429 / RESOURCE_EXHAUSTED rate-limit or quota exceptions."""
    if _extract_http_status_code(exc) == 429:
        return True
    status = str(getattr(exc, "status", "") or "").upper()
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "RESOURCE_EXHAUSTED" in status
        or "toomanyrequests" in name
        or "resourceexhausted" in name
        or "rate limit" in msg
        or "quota exceeded" in msg
    )


def _is_bad_request_error(exc: Exception) -> bool:
    """Returns True for genuine HTTP 400 invalid-argument requests distinct from 429 quota."""
    if _is_quota_or_rate_limit_error(exc):
        return False
    code = _extract_http_status_code(exc)
    status = str(getattr(exc, "status", "") or "").upper()
    name = type(exc).__name__.lower()
    return code == 400 or status == "INVALID_ARGUMENT" or "badrequest" in name


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    """Parses Retry-After header or message delay hint, capped at _MAX_RETRY_AFTER_S."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    raw_hdr = headers.get("retry-after") or headers.get("Retry-After") if headers else None
    if raw_hdr:
        try:
            return min(max(0.0, float(raw_hdr)), _MAX_RETRY_AFTER_S)
        except ValueError:
            try:
                target_dt = parsedate_to_datetime(str(raw_hdr))
                delta = target_dt.timestamp() - time.time()
                return min(max(0.0, delta), _MAX_RETRY_AFTER_S)
            except Exception:
                pass
    match = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s", str(exc), re.IGNORECASE)
    if match:
        return min(max(0.0, float(match.group(1))), _MAX_RETRY_AFTER_S)
    return None


def _compute_retry_delay_seconds(attempt: int, exc: Exception) -> float:
    """Computes bounded exponential backoff with jitter, honoring Retry-After when supplied."""
    hint = _extract_retry_after_seconds(exc)
    if hint is not None:
        return hint
    base = min(_BACKOFF_CAP_S, _BACKOFF_BASE_S * (2 ** max(0, attempt - 1)))
    return round(base * random.uniform(0.75, 1.25), 3)


def _is_transient_gemini_error(exc: Exception) -> bool:
    """Identifies temporary rate limits and 5xx/network errors eligible for same-model retry."""
    if isinstance(exc, LLMProviderError) or _is_daily_quota_exhausted(exc) or _is_bad_request_error(exc):
        return False
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    if _is_quota_or_rate_limit_error(exc):
        return True
    code = _extract_http_status_code(exc)
    if code is not None and code >= 500:
        return True
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("timeout", "unavailable", "deadline", "internalserver", "serviceunavailable")):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def _raise_classified_gemini_error(model_name: str, exc: Exception, attempt: int, op_label: str) -> None:
    """Translates terminal Gemini SDK exceptions into clear, secret-free LLMProviderError messages."""
    if isinstance(exc, LLMProviderError):
        raise exc
    if _is_daily_quota_exhausted(exc):
        raise LLMProviderError(
            f"Gemini daily request quota exhausted on {model_name} (HTTP 429). "
            "Retry after daily quota reset or upgrade API billing."
        ) from exc
    if _is_quota_or_rate_limit_error(exc):
        raise LLMProviderError(
            f"Gemini rate limit exceeded on {model_name} (HTTP 429) after {attempt} attempt(s)."
        ) from exc
    if _is_bad_request_error(exc):
        raise LLMProviderError(
            f"Gemini request rejected (HTTP 400 BadRequest) on {model_name}."
        ) from exc
    raise LLMProviderError(f"Gemini {op_label} failed on {model_name}: {type(exc).__name__}") from exc


def _log_invocation(
    operation: str,
    model_name: str,
    attempt: int,
    latency_ms: float,
    status: str,
    finish_reason: str | None = None,
    error_type: str | None = None,
    retry_delay_s: float | None = None,
    in_tokens: int = 0,
    out_tokens: int = 0,
) -> None:
    """Logs safe LLM invocation telemetry (latency, token counts, cost, finish reason) without secrets."""
    parts = [
        f"op={operation}",
        "provider=gemini",
        f"model={model_name}",
        f"attempt={attempt}",
        f"status={status}",
        f"latency_ms={latency_ms:.1f}",
    ]
    if in_tokens or out_tokens:
        cost_usd = estimate_gemini_cost_usd(model_name, in_tokens, out_tokens)
        parts.append(f"in_tokens={in_tokens}")
        parts.append(f"out_tokens={out_tokens}")
        parts.append(f"cost_usd={cost_usd:.6f}")
    if finish_reason:
        parts.append(f"finish_reason={finish_reason}")
    if error_type:
        parts.append(f"error_type={error_type}")
    if retry_delay_s is not None:
        parts.append(f"retry_delay_s={retry_delay_s:.2f}")
    msg = "Gemini invocation: " + " ".join(parts)
    if status == "ok":
        _logger.info(msg)
    elif status == "retry":
        _logger.warning(msg)
    else:
        _logger.error(msg)


def complete_llm(
    messages: list[dict[str, str]],
    max_tokens: int = 400,
    temperature: float = 0.0,
    timeout: float = 30.0,
    model: str | None = None,
) -> str:
    """Executes non-streaming completion strictly through the single configured Gemini model."""
    del model  # Single-LLM policy: always use settings.llm_model
    provider = settings.llm_provider.lower().strip()
    _STREAM_META_VAR.set(
        LLMStreamMeta(
            provider=provider,
            model=settings.llm_model,
            max_output_tokens=max_tokens,
            temperature=temperature,
            top_p=float(getattr(settings, "llm_top_p", 0.9)),
        )
    )
    if provider == "mock":
        return _complete_mock(messages)
    if provider != "gemini":
        raise LLMProviderError(f"Unsupported LLM_PROVIDER={provider!r}. Only 'gemini' is supported.")
    if not _has_valid_key(settings.gemini_api_key):
        raise LLMProviderError("GEMINI_API_KEY is missing or invalid.")
    return _complete_gemini(messages, max_tokens=max_tokens, temperature=temperature, timeout=timeout)


def complete_json_llm(
    messages: list[dict[str, str]],
    max_tokens: int = 700,
    temperature: float = 0.0,
    timeout: float = 12.0,
) -> str:
    """Executes bounded JSON completion through the single configured Gemini model cleanly."""
    provider = settings.llm_provider.lower().strip()
    if provider != "gemini" or not _has_valid_key(settings.gemini_api_key):
        return "{}"
    prev_meta = _STREAM_META_VAR.get()
    try:
        return _complete_gemini(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            response_mime_type="application/json",
        )
    finally:
        _STREAM_META_VAR.set(prev_meta)


def stream_llm(
    messages: list[dict[str, str]],
) -> Generator[str, None, None]:
    """Streams response tokens strictly from the single configured Gemini model without mock fallback."""
    provider = settings.llm_provider.lower().strip()
    max_out = _resolved_max_output_tokens()
    temp = float(getattr(settings, "llm_temperature", 0.3))
    top_p = float(getattr(settings, "llm_top_p", 0.9))
    model_name = settings.llm_model
    _STREAM_META_VAR.set(
        LLMStreamMeta(
            provider=provider,
            model=model_name,
            max_output_tokens=max_out,
            temperature=temp,
            top_p=top_p,
        )
    )

    if provider == "mock":
        yield from _stream_mock(messages)
        return
    if provider != "gemini":
        raise LLMProviderError(f"Unsupported LLM_PROVIDER={provider!r}. Only 'gemini' is supported.")
    if not _has_valid_key(settings.gemini_api_key):
        raise LLMProviderError("GEMINI_API_KEY is missing or invalid.")
    yield from _stream_gemini(messages)


def _extract_doc_snippets(user_msg: str) -> list[str]:
    """Extracts relevant text snippets from retrieved context documents for isolated mock mode."""
    doc_matches = re.findall(
        r'<document\s+source="([^"]+)"[^>]*>(.*?)</document>', user_msg, re.DOTALL
    )
    q_match = re.search(r"<question>(.*?)</question>", user_msg, re.DOTALL)
    q_text = q_match.group(1).strip() if q_match else ""
    q_words = {w.lower() for w in re.findall(r"\w+", q_text) if len(w) > 2}

    snippets: list[str] = []
    for _src, content in doc_matches:
        clean = content.replace("&lt;", "<").replace("&gt;", ">")
        lines = [
            line.strip()
            for line in clean.splitlines()
            if line.strip() and not line.strip().startswith("---")
        ]
        matched = [
            line.lstrip("#").strip()
            for line in lines
            if q_words & {w.lower() for w in re.findall(r"\w+", line)}
        ]
        if matched:
            snippets.extend(matched[:3])
        elif lines:
            snippets.extend([line.lstrip("#").strip() for line in lines if not line.startswith("#")][:2])
    return snippets[:4]


def _build_mock_response(user_msg: str) -> str:
    """Builds deterministic synthetic answer text strictly for explicit isolated test mode."""
    if "No relevant documents were found" in user_msg:
        from app.rag.prompt import get_no_context_message  # noqa: PLC0415

        q_match = re.search(r"<question>(.*?)</question>", user_msg, re.DOTALL)
        q_text = q_match.group(1).strip() if q_match else ""
        return get_no_context_message(q_text)

    sources = list(dict.fromkeys(re.findall(r'<document\s+source="([^"]+)"', user_msg)))
    snippets = _extract_doc_snippets(user_msg)
    response_text = "According to company documentation:\n"
    for item in snippets:
        response_text += f"- {item}\n"
    if sources:
        response_text += f"\nSources: {', '.join(sources)}"
    return response_text


def _stream_mock(messages: list[dict[str, str]]) -> Generator[str, None, None]:
    """Simulates token streaming strictly when LLM_PROVIDER='mock' in automated tests."""
    delay_s = max(0, settings.mock_token_delay_ms) / 1000.0
    user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    text = _build_mock_response(user_msg)
    for token in re.findall(r"\S+|\n|\s+", text):
        if delay_s > 0:
            time.sleep(delay_s)
        yield token


def _complete_mock(messages: list[dict[str, str]]) -> str:
    """Returns deterministic mock completion strictly when LLM_PROVIDER='mock' in tests."""
    user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    return user_msg


def _extract_gemini_chunk_text(chunk: object) -> str:
    """Extracts text from a Gemini response/chunk while ignoring metadata-only chunks safely."""
    try:
        text = getattr(chunk, "text", None)
        if isinstance(text, str):
            return text
    except ValueError:
        return ""
    candidates = getattr(chunk, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        return "".join(str(getattr(p, "text", "") or "") for p in parts)
    return ""


def _extract_gemini_finish_reason(chunk: object) -> object:
    """Extracts the first candidate finish_reason from a Gemini response/chunk when present."""
    candidates = getattr(chunk, "candidates", None) or []
    if not candidates:
        return None
    return getattr(candidates[0], "finish_reason", None)


def _extract_block_reason(resp_or_chunk: object) -> str | None:
    """Extracts prompt-level block reason from prompt_feedback when present."""
    feedback = getattr(resp_or_chunk, "prompt_feedback", None)
    reason = getattr(feedback, "block_reason", None) if feedback is not None else None
    if reason is None:
        return None
    label = str(getattr(reason, "name", reason)).strip().upper()
    if label in ("", "NONE", "BLOCK_REASON_UNSPECIFIED", "0"):
        return None
    return label


def _is_safety_or_blocked_finish(finish_reason: object) -> bool:
    """Returns True when Gemini halted due to safety, recitation, or policy blocking."""
    if finish_reason is None:
        return False
    raw_val = getattr(finish_reason, "value", finish_reason)
    if isinstance(raw_val, int):
        return raw_val not in (0, 1, 2)
    label = str(finish_reason).strip().upper()
    allowed = (
        "", "0", "1", "2",
        "STOP", "MAX_TOKENS", "FINISH_REASON_UNSPECIFIED",
        "FINISHREASON.STOP", "FINISHREASON.MAX_TOKENS", "FINISHREASON.FINISH_REASON_UNSPECIFIED",
        "FINISH_REASON.STOP", "FINISH_REASON.MAX_TOKENS", "FINISH_REASON.FINISH_REASON_UNSPECIFIED",
    )
    return label not in allowed


def _is_max_tokens_finish(finish_reason: object) -> bool:
    """Returns True when Gemini stopped because output reached max_output_tokens."""
    if finish_reason is None:
        return False
    raw_val = getattr(finish_reason, "value", finish_reason)
    if isinstance(raw_val, int):
        return raw_val == 2
    label = str(finish_reason).strip().upper()
    return label in ("2", "MAX_TOKENS", "FINISHREASON.MAX_TOKENS", "FINISH_REASON.MAX_TOKENS")


def _extract_usage_tokens(resp_or_chunk: object) -> tuple[int, int, int]:
    """Extracts (prompt_tokens, completion_tokens, total_tokens) from SDK usage_metadata when present."""
    usage = getattr(resp_or_chunk, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    tot_tok = int(getattr(usage, "total_token_count", 0) or (in_tok + out_tok))
    return in_tok, out_tok, tot_tok


def _record_usage_tokens(in_tok: int, out_tok: int, tot_tok: int, latency_ms: float | None = None) -> None:
    """Updates execution-local stream metadata with latest SDK token counters, cost, and latency."""
    meta = _STREAM_META_VAR.get() or LLMStreamMeta(model=settings.llm_model, max_output_tokens=_resolved_max_output_tokens())
    if in_tok or out_tok or tot_tok:
        meta.prompt_tokens = max(meta.prompt_tokens, in_tok)
        meta.completion_tokens = max(meta.completion_tokens, out_tok)
        meta.total_tokens = max(meta.total_tokens, tot_tok)
        meta.estimated_cost_usd = estimate_gemini_cost_usd(
            meta.model, meta.prompt_tokens, meta.completion_tokens
        )
    if latency_ms is not None and latency_ms >= 0:
        meta.latency_ms = round(latency_ms, 2)
    _STREAM_META_VAR.set(meta)


def _enforce_context_window_guard(
    messages: list[dict[str, str]],
    max_output_tokens: int,
    context_window: int | None = None,
) -> list[dict[str, str]]:
    """Safely trims oldest middle history turns if total prompt tokens approach context window overflow."""
    from app.rag.history_budget import estimate_tokens, get_model_token_profile  # noqa: PLC0415

    resolved_win, _ = get_model_token_profile(settings.llm_provider, settings.llm_model)
    window = context_window if context_window is not None else resolved_win
    max_input_tokens = max(512, window - max(64, max_output_tokens) - 256)

    guarded = [dict(m) for m in messages]
    total_est = sum(estimate_tokens(m.get("content", "")) for m in guarded)
    if total_est <= max_input_tokens:
        return guarded

    # Drop oldest non-system history turns while preserving system prompt and final user turn
    while len(guarded) > 2 and total_est > max_input_tokens:
        drop_idx = next((idx for idx, m in enumerate(guarded[:-1]) if m.get("role") != "system"), None)
        if drop_idx is None:
            break
        removed = guarded.pop(drop_idx)
        total_est -= estimate_tokens(removed.get("content", ""))

    # As last resort, clip oversized final user message proportionally rather than hitting HTTP 400
    if total_est > max_input_tokens and guarded:
        head_tokens = sum(estimate_tokens(m.get("content", "")) for m in guarded[:-1])
        remaining_tokens = max(256, max_input_tokens - head_tokens)
        last_msg = guarded[-1]
        max_chars = remaining_tokens * 3
        if len(last_msg.get("content", "")) > max_chars:
            last_msg["content"] = last_msg["content"][:max_chars] + "\n...[trimmed for token safety]"

    _logger.warning("Context window guard trimmed oversized prompt payload cleanly (est_tokens<=%d).", max_input_tokens)
    return guarded


def _record_finish_reason(model_name: str, fin: object) -> None:
    """Updates execution-local stream metadata with normalized finish_reason and truncation state."""
    meta = _STREAM_META_VAR.get() or LLMStreamMeta(model=model_name, max_output_tokens=_resolved_max_output_tokens())
    meta.model = model_name
    if fin is None:
        _STREAM_META_VAR.set(meta)
        return
    fin_str = str(getattr(fin, "name", fin)).strip().lower()
    meta.finish_reason = fin_str
    if _is_max_tokens_finish(fin):
        meta.truncated = True
    if _is_safety_or_blocked_finish(fin):
        meta.content_filtered = True
    _STREAM_META_VAR.set(meta)


def _build_gemini_contents(
    messages: list[dict[str, str]],
) -> tuple[str, list[dict[str, object]]]:
    """Splits chat messages into system instruction and google-genai contents list."""
    system_content = next((m["content"] for m in messages if m["role"] == "system"), "")
    contents: list[dict[str, object]] = [
        {
            "role": "user" if m["role"] == "user" else "model",
            "parts": [{"text": m["content"]}],
        }
        for m in messages
        if m["role"] != "system"
    ]
    return system_content, contents


def _get_genai_types() -> Any:  # module google.genai.types | None
    """Returns google.genai.types from active sys.modules stub or installed SDK cleanly."""
    from google import genai  # noqa: PLC0415

    mod_types = getattr(genai, "types", None)
    if mod_types is not None:
        return mod_types
    try:
        from google.genai import types as sdk_types  # noqa: PLC0415

        return sdk_types
    except ImportError:
        return None


def _build_genai_client(timeout_s: float | None = None) -> Any:  # google.genai.Client
    """Creates a google-genai client with SDK auto-retry disabled so gateway handles backoff."""
    from google import genai  # noqa: PLC0415

    genai_types = _get_genai_types()
    http_cls = getattr(genai_types, "HttpOptions", None) if genai_types is not None else None
    retry_cls = getattr(genai_types, "HttpRetryOptions", None) if genai_types is not None else None
    if callable(http_cls):
        opt_kwargs: dict[str, Any] = {}
        if callable(retry_cls):
            opt_kwargs["retry_options"] = retry_cls(attempts=1)
        if timeout_s is not None:
            opt_kwargs["timeout"] = int(max(30_000, round(timeout_s * 1000)))
        return genai.Client(api_key=settings.gemini_api_key, http_options=http_cls(**opt_kwargs))
    return genai.Client(api_key=settings.gemini_api_key)


def _build_generate_config(
    system_instruction: str,
    temperature: float,
    max_output_tokens: int,
    top_p: float | None = None,
    stop_sequences: list[str] | None = None,
    response_mime_type: str | None = None,
) -> Any:  # types.GenerateContentConfig | dict[str, object]
    """Builds GenerateContentConfig with bounded temperature, top_p, token cap, and optional stop sequences."""
    genai_types = _get_genai_types()
    kwargs: dict[str, Any] = {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if top_p is not None:
        kwargs["top_p"] = top_p
    if stop_sequences:
        kwargs["stop_sequences"] = list(stop_sequences)
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if response_mime_type:
        kwargs["response_mime_type"] = response_mime_type
    cfg_cls = getattr(genai_types, "GenerateContentConfig", None) if genai_types is not None else None
    return cfg_cls(**kwargs) if callable(cfg_cls) else kwargs


def _stream_gemini(messages: list[dict[str, str]]) -> Generator[str, None, None]:
    """Streams tokens from the single configured Gemini model via google-genai."""
    max_out = _resolved_max_output_tokens()
    safe_messages = _enforce_context_window_guard(messages, max_output_tokens=max_out)
    system_content, contents = _build_gemini_contents(safe_messages)
    model_name = _resolve_gemini_model()
    stream_timeout_s = float(getattr(settings, "llm_stream_timeout_s", 60.0))
    client = _build_genai_client(timeout_s=stream_timeout_s)
    top_p = float(getattr(settings, "llm_top_p", 0.9))
    config = _build_generate_config(
        system_content,
        float(getattr(settings, "llm_temperature", 0.3)),
        max_out,
        top_p=top_p,
    )

    for attempt in range(1, _MAX_SAME_MODEL_ATTEMPTS + 1):
        t0 = time.perf_counter()
        yielded = False
        last_finish: object = None
        block_reason: str | None = None
        in_tok, out_tok = 0, 0
        try:
            response = client.models.generate_content_stream(
                model=model_name,
                contents=contents,
                config=config,
            )
            for chunk in response:
                block_reason = block_reason or _extract_block_reason(chunk)
                fin = _extract_gemini_finish_reason(chunk)
                if fin is not None:
                    last_finish = fin
                    _record_finish_reason(model_name, fin)
                c_in, c_out, c_tot = _extract_usage_tokens(chunk)
                if c_in or c_out or c_tot:
                    in_tok = max(in_tok, c_in)
                    out_tok = max(out_tok, c_out)
                    _record_usage_tokens(c_in, c_out, c_tot)
                text = _extract_gemini_chunk_text(chunk)
                if text:
                    yield text
                    yielded = True

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            fin_label = str(getattr(last_finish, "name", last_finish)) if last_finish is not None else "STOP"
            if block_reason or _is_safety_or_blocked_finish(last_finish):
                _log_invocation("stream", model_name, attempt, elapsed_ms, "error", finish_reason=block_reason or fin_label, error_type="ContentFiltered", in_tokens=in_tok, out_tokens=out_tok)
                raise LLMProviderError(f"Gemini stream blocked on {model_name}: finish_reason={block_reason or fin_label}")
            if yielded:
                _record_usage_tokens(in_tok, out_tok, in_tok + out_tok, latency_ms=elapsed_ms)
                _log_invocation("stream", model_name, attempt, elapsed_ms, "ok", finish_reason=fin_label, in_tokens=in_tok, out_tokens=out_tok)
                return
            _log_invocation("stream", model_name, attempt, elapsed_ms, "error", finish_reason=fin_label, error_type="EmptyResponse", in_tokens=in_tok, out_tokens=out_tok)
            raise LLMProviderError(f"Gemini returned an empty stream on {model_name}.")
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if yielded:
                _log_invocation("stream", model_name, attempt, elapsed_ms, "error", error_type=type(exc).__name__, in_tokens=in_tok, out_tokens=out_tok)
                raise
            if attempt < _MAX_SAME_MODEL_ATTEMPTS and _is_transient_gemini_error(exc):
                delay_s = _compute_retry_delay_seconds(attempt, exc)
                _log_invocation("stream", model_name, attempt, elapsed_ms, "retry", error_type=type(exc).__name__, retry_delay_s=delay_s)
                time.sleep(delay_s)
                continue
            err_label = "QuotaExhausted429" if _is_daily_quota_exhausted(exc) else type(exc).__name__
            status = "quota_exhausted" if _is_daily_quota_exhausted(exc) else "error"
            _log_invocation("stream", model_name, attempt, elapsed_ms, status, error_type=err_label)
            _raise_classified_gemini_error(model_name, exc, attempt, "stream")


def _complete_gemini(
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout: float,
    response_mime_type: str | None = None,
) -> str:
    """Completes non-streaming generation (e.g. query rewrite) on the single Gemini model via google-genai."""
    model_name = _resolve_gemini_model()
    safe_messages = _enforce_context_window_guard(messages, max_output_tokens=max_tokens)
    system_content, contents = _build_gemini_contents(safe_messages)
    client = _build_genai_client(timeout_s=timeout)
    config = _build_generate_config(
        system_content,
        temperature,
        max_tokens,
        top_p=float(getattr(settings, "llm_top_p", 0.9)) if temperature > 0.0 else None,
        response_mime_type=response_mime_type,
    )

    for attempt in range(1, _MAX_SAME_MODEL_ATTEMPTS + 1):
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            in_tok, out_tok, tot_tok = _extract_usage_tokens(resp)
            _record_usage_tokens(in_tok, out_tok, tot_tok, latency_ms=elapsed_ms)
            block_reason = _extract_block_reason(resp)
            fin = _extract_gemini_finish_reason(resp)
            if fin is not None:
                _record_finish_reason(model_name, fin)
            if block_reason or _is_safety_or_blocked_finish(fin):
                fin_label = block_reason or str(getattr(fin, "name", fin))
                _log_invocation("complete", model_name, attempt, elapsed_ms, "error", finish_reason=fin_label, error_type="ContentFiltered", in_tokens=in_tok, out_tokens=out_tok)
                raise LLMProviderError(f"Gemini completion blocked on {model_name}: finish_reason={fin_label}")
            text = _extract_gemini_chunk_text(resp).strip()
            if text:
                _log_invocation("complete", model_name, attempt, elapsed_ms, "ok", in_tokens=in_tok, out_tokens=out_tok)
                return text
            _log_invocation("complete", model_name, attempt, elapsed_ms, "error", error_type="EmptyResponse", in_tokens=in_tok, out_tokens=out_tok)
            raise LLMProviderError(f"Gemini returned an empty completion on {model_name}.")
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if attempt < _MAX_SAME_MODEL_ATTEMPTS and _is_transient_gemini_error(exc):
                delay_s = _compute_retry_delay_seconds(attempt, exc)
                _log_invocation("complete", model_name, attempt, elapsed_ms, "retry", error_type=type(exc).__name__, retry_delay_s=delay_s)
                time.sleep(delay_s)
                continue
            err_label = "QuotaExhausted429" if _is_daily_quota_exhausted(exc) else type(exc).__name__
            status = "quota_exhausted" if _is_daily_quota_exhausted(exc) else "error"
            _log_invocation("complete", model_name, attempt, elapsed_ms, status, error_type=err_label)
            _raise_classified_gemini_error(model_name, exc, attempt, "completion")
