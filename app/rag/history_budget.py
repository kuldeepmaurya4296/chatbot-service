"""Token-aware context window estimation, history budgeting, and older turn summarization."""
from __future__ import annotations

import logging
import re
from typing import Any

from app.config import settings

_logger = logging.getLogger("chatbot.rag.history_budget")

DEFAULT_SYSTEM_TOKEN_RESERVE: int = 350
DEFAULT_CONTEXT_TOKEN_RESERVE: int = 1200
DEFAULT_MAX_CONTEXT_WINDOW: int = 4096
DEFAULT_MAX_HISTORY_TOKENS: int = 1500
DEFAULT_GEMINI_HISTORY_TOKENS: int = 6000
DEFAULT_CONTEXT_TOKEN_LIMIT: int = 5500
MAX_SUMMARY_CHARS: int = 1800

_ENTITY_ID_RE: re.Pattern[str] = re.compile(
    r"\b(?:[A-Z]{2,8}-\d+|[A-Z]{2,8}-\d{4}-\d+|[A-Z]{4,8}\d{4,}[A-Z0-9]*|#?INV-[A-Za-z0-9-]+)\b",
    re.IGNORECASE,
)
_DATE_RE: re.Pattern[str] = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})\b")
_METRIC_RE: re.Pattern[str] = re.compile(
    r"(?:₹\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:INR|USD|LPA|days?|hours?|hrs?|months?|years?|%)\b)",
    re.IGNORECASE,
)
_FILE_OR_SOURCE_RE: re.Pattern[str] = re.compile(
    r"\b(?:mongo:[a-z0-9_]+|[\w.-]+\.(?:py|ts|tsx|js|json|yaml|yml|md|sql))\b",
    re.IGNORECASE,
)
_USER_INSTRUCTION_HINTS: tuple[str, ...] = (
    "hinglish", "hindi", "english", "bullet", "bullets", "table", "short", "brief",
    "concise", "detail", "detailed", "step by step", "step-by-step", "always",
    "hamesha", "sirf", "only", "format", "exclude", "don't", "do not", "mat ",
    "json", "csv", "code example", "with example", "in short",
)

_META_DIRECTIVE_HINTS: tuple[str, ...] = (
    "hamesha", "always", "sirf", "only", "bullet", "bullets", "bullet points",
    "reply", "respond", "response", "format", "concise", "brief", "in short",
    "short me", "hindi me", "hinglish me", "english me", "table me", "point wise",
    "json me", "step by step", "step-by-step",
)

_ERP_SUBSTANTIVE_HINTS: frozenset[str] = frozenset({
    "sla", "slas", "manager", "load", "leave", "leaves", "holiday", "holidays",
    "client", "clients", "seller", "sellers", "invoice", "invoices", "task", "tasks",
    "lead", "leads", "employee", "employees", "team", "teams", "dept", "department",
    "departments", "kpi", "kpis", "plan", "plans", "pricing", "policy",
    "policies", "approval", "approvals", "ticket", "tickets", "job", "jobs",
    "application", "applications", "gst", "cgst", "sgst", "igst", "revenue",
    "asset", "assets", "erp", "profile", "role", "scope", "permission",
    "permissions", "coupon", "coupons", "announcement", "announcements",
    "account", "accounts", "snapshot", "company", "service", "services",
    "salary", "payroll", "score", "target", "targets", "moharram", "muharram",
    "workflow", "defaults", "backup", "vpn", "office",
    "overview", "modules", "module", "pillars", "pillar", "workspace",
})

# Model-aware context window & safe output token caps: (context_window, recommended_max_output)
MODEL_TOKEN_PROFILES: dict[str, tuple[int, int]] = {
    "gemini-3.5-flash-lite": (1000000, 8192),
    "gemini-3.5-flash": (1000000, 8192),
    "gemini-3.8-flash": (1000000, 8192),
    "gemini-3.6-flash": (1000000, 8192),
    "gemini-3.1-flash-lite": (1000000, 8192),
}


def get_model_token_profile(
    provider: str | None = None,
    model: str | None = None,
) -> tuple[int, int]:
    """Resolves (context_window, max_output_tokens) for the active Gemini model."""
    active_model = (model or settings.llm_model or "").strip().lower()
    active_prov = (provider or settings.llm_provider or "").strip().lower()
    if active_model in MODEL_TOKEN_PROFILES:
        win, model_out = MODEL_TOKEN_PROFILES[active_model]
        return win, min(max(settings.max_output_tokens, 64), model_out) if settings.max_output_tokens > 0 else model_out
    if active_prov == "gemini":
        return 1000000, min(max(settings.max_output_tokens, 64), 8192)
    return DEFAULT_MAX_CONTEXT_WINDOW, min(max(settings.max_output_tokens, 64), 1024)


def compute_dynamic_token_budgets(
    history: list[dict[str, Any]] | None = None,
    system_prompt: str = "",
    entity_data: str = "",
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, int]:
    """Allocates non-overflowing dynamic budgets for system, entity, history, chunks, and output."""
    context_window, out_tokens = get_model_token_profile(provider, model)
    sys_tokens = max(DEFAULT_SYSTEM_TOKEN_RESERVE, estimate_tokens(system_prompt)) if system_prompt else DEFAULT_SYSTEM_TOKEN_RESERVE
    ent_tokens = estimate_tokens(entity_data) if entity_data else 0
    safe_margin = 256
    available = max(600, context_window - sys_tokens - out_tokens - ent_tokens - safe_margin)
    hist_cap = DEFAULT_GEMINI_HISTORY_TOKENS if context_window >= 32768 else DEFAULT_MAX_HISTORY_TOKENS
    hist_budget = min(hist_cap, max(200, int(available * 0.25)))
    chunk_budget = max(400, min(DEFAULT_CONTEXT_TOKEN_LIMIT * 2, available - hist_budget))
    return {
        "context_window": context_window,
        "output_budget": out_tokens,
        "system_budget": sys_tokens,
        "entity_budget": ent_tokens,
        "history_budget": hist_budget,
        "chunk_budget": chunk_budget,
    }


def estimate_tokens(text: str) -> int:
    """Conservatively estimates tokens using script-aware character ratios and a safety margin."""
    if not text:
        return 0
    devanagari_count = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    other_count = len(text) - devanagari_count
    # Devanagari subwords average ~1.2 chars/token; Latin/English averages ~3.3 chars/token
    devanagari_tokens = (devanagari_count * 10) // 12
    latin_tokens = (other_count + 3) // 3
    return max(1, devanagari_tokens + latin_tokens)


def calculate_history_token_budget(
    context_window: int = DEFAULT_MAX_CONTEXT_WINDOW,
    system_reserve: int = DEFAULT_SYSTEM_TOKEN_RESERVE,
    context_reserve: int = DEFAULT_CONTEXT_TOKEN_RESERVE,
    output_reserve: int | None = None,
) -> int:
    """Calculates available token budget for history after reserving headroom for system, context, and output."""
    out_reserve = output_reserve if output_reserve is not None else settings.max_output_tokens
    budget = context_window - (system_reserve + context_reserve + out_reserve)
    return max(200, min(budget, DEFAULT_MAX_HISTORY_TOKENS))


def _extract_critical_facts(text: str) -> list[str]:
    """Extracts IDs, dates, monetary figures, percentages, and technical source refs from full message text."""
    found: list[str] = []
    for pat in (_ENTITY_ID_RE, _DATE_RE, _METRIC_RE, _FILE_OR_SOURCE_RE):
        for m in pat.findall(text):
            val = " ".join(str(m).split())
            if val and val not in found:
                found.append(val)
    return found


def strip_formatting_directives_from_query(query: str) -> tuple[str, list[str]]:
    """Separates standalone style/language directives from the substantive ERP search query."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return query, []

    clauses = [c.strip() for c in re.split(r"(?<=[.!?।])\s+|\n+", cleaned) if c.strip()]
    if len(clauses) == 1:
        comma_split = re.match(
            r"^([^,:]{6,120}?\b(?:dena|karna|rakhna|rakho|only|points?|bullets?|hinglish|hindi|english)\b)\s*[,:]\s+(.+)$",
            clauses[0],
            flags=re.IGNORECASE,
        )
        if comma_split:
            clauses = [comma_split.group(1).strip(), comma_split.group(2).strip()]

    if len(clauses) <= 1:
        low = cleaned.lower()
        is_pure_dir = any(h in low for h in _META_DIRECTIVE_HINTS) and not (
            set(re.findall(r"[a-z0-9]+", low)) & _ERP_SUBSTANTIVE_HINTS
        )
        return cleaned, ([cleaned[:140]] if is_pure_dir and len(cleaned) <= 220 else [])

    directives: list[str] = []
    substantive: list[str] = []
    for clause in clauses:
        low = clause.lower()
        toks = set(re.findall(r"[a-z0-9]+", low))
        if (
            len(clause) <= 180
            and any(h in low for h in _META_DIRECTIVE_HINTS)
            and not (toks & _ERP_SUBSTANTIVE_HINTS)
        ):
            directives.append(clause[:140])
        else:
            substantive.append(clause)

    if substantive and directives:
        sub_query = " ".join(substantive).strip()
        if len(sub_query.split()) >= 2:
            return sub_query, directives
    return cleaned, directives


def _extract_pinned_instructions(turns: list[dict[str, Any]]) -> list[str]:
    """Preserves explicit user formatting, language, scope, and behavioral directives across turns."""
    pinned: list[str] = []
    for turn in turns:
        if str(turn.get("role", "")).lower() != "user":
            continue
        content = " ".join(str(turn.get("content", "")).split())
        if not content:
            continue
        _clean_q, directives = strip_formatting_directives_from_query(content)
        if directives:
            for d in directives:
                if d not in pinned:
                    pinned.append(d)
            continue
        low = content.lower()
        if any(h in low for h in _USER_INSTRUCTION_HINTS) and len(content) <= 220:
            snippet = content[:140].strip()
            if snippet not in pinned:
                pinned.append(snippet)
    return pinned[-4:]


def _summarize_single_turn(turn: dict[str, Any]) -> str:
    """Digests a single historical message preserving core topic plus all critical late-message IDs and metrics."""
    role = str(turn.get("role", "user")).strip() or "user"
    content = str(turn.get("content", "")).strip()
    if not content:
        return ""
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    head = re.sub(r"\s+", " ", lines[0])[:110].strip() if lines else ""
    facts = _extract_critical_facts(content)
    missing_facts = [f for f in facts if f.lower() not in head.lower()][:6]
    if missing_facts:
        return f"{role}: {head} [refs: {', '.join(missing_facts)}]"
    return f"{role}: {head}"


def summarize_older_turns(
    older_turns: list[dict[str, Any]],
    existing_summary: str | None = None,
) -> str:
    """Summarizes older turns cleanly while preserving user instructions, technical details, IDs, dates, and metrics."""
    turn_notes: list[str] = []
    seen_heads: set[str] = set()
    for turn in older_turns:
        entry = _summarize_single_turn(turn)
        if not entry:
            continue
        norm_entry = entry.lower()
        if norm_entry not in seen_heads:
            seen_heads.add(norm_entry)
            turn_notes.append(entry)

    instructions = _extract_pinned_instructions(older_turns)
    all_facts: list[str] = []
    for t in older_turns:
        for f in _extract_critical_facts(str(t.get("content", ""))):
            if f not in all_facts:
                all_facts.append(f)

    prior_text = ""
    if existing_summary and existing_summary.strip():
        cleaned_prior = existing_summary.strip()
        prefix = "Summary of earlier conversation:"
        if cleaned_prior.startswith(prefix):
            cleaned_prior = cleaned_prior[len(prefix):].strip(" []")
        if cleaned_prior:
            prior_text = cleaned_prior

    parts: list[str] = []
    if prior_text:
        parts.append(f"Earlier: {prior_text[:500]}")
    if instructions:
        parts.append(f"User instructions: {' | '.join(instructions)}")
    if turn_notes:
        parts.append("; ".join(turn_notes[-8:]))
    if all_facts:
        joined_notes = " ".join(turn_notes[-8:]).lower()
        extra_facts = [f for f in all_facts if f.lower() not in joined_notes][:12]
        if extra_facts:
            parts.append(f"Key facts/IDs: {', '.join(extra_facts)}")

    combined = " | ".join(p for p in parts if p)
    if len(combined) > MAX_SUMMARY_CHARS:
        combined = combined[: MAX_SUMMARY_CHARS - 3].rstrip() + "..."
    return f"Summary of earlier conversation: [{combined}]"


def budget_conversation_history(
    history: list[dict[str, Any]],
    max_tokens: int | None = None,
    existing_summary: str | None = None,
) -> tuple[list[dict[str, str]], str | None]:
    """Packs recent turns within model-aware token budget and rolls overflow turns into structured summary."""
    if not history:
        return [], existing_summary

    if max_tokens is not None:
        budget = max_tokens
    else:
        dyn = compute_dynamic_token_budgets()
        budget = max(DEFAULT_MAX_HISTORY_TOKENS, dyn["history_budget"])

    recent_turns: list[dict[str, str]] = []
    tokens_used = 0
    split_idx = 0

    # Walk backwards from most recent turn to keep complete recent dialogue intact
    for i in range(len(history) - 1, -1, -1):
        turn = history[i]
        content = str(turn.get("content", ""))
        role = str(turn.get("role", "user"))
        turn_tokens = estimate_tokens(content)

        if tokens_used + turn_tokens > budget and recent_turns:
            split_idx = i + 1
            break
        if not recent_turns and turn_tokens > budget:
            # Clamp single extreme oversized turn safely rather than returning zero recent turns
            max_chars = max(400, budget * 3)
            if len(content) > max_chars:
                content = content[:max_chars].rstrip() + "...[truncated]"
            recent_turns.insert(0, {"role": role, "content": content})
            tokens_used += estimate_tokens(content)
            split_idx = i
            break
        recent_turns.insert(0, {"role": role, "content": content})
        tokens_used += turn_tokens
    else:
        split_idx = 0

    older_turns = history[:split_idx]
    if not older_turns:
        return recent_turns, existing_summary

    summary = summarize_older_turns(older_turns, existing_summary=existing_summary)
    return recent_turns, summary


_BASE64_IMAGE_URI_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]{100,}")


def _sanitize_chunk_for_budget(chunk: Any) -> Any:
    """Strips bulky base64 data URIs from chunk text before token estimation so stray blobs never waste budget."""
    raw_text = str(getattr(chunk, "text", ""))
    if "data:image/" not in raw_text or not _BASE64_IMAGE_URI_RE.search(raw_text):
        return chunk
    cleaned = _BASE64_IMAGE_URI_RE.sub("[embedded-image-omitted]", raw_text)
    if cleaned == raw_text:
        return chunk
    try:
        from dataclasses import is_dataclass, replace  # noqa: PLC0415

        if is_dataclass(chunk) and not isinstance(chunk, type):
            return replace(chunk, text=cleaned)
    except Exception:
        pass
    model_copy = getattr(chunk, "model_copy", None)
    if callable(model_copy):
        return model_copy(update={"text": cleaned})
    return chunk


def fit_chunks_to_token_budget(
    chunks: list[Any],  # list[RetrievedChunk] without circular import
    max_context_tokens: int | None = None,
    system_reserve: int = 900,
    output_reserve: int | None = None,
) -> tuple[list[Any], dict[str, int | bool]]:
    """Packs retrieved chunks within model-aware dynamic token budget and appends notice if truncated."""
    dyn = compute_dynamic_token_budgets()
    cap = max_context_tokens if max_context_tokens is not None else max(DEFAULT_CONTEXT_TOKEN_LIMIT, dyn["chunk_budget"])
    if not chunks:
        return [], {"estimated_tokens": 0, "budget_tokens": cap, "omitted_chunks": 0, "truncated": False}

    if max_context_tokens is None:
        # dyn["chunk_budget"] is already net of system, entity, history, and output reserves.
        effective_budget = max(800, dyn["chunk_budget"])
    else:
        out_res = output_reserve if output_reserve is not None else dyn["output_budget"]
        effective_budget = max(800, cap - min(system_reserve + out_res, max(800, cap // 2)))

    packed: list[Any] = []
    omitted_sources: list[str] = []
    used_tokens = 0
    for raw_chunk in chunks:
        chunk = _sanitize_chunk_for_budget(raw_chunk)
        c_tokens = estimate_tokens(getattr(chunk, "text", ""))
        if used_tokens + c_tokens <= effective_budget or not packed:
            packed.append(chunk)
            used_tokens += c_tokens
        else:
            src = str(getattr(chunk, "source", "unknown"))
            if src not in omitted_sources:
                omitted_sources.append(src)

    truncated = bool(omitted_sources)
    if truncated and packed:
        first = packed[0]
        from app.rag.retriever import RetrievedChunk  # noqa: PLC0415

        packed.append(
            RetrievedChunk(
                text=(
                    f"[Token Budget Notice: {len(chunks) - len(packed)} additional context sections "
                    f"from {', '.join(omitted_sources)} exceeded single-turn LLM context budget. "
                    "Inform the user honestly that partial records are shown and suggest paginated batches ('Next') or CSV/JSON export.]"
                ),
                source=str(getattr(first, "source", "system")),
                department=str(getattr(first, "department", "general")),
                access_level=str(getattr(first, "access_level", "employee")),
                score=0.95,
                chunk_index=9999,
            )
        )
    metrics: dict[str, int | bool] = {
        "estimated_tokens": used_tokens,
        "budget_tokens": effective_budget,
        "omitted_chunks": max(0, len(chunks) - (len(packed) - (1 if truncated else 0))),
        "truncated": truncated,
    }
    return packed, metrics
