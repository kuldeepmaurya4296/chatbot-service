"""ChatGPT-grade autonomous read-only MongoDB query agent with strict RBAC and tenant isolation."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Any

from bson import ObjectId
from pymongo.database import Database

from app.config import settings
from app.rag.db_brain import CollectionSummary, DbBrain, build_role_schema_prompt, learn_db_brain
from app.rag.entity_pagination import build_tenant_mongo_filter
from app.rag.llm import complete_json_llm, get_active_llm_provider
from app.rag.mongo_catalog import (
    APPROVED_COLLECTIONS,
    SENSITIVE_EXCLUDED_COLLECTIONS,
    SYSTEM_EXCLUDED_COLLECTIONS,
    classify_collection_spec,
)
from app.rag.mongo_serializer import is_sensitive_field, normalize_bson_value, sanitize_document
from app.rag.retriever import ROLE_ACCESS, RetrievedChunk

_logger = logging.getLogger("chatbot.rag.mongo_agent")

_ALLOWED_PIPELINE_STAGES: frozenset[str] = frozenset({
    "$match", "$group", "$sort", "$limit", "$project", "$unwind", "$count",
})
_BLOCKED_MONGO_OPERATORS: frozenset[str] = frozenset({
    "$where", "$function", "$accumulator", "$out", "$merge",
    "$lookup", "$graphlookup", "$unionwith", "$expr",
})
_ISO_DATE_RE: re.Pattern[str] = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
_HEX24_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{24}$", re.IGNORECASE)
_ID_FIELD_HINT_RE: re.Pattern[str] = re.compile(r"(?:^_?id$|^.*id$|^ref\.id$)", re.IGNORECASE)

_AGENT_ANALYTICAL_RE: re.Pattern[str] = re.compile(
    r"\b(?:stage[- ]?wise|plan[- ]?wise|status[- ]?wise|category[- ]?wise|team[- ]?wise|"
    r"department[- ]?wise|distribution|breakdown|compare|comparison|vs\.?|latest|recent|"
    r"top\s+\d+|pending|rejected|reason|reasons|mapped|which\s+team|which\s+employee|"
    r"who\s+owns|kis\s+employee|kiske|kitne|kitni|how\s+many|total\s+count|events|"
    r"attributions|signoffs|contracts|approvals?|applications|hsns?|coupons?|plans?|"
    r"roles?|settings|orgversions|renewals?)\b",
    re.IGNORECASE,
)


def _get_col_spec(col_name: str, brain: DbBrain | None = None) -> tuple[str, str] | None:
    """Returns (department, access_level) for any non-sensitive readable collection."""
    if not col_name or col_name in SENSITIVE_EXCLUDED_COLLECTIONS or col_name in SYSTEM_EXCLUDED_COLLECTIONS:
        return None
    if brain and col_name in brain.collections:
        s = brain.collections[col_name]
        return s.department, s.access_level
    spec = APPROVED_COLLECTIONS.get(col_name) or classify_collection_spec(col_name)
    if spec is None:
        return None
    return spec.department, spec.access_level


def _can_read(col_name: str, role: str, brain: DbBrain | None = None) -> bool:
    """Fail-closed RBAC gatekeeper checking collection sensitivity and role access level."""
    norm_role = (role or "").lower().strip()
    if norm_role not in ROLE_ACCESS:
        return False
    spec = _get_col_spec(col_name, brain)
    if spec is None:
        return False
    return spec[1] in ROLE_ACCESS[norm_role]


def _validate_and_coerce_query_obj(obj: Any, parent_key: str = "") -> Any:
    """Recursively rejects unsafe Mongo operators/sensitive fields and coerces ObjectId/date literals."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if ks.lower() in _BLOCKED_MONGO_OPERATORS:
                raise ValueError(f"Disallowed MongoDB operator: {ks}")
            if not ks.startswith("$") and is_sensitive_field(ks.split(".")[-1]):
                raise ValueError(f"Sensitive field query blocked: {ks}")
            cleaned[ks] = _validate_and_coerce_query_obj(v, ks if not ks.startswith("$") else parent_key)
        return cleaned
    if isinstance(obj, list):
        return [_validate_and_coerce_query_obj(x, parent_key) for x in obj]
    if isinstance(obj, str):
        s = obj.strip()
        if parent_key and _ID_FIELD_HINT_RE.match(parent_key.split(".")[-1]) and _HEX24_RE.match(s):
            return ObjectId(s)
        if _ISO_DATE_RE.match(s):
            try:
                norm = s.replace(" ", "T")
                if len(norm) == 10:
                    norm += "T00:00:00"
                return datetime.fromisoformat(norm.replace("Z", "+00:00")).replace(tzinfo=None)
            except ValueError:
                return obj
    return obj


def _validate_pipeline(pipeline: Any) -> list[dict[str, Any]]:
    """Validates that a MongoDB aggregation pipeline uses strictly read-only safe stages."""
    if not isinstance(pipeline, list) or not pipeline or len(pipeline) > 8:
        raise ValueError("Aggregation pipeline must be a non-empty list of <= 8 stages.")
    safe: list[dict[str, Any]] = []
    for stage in pipeline:
        if not isinstance(stage, dict) or len(stage) != 1:
            raise ValueError("Each pipeline stage must contain exactly one operator.")
        op = next(iter(stage.keys()))
        if op not in _ALLOWED_PIPELINE_STAGES:
            raise ValueError(f"Disallowed pipeline stage: {op}")
        safe_stage = _validate_and_coerce_query_obj(stage)
        if op == "$limit":
            safe_stage["$limit"] = max(1, min(int(safe_stage["$limit"]), 50))
        safe.append(safe_stage)
    if not any("$limit" in st for st in safe):
        safe.append({"$limit": 30})
    return safe


def _hydrate_foreign_refs(
    db: Any,
    docs: list[dict[str, Any]],
    col_summary: CollectionSummary | None,
    role: str,
    brain: DbBrain | None,
    client_id: str | None,
    company_id: str | None,
) -> dict[str, dict[str, Any]]:
    """Batch-resolves referenced ObjectIds (e.g. userId, clientId, accountId) under strict RBAC."""
    if not docs:
        return {}
    ref_map: dict[str, str] = dict(col_summary.ref_fields) if col_summary else {}
    known_cols = set(brain.collections.keys()) if brain else set()
    try:
        from app.rag.db_brain import _infer_ref_target  # noqa: PLC0415
    except Exception:
        _infer_ref_target = None  # type: ignore[assignment]

    target_ids: dict[str, set[ObjectId]] = {}
    for d in docs[:25]:
        for k, v in d.items():
            tgt = ref_map.get(k)
            if tgt is None and _infer_ref_target and isinstance(v, ObjectId):
                tgt = _infer_ref_target(k, [v], known_cols)
            if tgt and isinstance(v, ObjectId):
                target_ids.setdefault(tgt, set()).add(v)
            elif isinstance(v, dict):
                for sk, sv in v.items():
                    path = f"{k}.{sk}"
                    stgt = ref_map.get(path) or (_infer_ref_target(path, [sv], known_cols) if _infer_ref_target and isinstance(sv, ObjectId) else None)
                    if stgt and isinstance(sv, ObjectId):
                        target_ids.setdefault(stgt, set()).add(sv)

    resolved: dict[str, dict[str, Any]] = {}
    for tgt_col, oids in target_ids.items():
        if not oids or not _can_read(tgt_col, role, brain):
            continue
        filt = build_tenant_mongo_filter(
            {"_id": {"$in": list(oids)[:30]}},
            role=role,
            client_id=client_id,
            company_id=company_id,
            collection_name=tgt_col,
        )
        if filt is None:
            continue
        try:
            proj = {"name": 1, "fullName": 1, "title": 1, "email": 1, "employeeId": 1, "code": 1, "taskId": 1, "invoiceNumber": 1, "marketplace": 1, "plan": 1, "stage": 1, "companyName": 1}
            for rdoc in db[tgt_col].find(filt, proj).limit(30):
                clean = sanitize_document(rdoc)
                label = (
                    clean.get("name")
                    or clean.get("fullName")
                    or clean.get("companyName")
                    or clean.get("title")
                    or clean.get("code")
                    or clean.get("invoiceNumber")
                    or clean.get("taskId")
                    or str(rdoc.get("_id"))
                )
                extra = []
                for f in ("employeeId", "code", "email", "marketplace", "plan", "stage"):
                    if clean.get(f):
                        extra.append(f"{f}={clean[f]}")
                resolved[str(rdoc["_id"])] = {"collection": tgt_col, "label": str(label), "meta": ", ".join(extra)}
        except Exception:
            continue
    return resolved


def execute_safe_mongo_tool(
    db: Any,
    call: dict[str, Any],
    *,
    role: str,
    brain: DbBrain | None = None,
    client_id: str | None = None,
    company_id: str | None = None,
) -> dict[str, Any]:
    """Executes one read-only MongoDB query tool call strictly inside RBAC and tenant boundaries."""
    action = str(call.get("action") or "").lower().strip()
    col_name = str(call.get("collection") or "").strip()
    if not _can_read(col_name, role, brain):
        raise PermissionError(f"Access denied or unauthorized collection: {col_name}")

    col = db[col_name]
    col_summary = brain.collections.get(col_name) if brain else None

    if action == "count":
        raw_filter = _validate_and_coerce_query_obj(call.get("filter") or {})
        filt = build_tenant_mongo_filter(raw_filter, role=role, client_id=client_id, company_id=company_id, collection_name=col_name)
        if filt is None:
            raise PermissionError(f"Tenant/role scope denied for collection: {col_name}")
        try:
            total = int(col.count_documents(filt, maxTimeMS=3000))
        except TypeError:
            total = len(list(col.find(filt)))
        return {"action": "count", "collection": col_name, "filter": normalize_bson_value(raw_filter), "total": total}

    if action == "find":
        raw_filter = _validate_and_coerce_query_obj(call.get("filter") or {})
        filt = build_tenant_mongo_filter(raw_filter, role=role, client_id=client_id, company_id=company_id, collection_name=col_name)
        if filt is None:
            raise PermissionError(f"Tenant/role scope denied for collection: {col_name}")
        limit = max(1, min(int(call.get("limit") or 15), 30))
        cur = col.find(filt)
        raw_sort = call.get("sort")
        if isinstance(raw_sort, dict) and raw_sort and hasattr(cur, "sort"):
            sort_pairs = [(str(k), -1 if int(v) < 0 else 1) for k, v in raw_sort.items() if not is_sensitive_field(str(k))]
            if sort_pairs:
                cur = cur.sort(sort_pairs)
        if hasattr(cur, "max_time_ms"):
            cur = cur.max_time_ms(3000)
        if hasattr(cur, "limit"):
            cur = cur.limit(limit)
        docs = [d for idx, d in enumerate(cur) if idx < limit and isinstance(d, dict)]
        refs = _hydrate_foreign_refs(db, docs, col_summary, role, brain, client_id, company_id)
        safe_docs = [normalize_bson_value(sanitize_document(d)) for d in docs]
        try:
            total = int(col.count_documents(filt, maxTimeMS=2500))
        except Exception:
            total = len(safe_docs)
        return {
            "action": "find",
            "collection": col_name,
            "total_matching": total,
            "returned": len(safe_docs),
            "docs": safe_docs,
            "resolved_refs": refs,
        }

    if action == "search_text":
        term = str(call.get("query_text") or "").strip()
        if not term or len(term) > 120:
            return {"action": "search_text", "collection": col_name, "returned": 0, "docs": []}
        rx = {"$regex": re.escape(term), "$options": "i"}
        cand_fields: list[str] = []
        if col_summary:
            skip_fields = set(col_summary.ref_fields.keys()) | set(col_summary.date_fields) | {"_id"}
            prioritized = [col_summary.title_field, *[f for f in col_summary.fields if f not in skip_fields]]
            for f in prioritized:
                if f and f not in cand_fields and not is_sensitive_field(f):
                    cand_fields.append(f)
        for f in ("name", "fullName", "companyName", "title", "code", "email", "taskId", "invoiceNumber", "leadCode", "ticketCode", "slug", "hsnCode", "description", "reason"):
            if f not in cand_fields:
                cand_fields.append(f)
        or_clauses = [{f: rx} for f in cand_fields[:24]]
        filt = build_tenant_mongo_filter({"$or": or_clauses}, role=role, client_id=client_id, company_id=company_id, collection_name=col_name)
        if filt is None:
            raise PermissionError(f"Tenant/role scope denied for collection: {col_name}")
        limit = max(1, min(int(call.get("limit") or 12), 25))
        cur = col.find(filt)
        if hasattr(cur, "max_time_ms"):
            cur = cur.max_time_ms(3000)
        if hasattr(cur, "limit"):
            cur = cur.limit(limit)
        docs = [d for idx, d in enumerate(cur) if idx < limit and isinstance(d, dict)]
        refs = _hydrate_foreign_refs(db, docs, col_summary, role, brain, client_id, company_id)
        safe_docs = [normalize_bson_value(sanitize_document(d)) for d in docs]
        return {
            "action": "search_text",
            "collection": col_name,
            "query_text": term,
            "returned": len(safe_docs),
            "docs": safe_docs,
            "resolved_refs": refs,
        }

    if action == "aggregate":
        pipeline = _validate_pipeline(call.get("pipeline"))
        tenant_guard = build_tenant_mongo_filter({}, role=role, client_id=client_id, company_id=company_id, collection_name=col_name)
        if tenant_guard is None:
            raise PermissionError(f"Tenant/role scope denied for collection: {col_name}")
        if tenant_guard:
            pipeline = [{"$match": tenant_guard}, *pipeline]
        if pipeline[0].get("$match") is None:
            pass
        try:
            rows = list(col.aggregate(pipeline, maxTimeMS=3500))
        except TypeError:
            rows = list(col.aggregate(pipeline))
        safe_rows = [normalize_bson_value(sanitize_document(r) if isinstance(r, dict) else r) for r in rows[:50]]
        return {"action": "aggregate", "collection": col_name, "returned": len(safe_rows), "rows": safe_rows}

    raise ValueError(f"Unsupported MongoDB tool action: {action!r}")


def should_run_dynamic_agent(
    query: str,
    role: str,
    initial_chunks: list[RetrievedChunk],
    brain: DbBrain | None,
    plan_intent: str = "",
) -> bool:
    """Determines whether ChatGPT-style dynamic MongoDB synthesis adds needed live DB accuracy."""
    if get_active_llm_provider() != "gemini" or brain is None:
        return False
    norm_role = (role or "").lower().strip()
    if norm_role not in ROLE_ACCESS or norm_role == "client":
        return False
    if plan_intent == "CLARIFICATION_REQUIRED":
        return False

    q_low = (query or "").lower()
    if any(c.source == "erp:query_planner" for c in initial_chunks):
        return False
    # Skip if full ERP snapshot or single focused 360/KPI already cleanly resolved everything without uncovered needs
    if any(c.text.startswith("# Deterministic ERP Analytics: cross_module_erp_snapshot") for c in initial_chunks):
        return False
    if any(c.source == "mongo:kpiperformancerecords" and ("### Individual KPI" in c.text or "### Team KPI" in c.text) for c in initial_chunks):
        return False
    if not initial_chunks:
        return True

    # Activate when specific collection aliases or dynamic ID prefixes need exact filtering/grouping/joins
    for alias, _col in brain.alias_to_collection:
        if re.search(rf"\b{re.escape(alias)}\b", q_low):
            has_live_matching = any(
                c.source == f"mongo:{_col}" and ("###" in c.text or "Grouped Rows" in c.text or "- Total Stored Documents" in c.text or len(c.text.splitlines()) >= 6)
                for c in initial_chunks
            )
            if not has_live_matching:
                return True

    for pfx in brain.code_prefixes:
        if pfx.lower() in q_low and not any(pfx.lower() in c.text.lower() for c in initial_chunks):
            return True

    # Activate when analytical distributions, comparisons, multi-criteria filtering, or FK lookups are requested
    if _AGENT_ANALYTICAL_RE.search(q_low):
        has_det = any(c.text.startswith("# Deterministic ERP Analytics:") for c in initial_chunks)
        if not has_det:
            return True
        # Also trigger if query asks for a breakdown dimension (e.g. stage-wise, rejections) absent from analytics text
        joined = "\n".join(c.text.lower() for c in initial_chunks)
        for dim in ("stage", "rejection", "rejected", "pending"):
            if dim in q_low and dim not in joined:
                return True

    return False


def _format_tool_result_chunk(result: dict[str, Any], brain: DbBrain | None, chunk_idx: int) -> RetrievedChunk | None:
    """Converts one verified Mongo tool result dictionary into a grounded RetrievedChunk."""
    col = str(result.get("collection") or "unknown")
    spec = _get_col_spec(col, brain)
    if spec is None:
        return None
    dept, access_level = spec
    action = str(result.get("action") or "query")
    lines = [f"# Live Autonomous MongoDB Query (`{action}` on `mongo:{col}`)"]

    if action == "count":
        lines.append(f"- **Matching Total Count**: {result.get('total', 0)}")
        if result.get("filter"):
            lines.append(f"- **Filter**: {json.dumps(result['filter'], ensure_ascii=False)}")
    elif action == "aggregate":
        rows = result.get("rows") or []
        lines.append(f"- **Grouped Rows Returned**: {len(rows)}")
        for r in rows[:35]:
            lines.append(f"- {json.dumps(r, ensure_ascii=False, default=str)}")
    else:
        docs = result.get("docs") or []
        total_m = result.get("total_matching", len(docs))
        lines.append(f"- **Matched Documents**: {total_m} (Showing {len(docs)})")
        for d in docs[:25]:
            compact = json.dumps(d, ensure_ascii=False, default=str)
            lines.append(f"- {compact[:900]}")
        refs = result.get("resolved_refs") or {}
        if refs:
            lines.append("### Resolved Linked References")
            for oid_str, meta in list(refs.items())[:25]:
                m_extra = f" ({meta['meta']})" if meta.get("meta") else ""
                lines.append(f"- `{oid_str}` ➔ **{meta.get('label')}** [`{meta.get('collection')}`]{m_extra}")

    return RetrievedChunk(
        text="\n".join(lines),
        source=f"mongo:{col}",
        department=dept,
        access_level=access_level,
        score=1.0,
        chunk_index=chunk_idx,
    )


def _extract_json_payload(raw: str) -> dict[str, Any]:
    """Parses JSON plan cleanly even if fenced in markdown blocks."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


_TOOL_PLANNER_SYSTEM: str = """You are an autonomous read-only MongoDB query planner inside an enterprise copilot.
Given the RBAC-authorized schema (collections, fields, sample enums, FK references, ID prefixes) and the user question:
Decide 1 to 3 exact read-only MongoDB tool calls to answer the question with 100% precision.

Available actions:
1. {"action": "count", "collection": "<col>", "filter": {...}}
2. {"action": "aggregate", "collection": "<col>", "pipeline": [{"$match": {...}}, {"$group": {"_id": "$field", "count": {"$sum": 1}}}, {"$sort": {"count": -1}}, {"$limit": 25}]}
3. {"action": "find", "collection": "<col>", "filter": {...}, "sort": {"createdAt": -1}, "limit": 10}
4. {"action": "search_text", "collection": "<col>", "query_text": "<short entity or code>", "limit": 10}

Strict Rules:
- Return ONLY JSON: {"tool_calls": [ ... ], "done": false} or {"tool_calls": [], "done": true}.
- Use ONLY collection names and fields present in the provided schema.
- NEVER use $where, $function, $out, $merge, $lookup, or $expr. Only use $match, $group, $sort, $limit, $project, $unwind, $count.
- For distributions / stage-wise / plan-wise / category counts / status breakdowns, ALWAYS use "aggregate" with "$group".
- If searching for a person/company/code/rejection reason where exact casing or field is uncertain, prefer "search_text" or case-insensitive {"$regex": "...", "$options": "i"} in "find".
- For "latest" or "recent N" records, ALWAYS include "sort": {"createdAt": -1} (or appropriate date field) in "find".
"""


def run_dynamic_db_agent(
    query: str,
    *,
    role: str,
    history: list[dict[str, str]] | None = None,
    initial_chunks: list[RetrievedChunk] | None = None,
    client_id: str | None = None,
    company_id: str | None = None,
    db: Database[dict[str, Any]] | None = None,
    brain: DbBrain | None = None,
) -> list[RetrievedChunk]:
    """Executes up to 2 autonomous Gemini read-only MongoDB query rounds to resolve complex/unseen questions."""
    if get_active_llm_provider() != "gemini":
        return []

    active_db = db
    if active_db is None:
        from app.rag.entity_lookup import _get_read_db  # noqa: PLC0415

        active_db = _get_read_db()
    if active_db is None:
        return []

    active_brain = brain or learn_db_brain(active_db)
    if active_brain is None:
        return []

    schema_prompt = build_role_schema_prompt(active_brain, role, query=query)
    hist_ctx = ""
    if history:
        recent = [f"{m.get('role')}: {str(m.get('content') or '')[:220]}" for m in history[-4:]]
        hist_ctx = "Recent Conversation:\n" + "\n".join(recent) + "\n\n"

    existing_sources = sorted({c.source for c in (initial_chunks or [])})
    prompt_user = (
        f"{schema_prompt}\n\n"
        f"{hist_ctx}"
        f"Already retrieved chunk sources: {existing_sources}\n"
        f"<user_question>{query}</user_question>"
    )

    chunks_out: list[RetrievedChunk] = []
    executed_results: list[dict[str, Any]] = []

    for round_idx in range(2):
        raw_plan = complete_json_llm(
            [
                {"role": "system", "content": _TOOL_PLANNER_SYSTEM},
                {"role": "user", "content": prompt_user},
            ],
            max_tokens=700,
            temperature=0.0,
            timeout=12.0,
        )
        plan_obj = _extract_json_payload(raw_plan)
        calls = plan_obj.get("tool_calls") or []
        if not isinstance(calls, list) or not calls:
            break

        round_results: list[dict[str, Any]] = []
        any_empty = False
        for call in calls[:4]:
            if not isinstance(call, dict):
                continue
            try:
                res = execute_safe_mongo_tool(
                    active_db,
                    call,
                    role=role,
                    brain=active_brain,
                    client_id=client_id,
                    company_id=company_id,
                )
                round_results.append(res)
                executed_results.append(res)
                if res.get("action") in ("find", "search_text") and res.get("returned", 0) == 0:
                    any_empty = True
            except Exception as exc:
                _logger.debug("Autonomous Mongo tool skipped (%s): %s", call.get("collection"), exc)
                round_results.append({"error": str(exc), "collection": call.get("collection")})
                any_empty = True

        # Only trigger 1 refinement round if a filter came up empty or errored cleanly
        if round_idx == 0 and any_empty and not any(
            (r.get("returned", 0) > 0 or (r.get("action") == "count" and r.get("total", 0) > 0))
            for r in round_results
        ):
            feedback = json.dumps(round_results, ensure_ascii=False, default=str)[:1600]
            prompt_user += (
                f"\n\nPrevious query attempt returned empty or errored:\n{feedback}\n"
                "Adjust the collection name, use 'search_text', or relax exact filter values using regex / enums from the schema."
            )
            continue
        break

    for idx, res in enumerate(executed_results):
        if "error" in res:
            continue
        ch = _format_tool_result_chunk(res, active_brain, chunk_idx=900 + idx)
        if ch is not None:
            chunks_out.append(ch)
    return chunks_out
