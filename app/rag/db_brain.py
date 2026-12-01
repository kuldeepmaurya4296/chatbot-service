"""Universal runtime MongoDB schema, enum, prefix, alias, and entity blueprint learner."""
from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from bson import ObjectId
from pymongo.database import Database

from app.config import settings
from app.rag.mongo_catalog import (
    APPROVED_COLLECTIONS,
    SENSITIVE_EXCLUDED_COLLECTIONS,
    SYSTEM_EXCLUDED_COLLECTIONS,
    classify_collection_spec,
    get_effective_approved_collections,
)
from app.rag.mongo_serializer import is_sensitive_field

_logger = logging.getLogger("chatbot.rag.db_brain")
_BRAIN_TTL_SECONDS: float = 300.0
_BRAIN_CACHE: dict[str, "DbBrain"] = {}
_BRAIN_DIR = Path("data")

# Common root vocabulary for segmenting unseparated lowercase Mongoose collection names dynamically.
_COMPOUND_ROOT_WORDS: tuple[str, ...] = (
    "performance", "subscription", "attribution", "application", "deliverable",
    "membership", "testimonial", "announcement", "configuration", "assignment",
    "correction", "definition", "department", "permission", "settlement",
    "attendance", "completion", "onboarding", "integration", "campaign",
    "document", "approval", "snapshot", "category", "inventory", "customer",
    "template", "employee", "feedback", "capacity", "resource", "platform",
    "pipeline", "schedule", "milestone", "flexsell", "profile", "balance",
    "company", "companies", "account", "invoice", "product", "payment",
    "pricing", "setting", "service", "catalog", "version", "support",
    "holiday", "contract", "feature", "coupons", "coupon", "records", "record",
    "requests", "request", "events", "event", "metric", "metrics", "library",
    "libraries", "reports", "report", "target", "targets", "period", "periods",
    "signoff", "signoffs", "client", "clients", "vendor", "order", "orders",
    "survey", "surveys", "ticket", "tickets", "status", "audit", "email",
    "team", "teams", "role", "roles", "user", "users", "task", "tasks",
    "lead", "leads", "note", "notes", "blog", "blogs", "post", "posts",
    "page", "pages", "plan", "plans", "type", "types", "hsn", "hsns",
    "job", "jobs", "kpi", "org", "leave", "leaves", "update", "updates",
    "member", "members", "config", "configs", "relation", "relations",
    "bill", "bills", "tax", "score", "scores", "web", "faq", "faqs", "nps",
)
_ROOT_WORD_SET: frozenset[str] = frozenset(
    word
    for base in _COMPOUND_ROOT_WORDS
    for word in (base, f"{base}s" if not base.endswith("s") else base)
)

# Fields likely to carry meaningful categorical values rather than free-text PII
_ENUM_FIELD_HINTS: re.Pattern[str] = re.compile(
    r"(?:status|state|stage|plan|category|type|priority|marketplace|department|direction|"
    r"role|periodType|dataStatus|industryProfile|tier|currency|mode|source|channel|scopeType)$",
    re.IGNORECASE,
)
_CODE_FIELD_HINTS: re.Pattern[str] = re.compile(
    r"(?:^(?:code|taskId|invoiceNumber|contractNumber|targetCode|employeeId|leadCode|ticketCode|"
    r"orderId|orderNumber|attrCode|metricKey|serviceKey|slug|hsnCode)$|(?:Code|Number|Id)$)",
    re.IGNORECASE,
)
_CODE_VALUE_RE: re.Pattern[str] = re.compile(
    r"^(?:([A-Z]{2,10}(?:[-_/][A-Z0-9]{1,6})?-)([A-Z0-9-]{2,14})|([A-Z]{4,8}\d{2,4}[A-Z]{1,4}\d{2,6}))$"
)
_EMAIL_LIKE_RE: re.Pattern[str] = re.compile(r"@|\+?\d{9,}")


@dataclass(frozen=True)
class CollectionSummary:
    """Compact learned schema summary for one MongoDB collection."""

    name: str
    access_level: str
    department: str
    count: int
    title_field: str
    fields: tuple[str, ...] = ()
    enums: dict[str, tuple[str, ...]] = field(default_factory=dict)
    date_fields: tuple[str, ...] = ()
    ref_fields: dict[str, str] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class DbBrain:
    """Complete dynamic database schema, alias, prefix, and entity blueprint."""

    db_name: str
    built_at: float = 0.0
    collections: dict[str, CollectionSummary] = field(default_factory=dict)
    alias_to_collection: tuple[tuple[str, str], ...] = ()
    code_prefixes: dict[str, str] = field(default_factory=dict)
    team_names: tuple[str, ...] = ()
    department_names: tuple[str, ...] = ()
    relationships: tuple[tuple[str, str, str, str], ...] = ()


def invalidate_db_brain() -> None:
    """Clears in-memory DbBrain cache cleanly."""
    _BRAIN_CACHE.clear()


def _brain_disk_path(db_name: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (db_name or "default").strip()) or "default"
    return _BRAIN_DIR / f"db_brain_{safe}.json"


def _segment_glued_words(token: str) -> list[str]:
    """Splits camelCase, snake_case, or glued Mongoose names into readable lowercase words."""
    if not token:
        return []
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", token.replace("_", " ").replace("-", " "))
    out: list[str] = []
    for raw in spaced.lower().split():
        if raw in _ROOT_WORD_SET or len(raw) <= 5:
            out.append(raw)
            continue
        # Dynamic DP word-break over known domain roots + fallback tail chunks
        n = len(raw)
        dp: list[list[str] | None] = [None] * (n + 1)
        dp[0] = []
        for i in range(n):
            if dp[i] is None:
                continue
            for j in range(min(n, i + 16), i + 2, -1):
                sub = raw[i:j]
                if sub in _ROOT_WORD_SET:
                    cand = dp[i] + [sub]
                    if dp[j] is None or len(cand) < len(dp[j]):  # type: ignore[arg-type]
                        dp[j] = cand
        if dp[n] is not None:
            out.extend(dp[n])  # type: ignore[arg-type]
        else:
            # Partial prefix or suffix split fallback (e.g. "patientfeedbacks", "shopifyorders")
            best_split: list[str] | None = None
            for k in range(n - 3, 2, -1):
                if raw[:k] in _ROOT_WORD_SET:
                    best_split = [raw[:k], raw[k:]]
                    break
                if raw[k:] in _ROOT_WORD_SET and len(raw[:k]) >= 3:
                    best_split = [raw[:k], raw[k:]]
                    break
            out.extend(best_split or [raw])
    return [w for w in out if w]


def generate_collection_aliases(col_name: str) -> tuple[str, ...]:
    """Generates exact, spaced, and singular/plural lookup phrases for any collection name."""
    low = (col_name or "").strip().lower()
    if not low:
        return ()
    words = _segment_glued_words(col_name)
    aliases: list[str] = [low]
    if words:
        phrase = " ".join(words)
        if phrase not in aliases:
            aliases.append(phrase)
        last = words[-1]
        if last.endswith("ies") and len(last) > 4:
            sing = " ".join([*words[:-1], last[:-3] + "y"])
            if sing not in aliases and len(sing) >= 5:
                aliases.append(sing)
        elif last.endswith("s") and not last.endswith("ss") and len(last) > 4:
            sing = " ".join([*words[:-1], last[:-1]])
            if sing not in aliases and len(sing) >= 5:
                aliases.append(sing)
    return tuple(aliases)


def _infer_ref_target(field_path: str, sample_vals: list[Any], known_cols: set[str]) -> str | None:
    """Infers referenced target collection cleanly for standard and unseen custom schemas."""
    from app.rag.schema_discovery import _infer_target_collection  # noqa: PLC0415

    hit = _infer_target_collection(field_path, sample_vals)
    if hit and hit in known_cols:
        return hit
    leaf = field_path.split(".")[-1]
    if not any(isinstance(v, ObjectId) for v in sample_vals):
        return None
    if leaf.lower() in ("by", "assignedby", "createdby", "updatedby", "deletedby") and "users" in known_cols:
        return "users"
    if leaf.lower().endswith("id") and len(leaf) > 2:
        stem = leaf[:-2].lower()
        for cand in (f"{stem}s", f"{stem}es", stem[:-1] + "ies" if stem.endswith("y") else "", stem):
            if cand and cand in known_cols:
                return cand
        # Suffix match compound FK names (e.g. fakhriUserId -> users, primaryAccountId -> clientaccounts)
        for col in sorted(known_cols, key=len):
            col_l = col.lower()
            c_stem = col_l[:-1] if col_l.endswith("s") and not col_l.endswith("ss") else col_l
            if len(c_stem) >= 4 and stem.endswith(c_stem):
                return col
        words = _segment_glued_words(leaf[:-2])
        tail = words[-1] if words else stem
        if len(tail) >= 4:
            tail_hit = _infer_target_collection(f"{tail}Id", sample_vals)
            if tail_hit and tail_hit in known_cols:
                return tail_hit
            for col in sorted(known_cols, key=len):
                col_l = col.lower()
                c_stem = col_l[:-1] if col_l.endswith("s") and not col_l.endswith("ss") else col_l
                if c_stem == tail or (len(tail) >= 5 and c_stem.endswith(tail)):
                    return col
        if any(tok in stem for tok in ("user", "member", "staff", "emp", "owner", "assignee", "manager", "author", "decider")) and "users" in known_cols:
            return "users"
    return hit


def _extract_code_prefix(col_name: str, field_name: str, val: str, prefixes: dict[str, str]) -> None:
    """Learns deterministic business code prefixes (EMP-, TSK-, CMEG26-27-, FSW-, etc.)."""
    s = val.strip()
    if not s or len(s) > 28 or " " in s or _EMAIL_LIKE_RE.search(s):
        return
    # Do not treat pure numeric IDs or UUIDs/ObjectIds as prefix patterns
    if re.fullmatch(r"[0-9a-f]{24}", s, re.IGNORECASE) or s.isdigit():
        return
    # Pattern 1: PREFIX-DIGITS (e.g. EMP-1021, FSW-0189, CMEG26-27-2153, TCK-2026-001)
    m_dash = re.match(r"^([A-Z]{2,8}(?:\d{2,4})?-[A-Z0-9-]*-|[A-Z]{2,8}-)\d{2,}$", s)
    if m_dash:
        pfx = m_dash.group(1).upper()
        # Normalize year-segmented series like TCK-2026- -> TCK-
        m_yr = re.match(r"^([A-Z]{2,8}-)\d{4}-$", pfx)
        if m_yr:
            pfx = m_yr.group(1)
        prefixes.setdefault(pfx, col_name)
        return
    # Pattern 2: Compact invoice/order codes like FISIPL2526IN...
    if _CODE_FIELD_HINTS.search(field_name):
        m_compact = re.match(r"^([A-Z]{4,8})\d{4,}[A-Z0-9]*$", s)
        if m_compact:
            prefixes.setdefault(m_compact.group(1).upper(), col_name)


def _sample_collection(
    db: Any,
    col_name: str,
    access_level: str,
    department: str,
    title_field: str,
    known_cols: set[str],
    code_prefixes: dict[str, str],
) -> CollectionSummary:
    """Profiles one MongoDB collection safely in a single bounded read."""
    col = db[col_name]
    try:
        try:
            count = int(col.count_documents({}, maxTimeMS=2000))
        except TypeError:
            count = len(list(col.find({})))
    except Exception:
        count = 0

    docs: list[dict[str, Any]] = []
    if count > 0:
        try:
            cur = col.find({})
            if hasattr(cur, "max_time_ms"):
                cur = cur.max_time_ms(2000)
            if hasattr(cur, "limit"):
                cur = cur.limit(40)
            for idx, doc in enumerate(cur):
                if idx >= 40:
                    break
                if isinstance(doc, dict):
                    docs.append(doc)
        except Exception:
            docs = []

    fields_set: set[str] = set()
    date_fields: set[str] = set()
    ref_samples: dict[str, list[Any]] = {}
    enum_counters: dict[str, Counter[str]] = {}

    for doc in docs:
        for k, v in doc.items():
            if k == "__v" or is_sensitive_field(k):
                continue
            fields_set.add(k)
            if isinstance(v, datetime):
                date_fields.add(k)
            elif isinstance(v, ObjectId) or (isinstance(v, list) and any(isinstance(x, ObjectId) for x in v[:3])):
                ref_samples.setdefault(k, []).extend(v[:3] if isinstance(v, list) else [v])
            elif isinstance(v, str):
                sv = v.strip()
                if sv and _CODE_FIELD_HINTS.search(k):
                    _extract_code_prefix(col_name, k, sv, code_prefixes)
                if sv and len(sv) <= 45 and not _EMAIL_LIKE_RE.search(sv) and _ENUM_FIELD_HINTS.search(k):
                    enum_counters.setdefault(k, Counter())[sv] += 1
            elif isinstance(v, dict):
                for sk, sv in v.items():
                    if is_sensitive_field(sk):
                        continue
                    path = f"{k}.{sk}"
                    fields_set.add(path)
                    if isinstance(sv, datetime):
                        date_fields.add(path)
                    elif isinstance(sv, ObjectId):
                        ref_samples.setdefault(path, []).append(sv)
                    elif isinstance(sv, str) and sv.strip() and len(sv.strip()) <= 45 and not _EMAIL_LIKE_RE.search(sv) and _ENUM_FIELD_HINTS.search(path):
                        enum_counters.setdefault(path, Counter())[sv.strip()] += 1

    enums: dict[str, tuple[str, ...]] = {}
    for field_name, cnt in enum_counters.items():
        if 1 <= len(cnt) <= 18:
            enums[field_name] = tuple(val for val, _ in cnt.most_common(12))

    ref_fields: dict[str, str] = {}
    for field_name, vals in ref_samples.items():
        tgt = _infer_ref_target(field_name, vals, known_cols)
        if tgt:
            ref_fields[field_name] = tgt

    return CollectionSummary(
        name=col_name,
        access_level=access_level,
        department=department,
        count=count,
        title_field=title_field,
        fields=tuple(sorted(fields_set)[:36]),
        enums=enums,
        date_fields=tuple(sorted(date_fields)),
        ref_fields=ref_fields,
        aliases=generate_collection_aliases(col_name),
    )


def learn_db_brain(
    db: Database[dict[str, Any]] | None = None,
    *,
    force_refresh: bool = False,
    save_to_disk: bool = False,
) -> DbBrain | None:
    """Learns complete schema, aliases, enums, prefixes, and entity names for active MongoDB."""
    db_name = str(getattr(db, "name", "") or settings.mongodb_db_name or "default")
    now = time.monotonic()
    cached = _BRAIN_CACHE.get(db_name) or (None if force_refresh else get_cached_brain(db_name))
    if not force_refresh and cached is not None and (cached.built_at == 0.0 or (now - cached.built_at) < _BRAIN_TTL_SECONDS):
        return cached

    active_db = db
    if active_db is None:
        from app.rag.entity_lookup import _get_read_db  # noqa: PLC0415

        active_db = _get_read_db()
    if active_db is None:
        return cached
    if not force_refresh and getattr(settings, "llm_provider", "").lower() == "mock" and hasattr(active_db, "client"):
        return cached

    try:
        # Fail fast once if MongoDB cannot list collections instead of retrying 70+ collections on offline timeout
        active_db.list_collection_names()
        effective_specs = get_effective_approved_collections(active_db)
    except Exception as exc:
        _logger.debug("DbBrain collection discovery failed (%s)", type(exc).__name__)
        return cached

    known_cols = set(effective_specs.keys())
    col_summaries: dict[str, CollectionSummary] = {}
    code_prefixes: dict[str, str] = {}

    for col_name in sorted(known_cols):
        if col_name in SENSITIVE_EXCLUDED_COLLECTIONS or col_name in SYSTEM_EXCLUDED_COLLECTIONS:
            continue
        spec = effective_specs.get(col_name) or APPROVED_COLLECTIONS.get(col_name) or classify_collection_spec(col_name)
        if spec is None:
            continue
        col_summaries[col_name] = _sample_collection(
            active_db,
            col_name,
            spec.access_level,
            spec.department,
            spec.title_field,
            known_cols,
            code_prefixes,
        )

    alias_pairs: list[tuple[str, str]] = []
    seen_alias: set[str] = set()
    for col_name, summary in col_summaries.items():
        for al in summary.aliases:
            if al not in seen_alias:
                seen_alias.add(al)
                alias_pairs.append((al, col_name))
    alias_pairs.sort(key=lambda pair: (-len(pair[0]), pair[0]))

    team_names: list[str] = []
    if "teams" in col_summaries and col_summaries["teams"].count > 0:
        try:
            for doc in active_db["teams"].find({}, {"name": 1, "code": 1}).limit(50):
                for k in ("name", "code"):
                    v = str(doc.get(k) or "").strip()
                    if v and len(v) >= 3 and v.lower() not in {t.lower() for t in team_names}:
                        team_names.append(v)
        except Exception:
            pass

    dept_names: list[str] = []
    if "departments" in col_summaries and col_summaries["departments"].count > 0:
        try:
            for doc in active_db["departments"].find({}, {"name": 1, "code": 1}).limit(50):
                for k in ("name", "code"):
                    v = str(doc.get(k) or "").strip()
                    if v and len(v) >= 2 and v.lower() not in {d.lower() for d in dept_names}:
                        dept_names.append(v)
        except Exception:
            pass

    rels: list[tuple[str, str, str, str]] = []
    seen_rels: set[tuple[str, str, str, str]] = set()
    try:
        from app.rag.schema_discovery import CONFIGURED_RELATIONSHIPS  # noqa: PLC0415

        for edge in CONFIGURED_RELATIONSHIPS:
            if edge.source in known_cols and edge.target in known_cols:
                tup = (edge.source, edge.source_field, edge.target, edge.target_field)
                if tup not in seen_rels:
                    seen_rels.add(tup)
                    rels.append(tup)
    except Exception:
        pass
    for col_name, summary in col_summaries.items():
        for src_f, tgt_c in summary.ref_fields.items():
            tup = (col_name, src_f, tgt_c, "_id")
            if tup not in seen_rels:
                seen_rels.add(tup)
                rels.append(tup)

    brain = DbBrain(
        db_name=db_name,
        built_at=now,
        collections=col_summaries,
        alias_to_collection=tuple(alias_pairs),
        code_prefixes=code_prefixes,
        team_names=tuple(team_names),
        department_names=tuple(dept_names),
        relationships=tuple(rels),
    )
    _BRAIN_CACHE[db_name] = brain

    if save_to_disk:
        try:
            _save_brain_disk(brain)
        except Exception as exc:
            _logger.debug("DbBrain save skipped (%s)", type(exc).__name__)
    return brain


def _save_brain_disk(brain: DbBrain) -> None:
    path = _brain_disk_path(brain.db_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "db_name": brain.db_name,
        "collections": {k: asdict(v) for k, v in brain.collections.items()},
        "code_prefixes": brain.code_prefixes,
        "team_names": list(brain.team_names),
        "department_names": list(brain.department_names),
        "relationships": [list(r) for r in brain.relationships],
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def get_cached_brain(db_name: str | None = None) -> DbBrain | None:
    """Returns in-memory or disk-cached DbBrain without opening a MongoDB socket."""
    key = (db_name or settings.mongodb_db_name or "default").strip() or "default"
    cached = _BRAIN_CACHE.get(key)
    if cached is not None:
        return cached
    path = _brain_disk_path(key)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cols: dict[str, CollectionSummary] = {}
        alias_pairs: list[tuple[str, str]] = []
        seen_alias: set[str] = set()
        for cname, cdict in (raw.get("collections") or {}).items():
            if not isinstance(cdict, dict):
                continue
            cs = CollectionSummary(
                name=str(cdict.get("name") or cname),
                access_level=str(cdict.get("access_level") or "employee"),
                department=str(cdict.get("department") or "general"),
                count=int(cdict.get("count") or 0),
                title_field=str(cdict.get("title_field") or "title"),
                fields=tuple(cdict.get("fields") or ()),
                enums={str(k): tuple(v) for k, v in (cdict.get("enums") or {}).items()},
                date_fields=tuple(cdict.get("date_fields") or ()),
                ref_fields=dict(cdict.get("ref_fields") or {}),
                aliases=tuple(cdict.get("aliases") or ()),
            )
            cols[cname] = cs
            for al in cs.aliases:
                if al not in seen_alias:
                    seen_alias.add(al)
                    alias_pairs.append((al, cname))
        alias_pairs.sort(key=lambda pair: (-len(pair[0]), pair[0]))
        brain = DbBrain(
            db_name=str(raw.get("db_name") or key),
            built_at=0.0,  # Keep TTL expired so learn_db_brain refreshes when live DB is explicitly queried
            collections=cols,
            alias_to_collection=tuple(alias_pairs),
            code_prefixes=dict(raw.get("code_prefixes") or {}),
            team_names=tuple(raw.get("team_names") or ()),
            department_names=tuple(raw.get("department_names") or ()),
            relationships=tuple(tuple(r) for r in (raw.get("relationships") or ())),
        )
        return brain
    except Exception:
        return None


def build_role_schema_prompt(brain: DbBrain, role: str, query: str = "", max_collections: int = 32) -> str:
    """Formats compact, RBAC-safe live schema + enum blueprint for LLM query synthesis."""
    from app.rag.retriever import ROLE_ACCESS  # noqa: PLC0415

    allowed = set(ROLE_ACCESS.get(role.lower().strip(), ("all",)))
    q_low = (query or "").lower()
    q_tokens = set(re.findall(r"[a-z0-9_]+", q_low))

    scored: list[tuple[int, CollectionSummary]] = []
    for col_name, summary in brain.collections.items():
        if summary.access_level not in allowed:
            continue
        score = 0
        if any(al in q_low for al in summary.aliases):
            score += 50
        col_words = set(_segment_glued_words(col_name))
        score += 12 * len(q_tokens & col_words)
        field_tokens = {f.lower().split(".")[-1] for f in summary.fields}
        score += 6 * len(q_tokens & field_tokens)
        for vals in summary.enums.values():
            if any(v.lower() in q_low for v in vals if len(v) >= 3):
                score += 10
        if summary.count > 0:
            score += 2
        scored.append((score, summary))

    scored.sort(key=lambda item: (-item[0], -item[1].count, item[1].name))
    selected = [s for _, s in scored[:max_collections]]

    lines = [f"Database `{brain.db_name}` (Role: `{role}` | Showing {len(selected)} authorized collections):"]
    for s in selected:
        enum_bits = [f"{fn}=[{', '.join(vals[:6])}]" for fn, vals in list(s.enums.items())[:4]]
        ref_bits = [f"{fn}->{tgt}" for fn, tgt in list(s.ref_fields.items())[:4]]
        parts = [f"- **{s.name}** (docs={s.count}, title=`{s.title_field}`): fields=[{', '.join(s.fields[:20])}]"]
        if enum_bits:
            parts.append(f"enums={{{'; '.join(enum_bits)}}}")
        if ref_bits:
            parts.append(f"refs={{{', '.join(ref_bits)}}}")
        lines.append(" | ".join(parts))

    if brain.code_prefixes:
        pfx_str = ", ".join(f"{p}->{c}" for p, c in sorted(brain.code_prefixes.items())[:12])
        lines.append(f"ID Prefixes: {pfx_str}")
    return "\n".join(lines)
