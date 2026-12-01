"""Dynamic MongoDB database profile discovery and centralized cache invalidation."""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from pymongo.database import Database

from app.config import settings

_logger = logging.getLogger("chatbot.rag.db_profile")
_PROFILE_TTL_SECONDS: float = 300.0
_PROFILE_CACHE: dict[str, tuple[float, "DbProfile"]] = {}

_ROLE_DESCS: dict[str, tuple[str, str, str]] = {
    "super-admin": ("#b91c1c", "red", "Full unrestricted access to all collections, configuration, and telemetry."),
    "founder": ("#dc2626", "red", "Full executive access across company knowledge, operations, finance, and HR."),
    "hr": ("#7c3aed", "purple", "Employee records, HR policies, leave balances, and recruitment workflows."),
    "operations": ("#0891b2", "cyan", "Operations workflows, tasks, approvals, KPIs, and client delivery."),
    "it": ("#059669", "green", "IT infrastructure, workspace configuration, system access, and security."),
    "finance": ("#d97706", "amber", "Commercial billing, invoices, pricing plans, and tax compliance."),
    "employee": ("#0284c7", "blue", "General policies, team directory, tasks, and assigned workspaces."),
}


@dataclass(frozen=True)
class DbProfile:
    """Runtime company, schema, contact, and UI metadata discovered from active MongoDB."""

    db_name: str = ""
    company_name: str = "Enterprise Organization"
    brand_name: str = "Enterprise AI"
    monogram: str = "E"
    legal_name: str = ""
    tagline: str = "Enterprise Knowledge Copilot"
    support_email: str = ""
    support_phone: str = ""
    headquarters: str = ""
    email_domain: str = "company.internal"
    allowed_domains: tuple[str, ...] = ()
    departments: tuple[dict[str, str], ...] = ()
    teams: tuple[str, ...] = ()
    counts: dict[str, int] = field(default_factory=dict)
    support_contacts: tuple[dict[str, str], ...] = ()
    quick_entities: tuple[dict[str, str], ...] = ()
    directory_resources: tuple[dict[str, str], ...] = ()
    suggested_searches: tuple[dict[str, Any], ...] = ()
    starter_prompts: tuple[dict[str, Any], ...] = ()
    role_personas: dict[str, dict[str, str]] = field(default_factory=dict)
    code_prefixes: tuple[str, ...] = ()
    is_live_loaded: bool = False


def invalidate_db_profile() -> None:
    """Clears cached runtime database profile so next read inspects current MongoDB."""
    _PROFILE_CACHE.clear()


def _derive_brand_name(company_name: str) -> tuple[str, str]:
    """Derives short display brand name and single-letter monogram from company name."""
    clean = (company_name or "").strip()
    if not clean:
        return "Enterprise AI", "E"
    first_word = re.split(r"\s+", clean)[0]
    brand = f"{first_word} AI" if not first_word.lower().endswith("ai") else first_word
    m = re.search(r"[A-Za-z0-9]", brand)
    monogram = m.group(0).upper() if m else "E"
    return brand, monogram


def _safe_count(db: Any, col: str, filt: dict[str, Any] | None = None) -> int:
    """Counts collection documents safely with bounded timeout and test-mock support."""
    try:
        if col not in db.list_collection_names():
            return 0
        q = filt or {}
        collection = db[col]
        try:
            return int(collection.count_documents(q, maxTimeMS=2000))
        except TypeError:
            return len(list(collection.find(q)))
    except Exception:
        return 0


def _safe_find_list(db: Any, col: str, filt: dict[str, Any], proj: dict[str, int] | None = None, limit: int = 15) -> list[dict[str, Any]]:
    """Fetches a bounded list of documents safely across real and mocked MongoDB handles."""
    try:
        if col not in db.list_collection_names():
            return []
        cur = db[col].find(filt, proj) if proj else db[col].find(filt)
        if hasattr(cur, "max_time_ms"):
            cur = cur.max_time_ms(2000)
        if hasattr(cur, "limit"):
            cur = cur.limit(limit)
        out: list[dict[str, Any]] = []
        for idx, doc in enumerate(cur):
            if idx >= limit:
                break
            if isinstance(doc, dict):
                out.append(doc)
        return out
    except Exception:
        return []


def _extract_company_meta(db: Any, db_name: str) -> dict[str, Any]:
    """Extracts company identity, domains, phones, and headquarters from live DB."""
    comp = None
    for col in ("companies", "company", "platformworkspaces", "settings"):
        docs = _safe_find_list(db, col, {}, limit=1)
        if docs:
            comp = docs[0]
            break

    raw_name = ""
    legal = ""
    tagline = ""
    support_email = ""
    support_phone = ""
    hq = ""
    domains: set[str] = set()

    if isinstance(comp, dict):
        raw_name = str(comp.get("name") or comp.get("companyName") or comp.get("title") or "").strip()
        legal = str(comp.get("legalEntityName") or "").strip()
        tagline = str(comp.get("tagline") or "").strip()
        contact = comp.get("contact") if isinstance(comp.get("contact"), dict) else {}
        addr = contact.get("address") if isinstance(contact.get("address"), dict) else {}
        hq = str(addr.get("full") or addr.get("city") or comp.get("headquarters") or "").strip()
        phone = contact.get("phone") if isinstance(contact.get("phone"), dict) else {}
        support_phone = str(phone.get("primary") or comp.get("phone") or "").strip()
        email_obj = contact.get("email") if isinstance(contact.get("email"), dict) else {}
        support_email = str(email_obj.get("info") or email_obj.get("support") or comp.get("email") or "").strip()
        website = str(comp.get("website") or "").strip()
        for url_or_email in (website, support_email, str(email_obj.get("support") or "")):
            m = re.search(r"(?:@|https?://(?:www\.)?)([A-Za-z0-9.-]+\.[A-Za-z]{2,})", url_or_email)
            if m:
                domains.add(m.group(1).lower())

    if not raw_name:
        clean_db = re.sub(r"[_\d.]+", " ", db_name).strip()
        raw_name = f"{clean_db.title()} ERP" if clean_db else "Enterprise ERP"

    # Also infer staff email domain from users collection
    for u in _safe_find_list(db, "users", {"role": {"$ne": "client"}}, {"email": 1}, limit=10):
        em = str(u.get("email") or "").strip()
        if "@" in em:
            dom = em.split("@", 1)[1].lower()
            if "." in dom:
                domains.add(dom)
                break

    email_domain = next(iter(sorted(domains)), f"{re.sub(r'[^a-z0-9]', '', raw_name.lower()) or 'company'}.internal")
    return {
        "company_name": raw_name,
        "legal_name": legal,
        "tagline": tagline or raw_name,
        "support_email": support_email,
        "support_phone": support_phone,
        "headquarters": hq,
        "email_domain": email_domain,
        "allowed_domains": tuple(sorted(domains)),
    }


def _discover_support_and_personas(db: Any) -> tuple[tuple[dict[str, str], ...], dict[str, dict[str, str]]]:
    """Discovers role personas and key support contacts from active DB users."""
    staff = _safe_find_list(
        db,
        "users",
        {"role": {"$ne": "client"}},
        {"name": 1, "role": 1, "designation": 1, "adminRole": 1, "department": 1, "email": 1},
        limit=100,
    )
    personas: dict[str, dict[str, str]] = {}
    contacts: list[dict[str, str]] = []
    seen_roles: set[str] = set()

    role_aliases = {
        "super-admin": ("super-admin", "superadmin"),
        "founder": ("founder", "owner"),
        "hr": ("hr",),
        "operations": ("operations", "ops", "admin"),
        "it": ("it", "dev"),
        "finance": ("finance", "accounts"),
        "employee": ("employee", "staff", "user"),
    }

    for target_role, aliases in role_aliases.items():
        match = None
        for u in staff:
            r_low = str(u.get("role") or "").lower()
            d_low = str(u.get("designation") or u.get("adminRole") or "").lower()
            dept_low = str(u.get("department") or "").lower()
            if r_low in aliases or any(a in d_low or a in dept_low for a in aliases if len(a) >= 2):
                match = u
                break
        color, badge, desc = _ROLE_DESCS[target_role]
        if match:
            name = str(match.get("name") or target_role.title()).strip()
            desig = str(match.get("designation") or match.get("adminRole") or target_role.replace("-", " ").title()).strip()
            personas[target_role] = {
                "title": f"{desig} ({name})",
                "name": name,
                "color": color,
                "desc": desc,
                "badgeVariant": badge,
            }
            if target_role in ("hr", "operations", "it", "super-admin", "founder") and target_role not in seen_roles:
                seen_roles.add(target_role)
                contacts.append({"category": target_role.replace("-", " ").title(), "contact": f"{name} ({desig})"})
        else:
            label = target_role.replace("-", " ").title()
            personas[target_role] = {
                "title": label,
                "name": f"{label} User",
                "color": color,
                "desc": desc,
                "badgeVariant": badge,
            }

    return tuple(contacts[:5]), personas


def _discover_quick_items(db: Any, cols: set[str]) -> tuple[
    tuple[dict[str, str], ...],
    tuple[dict[str, str], ...],
    tuple[dict[str, Any], ...],
    tuple[dict[str, Any], ...],
    tuple[str, ...],
]:
    """Discovers sample entity chips, directory tabs, starter queries, and code prefixes from active DB."""
    quick_entities: list[dict[str, str]] = []
    prefixes: set[str] = {"EMP-", "TSK-", "LEAD-", "TCK-"}

    # Sample staff member
    staff = _safe_find_list(db, "users", {"role": {"$ne": "client"}}, {"name": 1, "employeeId": 1}, limit=3)
    for u in staff[:1]:
        if u.get("name"):
            quick_entities.append({"label": f"{u['name']} (Staff)", "query": str(u["name"])})
        eid = str(u.get("employeeId") or "")
        m = re.match(r"^([A-Z]{2,8}-)\d+", eid)
        if m:
            prefixes.add(m.group(1))

    # Sample task or primary operational ticket
    for t_col in ("tasks", "tickets", "projects"):
        if t_col in cols:
            t_docs = _safe_find_list(db, t_col, {}, {"taskId": 1, "code": 1, "title": 1, "name": 1}, limit=3)
            for td in t_docs[:1]:
                code = str(td.get("taskId") or td.get("code") or td.get("title") or td.get("name") or "").strip()
                if code:
                    quick_entities.append({"label": f"{code} ({t_col[:-1].title()})", "query": code})
                m = re.match(r"^([A-Z]{2,8}-)\d+", code)
                if m:
                    prefixes.add(m.group(1))
            break

    # Sample department
    if "departments" in cols:
        depts = _safe_find_list(db, "departments", {}, {"name": 1, "code": 1}, limit=2)
        for d in depts[:1]:
            code = str(d.get("code") or d.get("name") or "").strip()
            if code:
                quick_entities.append({"label": f"{d.get('name', code)} Dept", "query": code})

    # Sample client / invoice prefix
    for c_col in ("clientcompanies", "clients", "customers"):
        if c_col in cols:
            cdocs = _safe_find_list(db, c_col, {}, {"name": 1, "companyName": 1}, limit=2)
            for cd in cdocs[:1]:
                cname = str(cd.get("name") or cd.get("companyName") or "").strip()
                if cname:
                    quick_entities.append({"label": f"{cname[:28]} (Client)", "query": cname})
            break

    if "invoices" in cols:
        for inv in _safe_find_list(db, "invoices", {}, {"invoiceNumber": 1}, limit=3):
            inum = str(inv.get("invoiceNumber") or "")
            m = re.match(r"^([A-Z]{3,10}[A-Z0-9-]*)", inum)
            if m and len(m.group(1)) >= 4:
                prefixes.add(m.group(1)[:6])

    # Directory resources actually available in this DB
    candidate_dirs = [
        ("clients", "users", "Clients"),
        ("employees", "users", "Employees"),
        ("clientaccounts", "clientaccounts", "Client Accounts"),
        ("tasks", "tasks", "Tasks"),
        ("leads", "leads", "Leads"),
        ("invoices", "invoices", "Invoices"),
    ]
    dir_resources = [
        {"id": rid, "label": label}
        for rid, req_col, label in candidate_dirs
        if req_col in cols
    ]
    # Add up to 4 newly discovered collections if standard directory is small
    known_dir_cols = {c for _, c, _ in candidate_dirs}
    if len(dir_resources) < 6:
        from app.rag.mongo_catalog import SENSITIVE_EXCLUDED_COLLECTIONS, SYSTEM_EXCLUDED_COLLECTIONS  # noqa: PLC0415

        for c in sorted(cols - known_dir_cols):
            if c in SENSITIVE_EXCLUDED_COLLECTIONS or c in SYSTEM_EXCLUDED_COLLECTIONS or c.startswith("system."):
                continue
            dir_resources.append({"id": c, "label": c.replace("_", " ").title()})
            if len(dir_resources) >= 8:
                break

    # Dynamic search topics & starter prompts
    suggested: list[dict[str, Any]] = []
    if "users" in cols or "reportingrelations" in cols:
        suggested.append({"tag": "HR", "query": "Organization reporting hierarchy and active teams batao", "allowedRoles": ["super-admin", "founder", "hr", "operations"]})
    if "tasks" in cols:
        suggested.append({"tag": "Operations", "query": "Pending operational tasks aur priority summary batao", "allowedRoles": ["super-admin", "founder", "operations", "hr"]})
    if "clientaccounts" in cols or "clientcompanies" in cols:
        suggested.append({"tag": "Clients", "query": "Active client companies aur unke accounts dikhao", "allowedRoles": ["super-admin", "founder", "operations", "finance"]})
    if "invoices" in cols:
        suggested.append({"tag": "Invoices", "query": "Pending or unpaid invoices summary dikhao", "allowedRoles": ["super-admin", "founder", "finance"]})
    if "leavebalances" in cols:
        suggested.append({"tag": "Policies", "query": "Company leave policy aur annual leave balance rules kya hain?", "allowedRoles": ["*"]})
    suggested.append({"tag": "Profile", "query": "Mera role aur department kya hai?", "allowedRoles": ["*"]})

    starters: list[dict[str, Any]] = []
    if "users" in cols:
        starters.append({"id": "hr-hierarchy", "category": "HR & TEAM HIERARCHY", "title": "Organization Hierarchy", "prompt": "Who reports to whom in our organization?", "icon": "👥", "allowedRoles": ["*"]})
    if "approvalrequests" in cols or "tasks" in cols:
        starters.append({"id": "operations-approvals", "category": "OPERATIONS & TASKS", "title": "Operational Status", "prompt": "Show the status of pending operational tasks and approvals.", "icon": "📋", "allowedRoles": ["super-admin", "founder", "operations", "hr"]})
    if "clientcompanies" in cols or "clientaccounts" in cols:
        starters.append({"id": "psa-clients", "category": "CLIENT DIRECTORY", "title": "Client Directory", "prompt": "Find information about our active client companies.", "icon": "💼", "allowedRoles": ["super-admin", "founder", "operations", "finance"]})
    if "invoices" in cols:
        starters.append({"id": "finance-invoices", "category": "FINANCE & INVOICES", "title": "Billing & Invoices", "prompt": "Summarize pending invoices and billing information.", "icon": "💰", "allowedRoles": ["super-admin", "founder", "finance"]})
    # Dynamically add starter prompts for any newly discovered populated collections in unseen DBs
    if len(starters) < 4:
        from app.rag.mongo_catalog import SENSITIVE_EXCLUDED_COLLECTIONS, SYSTEM_EXCLUDED_COLLECTIONS, classify_collection_spec  # noqa: PLC0415

        handled_cols = {"users", "reportingrelations", "tasks", "approvalrequests", "clientcompanies", "clientaccounts", "invoices", "departments", "teams", "companies", "settings"}
        for cname in sorted(cols - handled_cols):
            if cname in SENSITIVE_EXCLUDED_COLLECTIONS or cname in SYSTEM_EXCLUDED_COLLECTIONS or cname.startswith("system."):
                continue
            cnt = _safe_count(db, cname)
            if cnt <= 0:
                continue
            spec = classify_collection_spec(cname, db)
            roles = ["*"] if spec and spec.access_level == "all" else ["super-admin", "founder", "operations", "employee"]
            nice = cname.replace("_", " ").title()
            starters.append({
                "id": f"dyn-{cname}",
                "category": nice.upper(),
                "title": f"{nice} Overview ({cnt})",
                "prompt": f"Summarize {cname} records, status breakdown, and recent entries.",
                "icon": "📊",
                "allowedRoles": roles,
            })
            if len(suggested) < 6:
                suggested.append({"tag": nice, "query": f"{cname} me total records aur status breakdown dikhao", "allowedRoles": roles})
            if not quick_entities or len(quick_entities) < 4:
                sdocs = _safe_find_list(db, cname, {}, limit=1)
                if sdocs:
                    label_val = next((str(sdocs[0].get(k) or "").strip() for k in (spec.title_field if spec else "name", "code", "title", "name") if sdocs[0].get(k)), "")
                    if label_val and len(label_val) <= 32:
                        quick_entities.append({"label": f"{label_val} ({nice})", "query": label_val})
            if len(starters) >= 5:
                break
    starters.append({"id": "company-policies", "category": "COMPANY KNOWLEDGE", "title": "System Overview & Schema", "prompt": "Summarize available modules, departments, and database records.", "icon": "📖", "allowedRoles": ["*"]})

    return (
        tuple(quick_entities),
        tuple(dir_resources),
        tuple(suggested),
        tuple(starters),
        tuple(sorted(prefixes)),
    )


def build_db_profile(db: Database[dict[str, Any]]) -> DbProfile:
    """Inspects an active MongoDB handle and constructs a full DbProfile snapshot."""
    db_name = str(getattr(db, "name", "") or settings.mongodb_db_name or "erp_db")
    cols = set(db.list_collection_names())
    meta = _extract_company_meta(db, db_name)
    brand_name, monogram = _derive_brand_name(meta["company_name"])

    depts = tuple(
        {"name": str(d.get("name", "")).strip(), "code": str(d.get("code", "")).strip()}
        for d in _safe_find_list(db, "departments", {}, {"name": 1, "code": 1}, limit=30)
        if d.get("name") or d.get("code")
    )
    teams = tuple(
        str(t.get("name", "")).strip()
        for t in _safe_find_list(db, "teams", {}, {"name": 1}, limit=50)
        if t.get("name")
    )
    counts = {
        "employees": _safe_count(db, "users", {"role": {"$ne": "client"}}),
        "clients": _safe_count(db, "users", {"role": "client"}) or _safe_count(db, "clientcompanies"),
        "client_accounts": _safe_count(db, "clientaccounts"),
        "tasks": _safe_count(db, "tasks"),
        "invoices": _safe_count(db, "invoices"),
        "leads": _safe_count(db, "leads"),
        "departments": len(depts) or _safe_count(db, "departments"),
        "teams": len(teams) or _safe_count(db, "teams"),
        "plans": _safe_count(db, "pricingplans"),
    }

    contacts, personas = _discover_support_and_personas(db)
    quick_entities, dir_resources, suggested, starters, prefixes = _discover_quick_items(db, cols)

    return DbProfile(
        db_name=db_name,
        company_name=meta["company_name"],
        brand_name=brand_name,
        monogram=monogram,
        legal_name=meta["legal_name"],
        tagline=meta["tagline"],
        support_email=meta["support_email"],
        support_phone=meta["support_phone"],
        headquarters=meta["headquarters"],
        email_domain=meta["email_domain"],
        allowed_domains=meta["allowed_domains"],
        departments=depts,
        teams=teams,
        counts=counts,
        support_contacts=contacts,
        quick_entities=quick_entities,
        directory_resources=dir_resources,
        suggested_searches=suggested,
        starter_prompts=starters,
        role_personas=personas,
        code_prefixes=prefixes,
        is_live_loaded=True,
    )


def get_db_profile(db: Database[dict[str, Any]] | None = None, *, force_refresh: bool = False) -> DbProfile:
    """Returns cached DbProfile for active MongoDB, or safe fallback when offline/in unit tests."""
    if db is not None:
        return build_db_profile(db)

    cache_key = f"{settings.mongodb_uri}|{settings.mongodb_db_name}"
    now = time.monotonic()
    if not force_refresh and cache_key in _PROFILE_CACHE:
        ts, prof = _PROFILE_CACHE[cache_key]
        if (now - ts) < _PROFILE_TTL_SECONDS:
            return prof

    # Keep unit tests deterministic and offline unless a DB is explicitly provided
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return DbProfile(db_name=settings.mongodb_db_name or "")

    try:
        from app.rag.entity_lookup import _get_read_db  # noqa: PLC0415

        live_db = _get_read_db()
        if live_db is None:
            return DbProfile(db_name=settings.mongodb_db_name or "")
        prof = build_db_profile(live_db)
        _PROFILE_CACHE[cache_key] = (now, prof)
        return prof
    except Exception as exc:
        _logger.debug("Using fallback DbProfile (%s)", type(exc).__name__)
        return DbProfile(db_name=settings.mongodb_db_name or "")


def reset_all_runtime_caches() -> None:
    """Flushes every MongoDB pool, catalog, schema, BM25, ChromaDB, and DB profile cache."""
    invalidate_db_profile()

    try:
        from app.rag import entity_lookup  # noqa: PLC0415

        if getattr(entity_lookup, "_CLIENT_CACHE", None) is not None:
            try:
                entity_lookup._CLIENT_CACHE.close()
            except Exception:
                pass
            entity_lookup._CLIENT_CACHE = None
        if hasattr(entity_lookup, "_CLIENT_CACHE_URI"):
            entity_lookup._CLIENT_CACHE_URI = ""
        entity_lookup.invalidate_entity_cache()
    except Exception:
        pass

    try:
        from app.rag import identity  # noqa: PLC0415

        if getattr(identity, "_CLIENT_POOL", None) is not None:
            try:
                identity._CLIENT_POOL.close()
            except Exception:
                pass
            identity._CLIENT_POOL = None
        if hasattr(identity, "_CLIENT_POOL_URI"):
            identity._CLIENT_POOL_URI = ""
        identity.invalidate_identity_cache()
    except Exception:
        pass

    try:
        from app.rag.schema_discovery import invalidate_schema_cache  # noqa: PLC0415

        invalidate_schema_cache()
    except Exception:
        pass

    try:
        from app.rag.retriever import invalidate_collection_cache  # noqa: PLC0415

        invalidate_collection_cache()
    except Exception:
        pass

    try:
        from app.rag.bm25 import invalidate_bm25_cache  # noqa: PLC0415

        invalidate_bm25_cache()
    except Exception:
        pass

    try:
        from app.rag.db_brain import invalidate_db_brain  # noqa: PLC0415

        invalidate_db_brain()
    except Exception:
        pass

    try:
        from app.rag import condense  # noqa: PLC0415

        condense._CORPUS_VOCABULARY.clear()
    except Exception:
        pass
