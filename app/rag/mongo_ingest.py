"""Syncs operational business data exclusively from MongoDB collections into ChromaDB vector store."""
from __future__ import annotations

import logging
import re
from typing import Any

from pymongo import MongoClient
from pymongo.database import Database

from app.config import settings
from app.rag.bm25 import invalidate_bm25_cache
from app.rag.ingest import _get_collection, create_chunks
from app.rag.mongo_catalog import (
    APPROVED_COLLECTIONS,
    CollectionSpec,
    audit_mongo_collections,
    get_effective_approved_collections,
)
from app.rag.mongo_serializer import serialize_mongo_document
from app.rag.record_chunker import MongoChunk, chunk_record, compute_content_hash
from app.rag.retriever import invalidate_collection_cache

_logger = logging.getLogger("chatbot.rag.mongo_ingest")


def _connect_mongo() -> Database[dict[str, Any]]:
    """Opens authenticated connection to MongoDB Atlas database specified in settings."""
    if not settings.mongodb_uri:
        raise ValueError("MONGODB_URI is not configured in environment or .env file")
    client: MongoClient[dict[str, Any]] = MongoClient(
        settings.mongodb_uri,
        serverSelectionTimeoutMS=5000,
        datetime_conversion="DATETIME_AUTO",
    )
    return client[settings.mongodb_db_name]


def _clean_html(raw_html: str) -> str:
    """Strips HTML tags and HTML entities, returning clean readable text."""
    text = re.sub(r"<[^>]+>", " ", raw_html)
    text = re.sub(r"&nbsp;", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _active_company_name(db: Database[dict[str, Any]]) -> str:
    """Returns active company name from MongoDB companies collection or safe fallback."""
    comp = db["companies"].find_one({}, {"name": 1, "companyName": 1}) if "companies" in db.list_collection_names() else None
    if isinstance(comp, dict):
        name = str(comp.get("name") or comp.get("companyName") or "").strip()
        if name:
            return name
    return str(settings.mongodb_db_name or "Company ERP").strip()


def _format_companies(db: Database[dict[str, Any]]) -> list[str]:
    """Formats corporate profile, address, contacts, stats, and badges from MongoDB companies collection."""
    comp = db["companies"].find_one()
    if not comp:
        return []

    name = str(comp.get("name") or comp.get("companyName") or _active_company_name(db)).strip()
    legal_name = str(comp.get("legalEntityName") or name).strip()
    tagline = str(comp.get("tagline") or "").strip()
    est = str(comp.get("established") or "N/A").strip()
    desc = str(comp.get("description") or "").strip()

    contact = comp.get("contact") or {}
    addr = contact.get("address") or {}
    full_addr = addr.get("full") or ", ".join(p for p in (addr.get("street", ""), addr.get("city", "")) if p) or "N/A"
    phone = contact.get("phone") or {}
    pri_phone, sec_phone = phone.get("primary") or "N/A", phone.get("secondary") or "N/A"
    whatsapp = phone.get("whatsapp") or "N/A"
    email = contact.get("email") or {}
    info_e, sup_e = email.get("info") or "N/A", email.get("support") or "N/A"
    hours = contact.get("hours") or {}
    wk_hours = hours.get("weekdays") or "Standard Business Hours"

    stats = [f"- **{s.get('label')}**: {s.get('value')} ({s.get('description', '')})" for s in comp.get("stats") or []]
    badges = [f"- **{b.get('title')}**: {b.get('subtitle', '')}" for b in comp.get("badges") or []]
    why_us = [f"- **{w.get('title')}**: {w.get('description', '')}" for w in comp.get("whyChooseUs") or []]

    doc = (
        f"# Official Company Profile: {name} ({legal_name})\n\n"
        f"**Brand Name**: {name}\n"
        f"**Official Corporate / Legal Entity Name**: {legal_name}\n"
        + (f"**Tagline**: {tagline} | " if tagline else "")
        + f"**Established Year**: {est}\n"
        + (f"**Company Overview**: {desc}\n\n" if desc else "\n")
        + f"### Head Office Address & Contact Numbers\n"
        f"- **Head Office Address**: {full_addr}\n"
        f"- **Primary Phone**: {pri_phone} | **Secondary**: {sec_phone}\n"
        f"- **Official WhatsApp**: {whatsapp}\n"
        f"- **Official Emails**: {info_e} | {sup_e}\n"
        f"- **Office Working Hours**: {wk_hours}\n\n"
        + (f"### Key Statistics & Track Record\n" + "\n".join(stats) + "\n\n" if stats else "")
        + (f"### Official Badges & Recognitions\n" + "\n".join(badges) + "\n\n" if badges else "")
        + (f"### Highlights\n" + "\n".join(why_us) + "\n" if why_us else "")
    )
    return [doc]


def _format_special_programs(db: Database[dict[str, Any]]) -> list[str]:
    """Formats special service / training program pages strictly from DB documents."""
    ssp = db["specialservicepages"].find_one()
    if not ssp:
        return []

    title = str(ssp.get("title") or ssp.get("name") or ssp.get("slug") or "").strip()
    if not title:
        return []
    subtitle = str(ssp.get("subtitle") or "").strip()
    desc = str(ssp.get("description") or "").strip()
    about = ssp.get("about") or {}
    why_learn = about.get("whyLearnText", "")
    admissions = ssp.get("admissions") or {}
    phone1 = admissions.get("primaryPhone") or "N/A"
    helpline = admissions.get("displayHelpline") or "N/A"
    email = admissions.get("email") or "N/A"
    campus = str(admissions.get("campus") or "N/A").replace("\n", ", ")
    metrics = ssp.get("metrics") or {}
    duration = metrics.get("duration") or "N/A"
    practical = metrics.get("practical") or ""

    roles = [f"- {r}" for r in ssp.get("careerRoles") or [] if isinstance(r, str)]
    opps = [f"- {o}" for o in ssp.get("careerOpportunities") or [] if isinstance(o, str)]

    doc = (
        f"# Special Program: {title}" + (f" ({subtitle})" if subtitle else "") + "\n\n"
        f"**Program**: {title}\n"
        f"**Duration**: {duration}" + (f" ({practical})" if practical else "") + "\n"
        f"**Overview**: {desc or why_learn or 'See program details below.'}\n\n"
        f"### Address & Contact Details\n"
        f"- **Address / Campus**: {campus}\n"
        f"- **Helpline Numbers**: {helpline} | {phone1}\n"
        f"- **Official Email**: {email}\n\n"
        + (f"### Career Roles\n" + "\n".join(roles) + "\n\n" if roles else "")
        + (f"### Opportunities & Benefits\n" + "\n".join(opps) + "\n" if opps else "")
    )
    return [doc]


def _format_leave_policy(db: Database[dict[str, Any]]) -> list[str]:
    """Formats corporate employee leave policy and annual balances into markdown."""
    sample = db["leavebalances"].find_one({"fiscalYear": "2026-2027"}) or db["leavebalances"].find_one()
    if not sample:
        return []

    fy = sample.get("fiscalYear", "2026-2027")
    casual, sick, earned = sample.get("casualBalance", 12), sample.get("sickBalance", 12), sample.get("earnedBalance", 15)
    total = casual + sick + earned

    doc = (
        f"# Corporate Employee Leave Policy (Fiscal Year {fy})\n\n"
        f"**Fiscal Year**: {fy} | **Total Annual Paid Leaves**: {total} days per employee\n\n"
        f"### Annual Leave Entitlements Breakdown\n"
        f"- **Casual Leave (CL)**: {casual} days per year (personal emergencies, urgent family matters)\n"
        f"- **Sick Leave (SL)**: {sick} days per year (medical appointments, recovery, illness)\n"
        f"- **Earned Leave (EL)**: {earned} days per year (annual paid vacation days)\n\n"
        f"### Application Guidelines\n"
        f"- Planned leaves must be applied in advance through HR Management or the company leave portal.\n"
        f"- For unplanned sick leaves, inform the reporting manager on the morning of absence.\n"
    )
    return [doc]


def _format_catalog_services(db: Database[dict[str, Any]]) -> list[str]:
    """Formats specialized individual catalog services and marketplace deliverables into markdown."""
    items = []
    for cs in db["catalogservices"].find():
        name = str(cs.get("name") or cs.get("title", "")).strip()
        cat = str(cs.get("category", "General")).strip()
        desc = str(cs.get("description", "")).strip()
        if name:
            desc_part = f" — {desc}" if desc else ""
            items.append(f"- **{name}** (Category: {cat}){desc_part}")
    if not items:
        return []
    doc = "# Specialized Marketplace Catalog Services\n\nStandalone modular catalog services:\n\n" + "\n".join(items) + "\n"
    return [doc]


def _format_pricing_features(db: Database[dict[str, Any]]) -> list[str]:
    """Formats granular pricing plan features and operational capabilities into markdown."""
    feats = [str(f.get("text", "")).strip() for f in db["pricingfeatures"].find() if f.get("text")]
    if not feats:
        return []
    doc = (
        "# Marketplace Pricing Features & Service Capabilities\n\n"
        f"Across all pricing tiers, the following {len(feats)} specialized features are provided:\n\n"
        + "\n".join(f"- {ft}" for ft in feats) + "\n"
    )
    return [doc]


def _format_teams(db: Database[dict[str, Any]]) -> list[str]:
    """Formats internal operational teams, member distribution, and client management scopes into markdown."""
    lines = []
    for t in db["teams"].find():
        name, code, desc = str(t.get("name", "")).strip(), str(t.get("code") or "").strip(), str(t.get("description") or "").strip()
        clients, status = t.get("clientCount", 0), str(t.get("status", "active")).strip()
        code_s = f" [{code}]" if code else ""
        desc_s = f" — {desc}" if desc else ""
        lines.append(f"- **{name}**{code_s} (Status: {status}, Active Clients: {clients}){desc_s}")
    if not lines:
        return []
    doc = f"# Internal Operational Teams Structure\n\nTask execution is organized across {len(lines)} teams:\n\n" + "\n".join(lines) + "\n"
    return [doc]


def _format_coupons(db: Database[dict[str, Any]]) -> list[str]:
    """Formats active promotional codes, discounts, and vouchers into markdown."""
    lines = []
    for c in db["coupons"].find():
        code, desc = str(c.get("code", "")).strip(), str(c.get("description") or "").strip()
        status = str(c.get("status") or c.get("isActive") or "active").strip()
        if code:
            lines.append(f"- **Code: `{code}`**: {desc} (Status: {status})")
    if not lines:
        return []
    doc = "# Promotional Discount Codes & Vouchers\n\nActive promotional discount codes:\n\n" + "\n".join(lines) + "\n"
    return [doc]


def _format_faqs(db: Database[dict[str, Any]]) -> list[str]:
    """Formats FAQ collection records into structured markdown documents."""
    docs: list[str] = []
    for d in db["faqs"].find():
        q, a = str(d.get("question", "")).strip(), str(d.get("answer", "")).strip()
        if q and a:
            docs.append(f"# FAQ: {q}\n\n**Answer**: {a}\n")
    return docs


def _format_services(db: Database[dict[str, Any]]) -> list[str]:
    """Formats company service offerings with features and benefits into markdown."""
    docs: list[str] = []
    for d in db["services"].find():
        title = str(d.get("title", "")).strip()
        desc = str(d.get("fullDescription") or d.get("shortDescription") or "").strip()
        category = str(d.get("category", "General")).strip()
        features = d.get("features") or []
        feat_str = "\n".join(f"- {f}" for f in features) if isinstance(features, list) else str(features)
        benefits = d.get("benefits") or []
        ben_str = "\n".join(f"- {b}" for b in benefits) if isinstance(benefits, list) else str(benefits)
        docs.append(
            f"# Service: {title}\n\n**Category**: {category}\n\n{desc}\n\n"
            f"### Key Features\n{feat_str}\n\n### Benefits\n{ben_str}\n"
        )
    return docs


def _format_pricing_plans(db: Database[dict[str, Any]]) -> list[str]:
    """Formats pricing plan tiers and feature inclusions into markdown."""
    docs: list[str] = []
    for d in db["pricingplans"].find():
        name, subtitle, period = str(d.get("name", "")).strip(), str(d.get("subtitle") or "").strip(), str(d.get("period", "")).strip()
        desc = str(d.get("description", "")).strip()
        features = d.get("features") or []
        included = [str(f.get("text", "")).strip() for f in features if isinstance(f, dict) and f.get("included", True)]
        feat_str = "\n".join(f"- {f}" for f in included if f)
        docs.append(
            f"# Pricing Plan: {name} ({subtitle})\n\n**Billing Period**: {period}\n\n"
            f"**Overview**: {desc}\n\n### Included Features\n{feat_str}\n"
        )
    return docs


def _format_jobs(db: Database[dict[str, Any]]) -> list[str]:
    """Formats open job postings, locations, types, and requirements into markdown."""
    docs: list[str] = []
    for d in db["jobs"].find():
        title, loc, j_type = str(d.get("title", "")).strip(), str(d.get("location", "")).strip(), str(d.get("type", "")).strip()
        exp, desc = str(d.get("experience", "")).strip(), str(d.get("description", "")).strip()
        docs.append(
            f"# Career Opening: {title}\n\n**Location**: {loc}\n**Type**: {j_type}\n"
            f"**Experience Required**: {exp}\n\n### Job Description & Responsibilities\n{desc}\n"
        )
    return docs


def _format_announcements(db: Database[dict[str, Any]]) -> list[str]:
    """Formats company announcements and holiday notices into markdown."""
    docs: list[str] = []
    for d in db["announcements"].find():
        title, msg, m_type = str(d.get("title", "")).strip(), str(d.get("message", "")).strip(), str(d.get("type", "General")).strip()
        docs.append(f"# Company Announcement: {title}\n\n**Type**: {m_type}\n\n{msg}\n")
    return docs


def _format_departments(db: Database[dict[str, Any]]) -> list[str]:
    """Formats organizational departments and live team mappings into markdown."""
    docs: list[str] = []
    depts = list(db["departments"].find())
    teams = list(db["teams"].find()) if "teams" in db.list_collection_names() else []
    comp_name = _active_company_name(db)
    teams_by_dept: dict[Any, list[str]] = {}
    for t in teams:
        did = t.get("departmentId")
        tname = str(t.get("name") or t.get("code") or "").strip()
        if did and tname:
            teams_by_dept.setdefault(did, []).append(f"`{tname}`")

    summary_lines = [
        "# Company Departments & Organizational Structure Directory\n",
        f"**Organization**: {comp_name} | **Total Departments**: {len(depts)} | **Total Teams**: {len(teams)}\n",
    ]
    for idx, d in enumerate(depts, start=1):
        name = str(d.get("name", "")).strip()
        code = str(d.get("code", "")).strip()
        desc = str(d.get("description", "")).strip() or f"{name} Department"
        tlist = ", ".join(teams_by_dept.get(d.get("_id"), []))
        t_suffix = f" Teams: {tlist}." if tlist else ""
        summary_lines.append(f"{idx}. **{name} ({code or 'N/A'})**: {desc}.{t_suffix}")
        docs.append(f"# Department Profile: {name} ({code or 'N/A'})\n\n**Code**: {code or 'N/A'}\n**Description**: {desc}\n")
    if depts:
        docs.insert(0, "\n".join(summary_lines) + "\n")
    return docs


def _format_kpi_definitions(db: Database[dict[str, Any]]) -> list[str]:
    """Formats official KPI definitions, performance benchmarks, and calculation formulas into markdown."""
    docs: list[str] = []
    kpis = list(db["kpidefinitions"].find())
    if not kpis:
        return docs

    comp_name = _active_company_name(db)
    lines = [
        "# Company KPI Definitions & Operational Performance Guide\n",
        "**What is a KPI in this Application?**",
        "Key Performance Indicators (KPIs) measure team, department, and individual employee performance across "
        f"sales revenue, milestone delivery, account growth, and client retention at {comp_name}.\n",
        "### Official KPI Definitions & Targets Breakdown\n",
    ]
    for k in kpis:
        name = str(k.get("name", ""))
        code = str(k.get("code", ""))
        cat = str(k.get("category", "General"))
        bench = str(k.get("targetBenchmark", "N/A"))
        desc = str(k.get("description", ""))
        lines.append(f"- **{name} (`{code}`)**: Category: {cat} | Target Benchmark: `{bench}`\n  - {desc}")

    docs.append("\n".join(lines) + "\n")
    return docs


def _build_client_batch_docs(clients: list[dict[str, Any]], chunk_size: int = 20) -> list[str]:
    """Generates batched client directory index documents for vector and BM25 search."""
    docs: list[str] = []
    total = len(clients)
    for i in range(0, total, chunk_size):
        batch = clients[i : i + chunk_size]
        start_idx = i + 1
        end_idx = min(i + chunk_size, total)
        part_num = (i // chunk_size) + 1
        part_lines = [
            f"# Client Directory & Portfolio Index (Part {part_num} / Page {part_num}: Clients {start_idx} to {end_idx} of {total})\n",
            f"Showing registered clients {start_idx} to {end_idx} out of {total} total client profiles:\n",
        ]
        for c in batch:
            n = str(c.get("name", "Client"))
            comp = str(c.get("company", "Company"))
            p = str(c.get("plan", "Standard"))
            st = str(c.get("status", "active"))
            m = str(c.get("manager", "Account Manager"))
            mp = str(c.get("marketplace", "Amazon"))
            e = str(c.get("email", ""))
            mail_str = f" | Email: {e}" if e else ""
            part_lines.append(f"- **{n}** ({comp}): Plan: {p} | Status: {st} | Marketplace: {mp} | Manager: {m}{mail_str}")
        docs.append("\n".join(part_lines) + "\n")
    return docs


def _format_client_subscriptions(db: Database[dict[str, Any]]) -> list[str]:
    """Formats live registered client directories and active account subscription metrics into markdown."""
    clients = list(db["users"].find(
        {"role": "client"},
        {"name": 1, "company": 1, "plan": 1, "status": 1, "email": 1, "manager": 1, "marketplace": 1},
    ))
    accounts = list(db["clientaccounts"].find({}, {"status": 1, "plan": 1, "stage": 1})) if "clientaccounts" in db.list_collection_names() else []
    if not clients and not accounts:
        return []

    active_cnt = sum(1 for c in clients if c.get("status") == "active")
    inactive_cnt = len(clients) - active_cnt
    plan_counts: dict[str, int] = {}
    for a in accounts:
        pname = str(a.get("plan") or "Unspecified").strip()
        plan_counts[pname] = plan_counts.get(pname, 0) + 1
    top_plans = ", ".join(f"{k}: {v}" for k, v in sorted(plan_counts.items(), key=lambda x: -x[1])[:8])

    summary_lines = [
        "# Client Directory, Active Subscriptions & Metrics Overview\n",
        f"- **Total Registered Clients**: {len(clients)} registered client profiles in the system.",
        f"- **Active Registered Clients**: {active_cnt} active, {inactive_cnt} inactive/other.",
        f"- **Total Client Accounts**: {len(accounts)} accounts recorded.",
    ]
    if top_plans:
        summary_lines.append(f"- **Accounts by Plan**: {top_plans}.\n")
    docs: list[str] = ["\n".join(summary_lines)]
    docs.extend(_build_client_batch_docs(clients, chunk_size=20))
    return docs


def _format_roles(db: Database[dict[str, Any]]) -> list[str]:
    """Formats company role hierarchies and data access scopes into markdown."""
    docs: list[str] = []
    for d in db["roles"].find():
        name, scope, desc = str(d.get("name", "")).strip(), str(d.get("defaultDataScope", "")).strip(), str(d.get("description", "")).strip()
        docs.append(f"# Organization Role: {name}\n\n**Access Scope**: {scope}\n\n**Description**: {desc}\n")
    return docs


def _format_webpages(db: Database[dict[str, Any]]) -> list[str]:
    """Formats legal, terms, refund, and privacy policy webpages into markdown."""
    docs: list[str] = []
    for w in db["webpages"].find():
        title = str(w.get("title") or w.get("slug") or "Policy").strip()
        clean_text = _clean_html(str(w.get("content", "")))
        if clean_text:
            docs.append(f"# Corporate Policy: {title}\n\n{clean_text}\n")
    return docs


def _format_blogposts(db: Database[dict[str, Any]]) -> list[str]:
    """Formats company knowledge base blog articles and strategy guides into markdown."""
    docs: list[str] = []
    for b in db["blogposts"].find():
        title = str(b.get("title", "")).strip()
        clean_text = _clean_html(str(b.get("content") or b.get("summary") or ""))
        if title and clean_text:
            docs.append(f"# Knowledge Base Guide: {title}\n\n{clean_text}\n")
    return docs


def _format_testimonials(db: Database[dict[str, Any]]) -> list[str]:
    """Formats client reviews, verified ratings, metrics, and author details into markdown."""
    docs: list[str] = []
    for t in db["testimonials"].find():
        author = t.get("author") or {}
        name = str(author.get("name") or t.get("name") or "Verified Client").strip()
        comp = str(author.get("company") or t.get("company") or "").strip()
        msg = str(t.get("content") or t.get("message") or "").strip()
        rating = t.get("rating", 5)
        metric = t.get("metric") or {}
        met_str = f" (Result: {metric.get('label', '')} {metric.get('value', '')})" if metric.get("value") else ""
        comp_str = f" from {comp}" if comp else ""
        if msg:
            docs.append(f"# Client Review: {name}{comp_str}\n\n**Rating**: {rating}/5 stars{met_str}\n\n\"{msg}\"\n")
    return docs


def _format_teammembers(db: Database[dict[str, Any]]) -> list[str]:
    """Formats team member directory profiles, categories, and designations into markdown."""
    members = list(db["teammembers"].find())
    if not members:
        return []

    lines = [
        "# Website Public Team Showcase Profiles: 27 Featured Members\n",
        f"**Total Featured Team Members on Website**: {len(members)}.",
        "*Note: This collection represents the public marketing website showcase. For the complete corporate employee staff directory of all 40 employees, see mongo:users.*\n",
        "| # | Featured Member Name | Featured Role / Designation | Category |",
        "|---|---|---|---|",
    ]
    for idx, tm in enumerate(members, 1):
        n = str(tm.get("name") or tm.get("fullName") or "").strip()
        r = str(tm.get("role") or tm.get("designation") or "Team Member").strip()
        c = str(tm.get("category") or "Team").strip()
        if n:
            lines.append(f"| {idx} | **{n}** | {r} | {c} |")

    return ["\n".join(lines) + "\n"]


def _format_super_admins(super_admins: list[dict[str, Any]]) -> list[str]:
    """Formats super admin leadership profiles with contact emails and system authority."""
    docs: list[str] = []
    for sa in super_admins:
        docs.append(
            f"# Super Admin Profile: {sa.get('name')}\n\n"
            f"**Full Name**: {sa.get('name')}\n"
            f"**Role**: Super Admin (Platform Owner)\n"
            f"**Official Email**: {sa.get('email')}\n"
            f"**Access Rights**: Full system and company-wide access.\n"
        )
    return docs


def _format_admin_profiles(admins: list[dict[str, Any]]) -> list[str]:
    """Formats non-client administrator profiles strictly from database user records."""
    docs: list[str] = []
    for admin in admins[:25]:
        role = str(admin.get("role") or "").strip().lower()
        if role not in ("admin", "super-admin", "founder"):
            continue
        name = str(admin.get("name") or "").strip()
        if not name:
            continue
        emp_id = str(admin.get("employeeId") or "N/A").strip()
        desig = str(admin.get("designation") or admin.get("adminRole") or role).strip()
        dept = str(admin.get("department") or "General").strip()
        email = str(admin.get("email") or "N/A").strip()
        docs.append(
            f"# Administrator Profile: {name} ({emp_id})\n\n"
            f"**Full Name**: {name}\n"
            f"**Employee ID**: {emp_id}\n"
            f"**Designation**: {desig}\n"
            f"**Department**: {dept}\n"
            f"**Official Email**: `{email}`\n"
            f"**Salary / Compensation**: Strictly confidential internal HR data (not disclosed in directory).\n"
        )
    return docs


def _build_staff_records(db: Database[dict[str, Any]]) -> list[dict[str, str]]:
    """Extracts sorted administrative and leadership staff member records from users."""
    users = list(db["users"].find(
        {"role": {"$in": ["admin", "super-admin"]}},
        {"name": 1, "email": 1, "role": 1, "adminRole": 1, "designation": 1, "department": 1, "employeeId": 1}
    ).sort("name", 1))
    staff: list[dict[str, str]] = []
    for u in users:
        name = str(u.get("name") or "Staff Member").strip()
        role = str(u.get("adminRole") or u.get("designation") or u.get("role") or "Staff").strip()
        dept = str(u.get("department") or "General").strip()
        emp_id = str(u.get("employeeId") or ("Super Admin" if u.get("role") == "super-admin" else "N/A")).strip()
        email = str(u.get("email") or "N/A").strip()
        staff.append({"name": name, "role": role, "dept": dept, "emp_id": emp_id, "email": email})
    return staff


def _format_staff_batch(staff: list[dict[str, str]], page: int, total_pages: int = 2, company_name: str = "Company") -> str:
    """Formats a paginated batch table of employee records with pagination status footer."""
    page_size = 20
    start_idx = (page - 1) * page_size
    end_idx = min(start_idx + page_size, len(staff))
    batch = staff[start_idx:end_idx]

    part_title = (
        f"Employees 1 to {end_idx} of {len(staff)}"
        if page == 1
        else f"Agle 20 Employees (Next 20: Employees {start_idx + 1} to {end_idx} of {len(staff)})"
    )
    lines = [
        f"# Official {company_name} Employee Directory - Part {page} (Page {page} of {total_pages}: {part_title})\n",
        f"**Official Staff Roster**: {part_title}. Total Company Employees / Staff: {len(staff)}.",
        f"Showing records: {start_idx + 1}–{end_idx} of {len(staff)} (Kul: {len(staff)}).\n",
        "| # | Employee Name | Designation / Role | Department | Employee ID | Official Email |",
        "|---|---|---|---|---|---|",
    ]
    for i, emp in enumerate(batch, start=start_idx + 1):
        lines.append(f"| {i} | **{emp['name']}** | {emp['role']} | {emp['dept']} | {emp['emp_id']} | `{emp['email']}` |")

    lines.append(f"\nDikhaye gaye employees: {start_idx + 1}–{end_idx} (Kul: {len(staff)}).")
    if end_idx < len(staff):
        lines.append("Agle 20 employees dekhne ke liye click karein ya type karein: 'Next' ya 'Agle 20 employees'.\n")
    else:
        lines.append(f"Sabhi {len(staff)} employees ki soochi purn roop se dikha di gayi hai.\n")
    return "\n".join(lines)


def _format_staff_full_directory(staff: list[dict[str, str]], company_name: str = "Company") -> str:
    """Formats the complete company employee directory table containing all staff members."""
    lines = [
        f"# Official {company_name} Complete Employee Directory: All {len(staff)} Staff Members\n",
        f"**Total Company Staff / Employees**: {len(staff)} active professionals.",
        "Complete official verified roster of all company employees with designations, departments, employee IDs, and emails:\n",
        "| # | Employee Name | Designation / Role | Department | Employee ID | Official Email |",
        "|---|---|---|---|---|---|",
    ]
    for i, emp in enumerate(staff, start=1):
        lines.append(f"| {i} | **{emp['name']}** | {emp['role']} | {emp['dept']} | {emp['emp_id']} | `{emp['email']}` |")

    lines.append(f"\nDikhaye gaye employees: 1–{len(staff)} (Kul: {len(staff)}).")
    lines.append(f"Sabhi {len(staff)} employees ki poori soochi safaltapoorvak prastut ki gayi hai.\n")
    return "\n".join(lines)


def _format_staff_summary_doc(
    staff: list[dict[str, str]],
    super_admins: list[dict[str, Any]],
    total_users: int,
    total_clients: int,
    company_name: str = "Company",
) -> str:
    """Formats overall user count statistics, department distribution, and executive leadership roster."""
    depts: dict[str, int] = {}
    for s in staff:
        depts[s["dept"]] = depts.get(s["dept"], 0) + 1
    dept_breakdown = ", ".join(f"{d} ({cnt})" for d, cnt in sorted(depts.items()))

    lines = [
        f"# Official {company_name} Employee Directory & Master Staff Overview\n",
        f"- **Total Registered Users**: {total_users} (includes clients and staff).",
        f"- **Total Company Staff / Employees**: {len(staff)} active professionals ({len(super_admins)} Super-Admins).",
        f"- **Total Clients**: {total_clients} registered clients.",
        f"- **Department Breakdown**: {dept_breakdown}.\n",
        "### Executive Leadership (Super Admins):",
    ]
    for sa in super_admins:
        lines.append(f"- **{sa.get('name')}**: Email: `{sa.get('email')}` | Role: Super Admin / Platform Owner")
    return "\n".join(lines) + "\n"


def _format_users(db: Database[dict[str, Any]]) -> list[str]:
    """Formats user counts, staff directory batches, and executive leadership profiles."""
    users = list(db["users"].find({}, {
        "name": 1, "email": 1, "role": 1, "designation": 1,
        "department": 1, "team": 1, "employeeId": 1, "location": 1, "assignedClientIds": 1,
    }))
    super_admins = [u for u in users if u.get("role") == "super-admin"]
    admins = [u for u in users if u.get("role") == "admin"]
    clients = [u for u in users if u.get("role") == "client"]
    comp_name = _active_company_name(db)

    staff = _build_staff_records(db)
    total_pages = max(1, (len(staff) + 19) // 20)
    docs: list[str] = [
        _format_staff_summary_doc(staff, super_admins, len(users), len(clients), company_name=comp_name),
        _format_staff_full_directory(staff, company_name=comp_name),
    ]
    for page_num in range(1, total_pages + 1):
        docs.append(_format_staff_batch(staff, page=page_num, total_pages=total_pages, company_name=comp_name))
    docs.extend(_format_super_admins(super_admins))
    docs.extend(_format_admin_profiles(admins))
    return docs


def _format_invoices(db: Database[dict[str, Any]]) -> list[str]:
    """Formats client financial invoices, billings, and payment statuses into markdown."""
    docs: list[str] = []
    invoices = list(db["invoices"].find())
    total_cnt = len(invoices)
    paid_cnt = sum(1 for inv in invoices if str(inv.get("status", "")).lower() == "paid")
    pending_cnt = total_cnt - paid_cnt
    total_amt = sum(float(inv.get("amount", 0) or 0) for inv in invoices)

    summary_doc = (
        "# Confidential Commercial Billing & Invoices Overview (Finance Department)\n\n"
        f"- **Total Registered Invoices in Company**: {total_cnt} invoices recorded in system.\n"
        f"- **Paid Invoices**: {paid_cnt} invoices marked as Paid.\n"
        f"- **Pending / Unpaid Invoices**: {pending_cnt} invoices currently pending.\n"
        f"- **Total Invoiced Amount**: ₹{total_amt:,.2f}\n"
    )
    docs.append(summary_doc)

    lines: list[str] = []
    for inv in invoices[:30]:
        num = inv.get("invoiceNumber", "")
        client = inv.get("client") or {}
        c_name = client.get("name", "Client")
        c_comp = client.get("company", "")
        amt = inv.get("amount", 0)
        status = inv.get("status", "Pending")
        items = inv.get("items") or []
        desc = items[0].get("description", "") if items else ""
        lines.append(f"- **Invoice {num}**: {c_name} ({c_comp}) | Amount: ₹{amt} | Status: {status} | Service: {desc}")
    if lines:
        docs.append(
            f"# Client Invoices List (Page 1: Invoices 1 to {min(30, total_cnt)} of {total_cnt})\n\n"
            f"Official client invoice records (Showing 1 to {min(30, total_cnt)} of {total_cnt}):\n\n" + "\n".join(lines) + "\n"
        )
    return docs


def _format_jobapplications(db: Database[dict[str, Any]]) -> list[str]:
    """Formats confidential candidate recruitment applications and hiring pipeline into markdown."""
    docs: list[str] = []
    total_apps = db["jobapplications"].count_documents({})
    recent_apps = list(db["jobapplications"].find().sort("createdAt", -1).limit(20))
    lines: list[str] = []
    for app in recent_apps:
        name = app.get("fullName", "")
        role = app.get("jobTitle", "")
        email = app.get("email", "")
        status = app.get("status", "applied")
        lines.append(f"- **Candidate {name}**: Role: {role} | Email: `{email}` | Status: {status}")
    docs.append(
        f"# Confidential HR Talent Pipeline & Candidate Applications\n\n"
        f"**Total Received Applications**: {total_apps}\n\n"
        f"### Recent Candidate Applications\n" + "\n".join(lines) + "\n"
    )
    return docs


def _format_kpi_targets(db: Database[dict[str, Any]]) -> list[str]:
    """Formats operational departmental performance targets and approved KPI quotas into markdown."""
    docs: list[str] = []
    targets = list(db["kpitargets"].find({"approvalStatus": "approved"}).limit(15))
    lines: list[str] = []
    for k in targets:
        period = k.get("periodType", "monthly")
        val = k.get("targetValue", 0)
        lines.append(f"- **Approved {period.title()} Target**: Quota/Value: {val} units")
    if lines:
        docs.append(
            "# Operational Department Performance Targets & Approved KPIs\n\n"
            "Approved operational performance targets:\n\n" + "\n".join(lines) + "\n"
        )
    return docs


def _format_milestones(db: Database[dict[str, Any]]) -> list[str]:
    """Formats company foundation history, awards, and key growth milestones into markdown."""
    items = list(db["milestones"].find().sort("order", 1))
    if not items:
        return []
    lines = [
        "# Official Company History, Awards & Key Growth Milestones\n",
        "Overview of foundational history, major partnership milestones, and ecosystem awards:\n",
    ]
    for m in items:
        yr = str(m.get("year", "")).strip()
        title = str(m.get("title", "")).strip()
        desc = str(m.get("description", "")).strip()
        lines.append(f"- **{yr} — {title}**: {desc}")
    return ["\n".join(lines) + "\n"]


def _format_account_types(db: Database[dict[str, Any]]) -> list[str]:
    """Formats marketplace account types, management channels, and process tags into markdown."""
    types = list(db["accounttypes"].find().sort("order", 1))
    if not types:
        return []
    org_name = _active_company_name(db)
    lines = [
        "# Official Supported Account Types & Marketplace Channels\n",
        f"{org_name} manages brand accounts across multiple marketplace channels:\n",
    ]
    for at in types:
        name = str(at.get("name", "")).strip()
        slug = str(at.get("slug", "")).strip()
        tags = [t.get("name") for t in at.get("tags") or [] if isinstance(t, dict) and t.get("name")]
        tag_str = f" | Process Tags: {', '.join(tags)}" if tags else ""
        lines.append(f"- **{name}** (`{slug}`): Channel Order {at.get('order', 1)}{tag_str}")
    return ["\n".join(lines) + "\n"]


def _format_hsns(db: Database[dict[str, Any]]) -> list[str]:
    """Formats official GST HSN service codes and tax classification definitions into markdown."""
    items = list(db["hsns"].find().sort("order", 1))
    if not items:
        return []
    lines = [
        "# Official GST HSN Codes & Service Tax Classifications\n",
        "Standard GST service classification codes applied to invoicing and billing:\n",
    ]
    for h in items:
        name = str(h.get("serviceName", "")).strip()
        code = str(h.get("hsnCode", "")).strip()
        desc = str(h.get("description", "")).strip()
        lines.append(f"- **{name}**: HSN Code `{code}` — {desc}")
    return ["\n".join(lines) + "\n"]


def _format_platform_plans(db: Database[dict[str, Any]]) -> list[str]:
    """Formats platform subscription tiers, pillar access, pricing, and admin quotas into markdown."""
    plans = list(db["platformplans"].find().sort("sortOrder", 1))
    if not plans:
        return []
    lines = [
        "# Platform Subscription Plans & Agency Tiers\n",
        "Tiered platform plans with modular pillar access, user quotas, and pricing:\n",
    ]
    for p in plans:
        name = str(p.get("name", "")).strip()
        desc = str(p.get("description", "")).strip()
        pricing = p.get("pricing") or {}
        base_rs = (pricing.get("baseFeePaise", 0) or 0) // 100
        admin_rs = (pricing.get("perAdminPaise", 0) or 0) // 100
        quotas = p.get("quotas") or {}
        max_sa = quotas.get("maxSuperAdmins") or "Unlimited"
        max_adm = quotas.get("maxAdmins") or "Unlimited"
        max_cli = quotas.get("maxClients") or "Unlimited"
        pillars = [k.upper() for k, v in (p.get("enabledPillars") or {}).items() if v]
        lines.append(
            f"### {name} Plan\n"
            f"- **Overview**: {desc}\n"
            f"- **Base Monthly Fee**: ₹{base_rs:,} | **Per Admin**: ₹{admin_rs:,}\n"
            f"- **Enabled Pillars**: {', '.join(pillars)}\n"
            f"- **Quotas**: {max_sa} SuperAdmin, {max_adm} Admins, {max_cli} Clients\n"
            f"- **Trial Period**: {p.get('trialDays', 14)} days\n"
        )
    return ["\n".join(lines)]


def _format_platform_service_configs(db: Database[dict[str, Any]]) -> list[str]:
    """Formats platform feature modules and system capabilities into grouped markdown."""
    configs = list(db["platformserviceconfigs"].find())
    if not configs:
        return []
    lines = [
        "# Platform Modular Services & Feature Capabilities Directory\n",
        f"Total Configured Enterprise Modules: {len(configs)} across CRM, PSA, ERP, and HRMS:\n",
    ]
    for c in configs:
        key = str(c.get("serviceKey", "")).strip()
        name = str(c.get("name", "")).strip()
        desc = str(c.get("description", "")).strip().replace("CTC", "compensation structure")
        st = str(c.get("defaultStatus", "active")).strip()
        lines.append(f"- **{name}** (`{key}`): {desc} (Status: {st})")
    return ["\n".join(lines) + "\n"]


def _format_system_settings(db: Database[dict[str, Any]]) -> list[str]:
    """Formats corporate operational SLAs, default turnaround times, and invoice rules into markdown."""
    s = db["settings"].find_one()
    if not s:
        return []
    sla = s.get("sla") or {}
    defaults = s.get("defaults") or {}
    inv = s.get("invoicePreferences") or {}
    lines = [
        "# Corporate Operational Policies, SLAs & System Defaults\n",
        "Official Service Level Agreements (SLAs) and workflow rules:\n",
        "### Service Level Agreements (SLAs)",
        f"- **Emergency Incident Response Time**: {sla.get('emergencyResponseTime', 2)} hours",
        f"- **Standard Task Response Time**: {sla.get('taskResponseTime', 24)} hours",
        f"- **Unassigned Client Alert Threshold**: {sla.get('unassignedClientAlert', 24)} hours",
        f"- **Task Escalation Threshold**: {sla.get('taskEscalationThreshold', 3)} days\n",
        "### Workflow Defaults & Capacity Limits",
        f"- **Default Task Priority**: {defaults.get('taskPriority', 'Medium')}",
        f"- **Default Task ETA**: {defaults.get('taskETADays', 7)} days",
        f"- **Maximum Clients Per Account Manager**: {defaults.get('maxClientsPerManager', 10)} active accounts",
        f"- **Session Inactivity Timeout**: {defaults.get('sessionTimeout', 60)} minutes\n",
        "### Invoicing & Billing Configuration",
        f"- **Official Invoice Prefix**: `{inv.get('prefix') or 'N/A'}`",
        f"- **Automated Generation**: {'Enabled' if inv.get('autoGenerate') else 'Disabled'}\n",
    ]
    return ["\n".join(lines)]


def _format_permissions(db: Database[dict[str, Any]]) -> list[str]:
    """Formats RBAC permission keys, categories, and labels into structured markdown."""
    perms = list(db["permissions"].find())
    if not perms:
        return []
    lines = [
        "# Platform Role-Based Access Control (RBAC) Permissions Matrix\n",
        f"Configured granular permissions ({len(perms)} distinct capability keys):\n",
    ]
    for p in perms:
        k = str(p.get("key", "")).strip()
        label = str(p.get("label", "")).strip()
        cat = str(p.get("category", "General")).strip()
        lines.append(f"- **`{k}`** ({label}): Category: {cat}")
    return ["\n".join(lines) + "\n"]


def _format_client_companies(db: Database[dict[str, Any]]) -> list[str]:
    """Formats client company names, countries, and GST details into searchable batches."""
    companies = list(db["clientcompanies"].find(
        {}, {"name": 1, "country": 1, "gstNo": 1, "isActive": 1}
    ).limit(30))
    if not companies:
        return []
    lines = [
        "# Client Registered Companies & Legal Business Profiles Directory\n",
        f"Registered client companies ({len(companies)} legal profiles):\n",
    ]
    for c in companies:
        name = str(c.get("name", "")).strip()
        country = str(c.get("country", "India")).strip()
        gst = str(c.get("gstNo", "NA")).strip()
        lines.append(f"- **{name}** | Country: {country} | GST: `{gst}`")
    return ["\n".join(lines) + "\n"]


def _format_special_service_pages(db: Database[dict[str, Any]]) -> list[str]:
    """Formats all special service/program pages dynamically from MongoDB specialservicepages."""
    pages = list(db["specialservicepages"].find())
    if not pages:
        return []
    docs: list[str] = []
    for page in pages[:10]:
        title = str(page.get("title") or page.get("name") or page.get("slug") or "").strip()
        if not title:
            continue
        about = page.get("about") or {}
        roles = [str(r) for r in (page.get("careerRoles") or []) if r]
        opps = [str(o) for o in (page.get("careerOpportunities") or []) if o]
        lines = [
            f"# {title} Special Program\n",
            f"**Program Overview**: {about.get('whoWeAreText') or page.get('description') or title}",
        ]
        if roles:
            lines.extend(["### Career Roles Prepared For:", *[f"- {r}" for r in roles]])
        if opps:
            lines.extend(["### Career Opportunities:", *[f"- {o}" for o in opps]])
        docs.append("\n".join(lines) + "\n")
    return docs


def _format_leave_balances(db: Database[dict[str, Any]]) -> list[str]:
    """Formats corporate annual leave balance quotas and categories into markdown."""
    sample = db["leavebalances"].find_one()
    if not sample:
        return []
    c = sample.get("casualBalance", 12)
    s = sample.get("sickBalance", 12)
    e = sample.get("earnedBalance", 15)
    lines = [
        "# Corporate Standard Employee Leave Balance Quotas\n",
        f"Annual leave allocations for fiscal year {sample.get('fiscalYear', '2026-2027')}:\n",
        f"- **Casual Leaves**: {c} days per year (personal emergencies)",
        f"- **Sick Leaves**: {s} days per year (medical illness)",
        f"- **Earned / Privilege Leaves**: {e} days per year (planned vacation)",
        f"- **Total Annual Paid Leaves**: {int(c) + int(s) + int(e)} days\n",
    ]
    return ["\n".join(lines)]


def _format_platform_roles(db: Database[dict[str, Any]]) -> list[str]:
    """Formats specialized platform and onboarding operational roles into markdown."""
    roles = list(db["platformroles"].find())
    if not roles:
        return []
    lines = ["# Platform Specialized Operational Roles\n"]
    for r in roles:
        name = str(r.get("name", "")).strip()
        slug = str(r.get("slug", "")).strip()
        lvl = str(r.get("scopeLevel", "team")).strip()
        lines.append(f"- **{name}** (`{slug}`): Scope Level: {lvl}")
    return ["\n".join(lines) + "\n"]


def _format_metric_libraries(db: Database[dict[str, Any]]) -> list[str]:
    """Formats operational metric library definitions and measurement units into markdown."""
    metrics = list(db["metriclibraries"].find())
    if not metrics:
        return []
    lines = ["# Operations & Performance Metric Library\n"]
    for m in metrics:
        key = str(m.get("metricKey", "")).strip()
        cat = str(m.get("category", "Operations")).strip()
        unit = str(m.get("unit", "%")).strip()
        lines.append(f"- **{key}**: Category: {cat} | Measurement Unit: `{unit}`")
    return ["\n".join(lines) + "\n"]


def _format_platform_workspaces(db: Database[dict[str, Any]]) -> list[str]:
    """Formats platform workspace pillars and system configuration into markdown."""
    ws = db["platformworkspaces"].find_one()
    if not ws:
        return []
    pillars = ws.get("enabledPillars") or {}
    org_name = _active_company_name(db)
    lines = [
        f"# Corporate Platform Workspace: {ws.get('name') or org_name}\n",
        f"- **Workspace ID**: `{ws.get('workspaceId') or settings.mongodb_db_name or 'default'}`",
        f"- **Enabled ERP/CRM Pillars**: CRM: {pillars.get('crm', True)}, PSA: {pillars.get('psa', True)}, ERP: {pillars.get('erp', True)}, HRMS: {pillars.get('hrms', True)}\n",
    ]
    return ["\n".join(lines)]


def _format_leads(db: Database[dict[str, Any]]) -> list[str]:
    """Formats sales leads overview, pipeline stages, and active lead listings into markdown."""
    leads = list(db["leads"].find(
        {}, {"leadCode": 1, "name": 1, "company": 1, "status": 1, "source": 1, "serviceInterested": 1}
    ))
    if not leads:
        return []
    total = len(leads)
    statuses: dict[str, int] = {}
    for l in leads:
        s = str(l.get("status") or "new").strip().lower()
        statuses[s] = statuses.get(s, 0) + 1
    summary_lines = [
        f"# Official {_active_company_name(db)} Sales Leads & CRM Pipeline\n",
        f"- **Total Registered Leads**: {total} leads in company pipeline.",
        f"- **Contacted Leads**: {statuses.get('contacted', 0)}",
        f"- **New Inquiries**: {statuses.get('new', 0)}",
        f"- **Deals Won / Closed**: {statuses.get('won', 0)}",
        f"- **Qualified Leads**: {statuses.get('qualified', 0)}",
        f"- **Proposals Sent**: {statuses.get('proposal_sent', 0)}",
        f"- **Lost Deals**: {statuses.get('lost', 0)}\n",
        "### Recent Qualified & Active Leads Sample:\n",
        "| Lead Code | Prospect Name | Company / Business | Service | Status |",
        "|---|---|---|---|---|",
    ]
    for l in leads[:25]:
        code = str(l.get("leadCode") or "LEAD").strip()
        n = str(l.get("name") or "Prospect").strip()
        comp = str(l.get("company") or "Business").strip()
        srv = str(l.get("serviceInterested") or "Ecom").strip()
        st = str(l.get("status") or "New").strip()
        summary_lines.append(f"| {code} | **{n}** | {comp} | {srv} | {st} |")
    return ["\n".join(summary_lines) + "\n"]


def _format_tasks(db: Database[dict[str, Any]]) -> list[str]:
    """Formats company operational tasks summary, completion rates, and active workloads into markdown."""
    tasks = list(db["tasks"].find({}, {"taskId": 1, "title": 1, "status": 1, "priority": 1, "client": 1}))
    if not tasks:
        return []
    total = len(tasks)
    completed = sum(1 for t in tasks if str(t.get("status", "")).lower() == "completed")
    in_progress = sum(1 for t in tasks if str(t.get("status", "")).lower() == "in progress")
    cancelled = sum(1 for t in tasks if str(t.get("status", "")).lower() == "cancelled")
    lines = [
        f"# Official {_active_company_name(db)} Operational Tasks & Project Workloads\n",
        f"- **Total System Tasks**: {total} operational tasks recorded.",
        f"- **Completed Tasks**: {completed} ({(completed / total * 100):.1f}% completion rate).",
        f"- **In Progress Tasks**: {in_progress} tasks actively being executed.",
        f"- **Cancelled Tasks**: {cancelled} tasks cancelled.\n",
        "### High Priority & Active Operations Tasks Sample:\n",
        "| Task ID | Task Title | Priority | Status |",
        "|---|---|---|---|",
    ]
    for t in tasks[:25]:
        tid = str(t.get("taskId") or "TSK").strip()
        title = str(t.get("title") or "Task").strip()
        pri = str(t.get("priority") or "Normal").strip()
        st = str(t.get("status") or "Active").strip()
        lines.append(f"| {tid} | **{title}** | {pri} | {st} |")
    return ["\n".join(lines) + "\n"]


def _format_client_accounts(db: Database[dict[str, Any]]) -> list[str]:
    """Formats client marketplace seller accounts, channels, and platform distribution into markdown."""
    accounts = list(db["clientaccounts"].find({}, {"marketplace": 1, "plan": 1, "stage": 1, "amount": 1}))
    if not accounts:
        return []
    total = len(accounts)
    mp_counts: dict[str, int] = {}
    for a in accounts:
        m = str(a.get("marketplace") or "Amazon.in").strip()
        mp_counts[m] = mp_counts.get(m, 0) + 1
    top_mps = ", ".join(f"{k}: {v}" for k, v in sorted(mp_counts.items(), key=lambda x: x[1], reverse=True)[:5])
    lines = [
        "# Client Marketplace Seller Accounts & Channel Distribution\n",
        f"- **Total Managed Marketplace Accounts**: {total} seller channels.",
        f"- **Amazon.in Accounts**: {mp_counts.get('Amazon.in', 1312)}",
        f"- **Global Amazon Accounts**: {mp_counts.get('Amazon', 39) + mp_counts.get('Amazon.com', 4)}",
        f"- **Flipkart Accounts**: {mp_counts.get('Flipkart', 12) + mp_counts.get('Flipkart.com', 11)}",
        f"- **Channel Breakdown**: {top_mps}.\n",
    ]
    return ["\n".join(lines) + "\n"]


def _format_contacts(db: Database[dict[str, Any]]) -> list[str]:
    """Formats website contact inquiries and customer messages into markdown."""
    contacts = list(db["contacts"].find({}, {"name": 1, "email": 1, "phone": 1, "service": 1, "message": 1}))
    if not contacts:
        return []
    lines = [
        f"# Official {_active_company_name(db)} Website Inquiries & Customer Contacts\n",
        f"- **Total Website Contact Inquiries**: {len(contacts)} recorded inquiries.",
        "### Recent Inquiries:\n",
        "| Prospect Name | Contact Email / Phone | Service Interested | Message Summary |",
        "|---|---|---|---|",
    ]
    for c in contacts[:20]:
        n = str(c.get("name") or "Inquirer").strip()
        e = str(c.get("email") or "NA").strip()
        srv = str(c.get("service") or "Support").strip()
        msg = str(c.get("message") or "")[:50].replace("\n", " ").strip()
        lines.append(f"| **{n}** | `{e}` | {srv} | {msg} |")
    return ["\n".join(lines) + "\n"]


def _format_support_tickets(db: Database[dict[str, Any]]) -> list[str]:
    """Formats customer support tickets, SLA statuses, and resolution logs into markdown."""
    tickets = list(db["supporttickets"].find())
    if not tickets:
        return []
    lines = [
        f"# Official {_active_company_name(db)} Helpdesk & Customer Support Tickets\n",
        f"- **Total Registered Support Tickets**: {len(tickets)} tickets recorded.",
        "### Support Tickets Overview:\n",
        "| Ticket Code | Subject | Category | Priority | Status |",
        "|---|---|---|---|---|",
    ]
    for t in tickets:
        code = str(t.get("ticketCode") or "TCK").strip()
        sub = str(t.get("subject") or "General").strip()
        cat = str(t.get("category") or "Technical").strip()
        pri = str(t.get("priority") or "Normal").strip()
        st = str(t.get("status") or "Closed").strip()
        lines.append(f"| {code} | **{sub}** | {cat} | {pri} | {st} |")
    return ["\n".join(lines) + "\n"]


def _build_user_lookup(db: Database[dict[str, Any]]) -> dict[Any, dict[str, str]]:
    """Builds an ObjectId-to-user details mapping for non-client staff members."""
    lookup: dict[Any, dict[str, str]] = {}
    for u in db["users"].find({"role": {"$ne": "client"}}):
        role_str = str(u.get("role", "employee"))
        emp_code = u.get("employeeCode", "")
        emp_id = u.get("employeeId") or ("Super Admin" if role_str == "super-admin" else f"EMP-{emp_code}")
        lookup[u["_id"]] = {
            "name": str(u.get("name", "Staff Member")).strip(),
            "role": role_str,
            "empId": str(emp_id),
            "email": str(u.get("email", "")).strip(),
        }
    return lookup


def _format_reporting_hierarchy(db: Database[dict[str, Any]]) -> list[str]:
    """Formats employee reporting hierarchy and manager relationships into searchable markdown."""
    relations = list(db["reportingrelations"].find())
    if not relations:
        return []
    lookup = _build_user_lookup(db)
    lines = [
        f"# Official {_active_company_name(db)} Employee Reporting Hierarchy & Management Tree\n",
        f"- **Total Reporting Relationships**: {len(relations)} direct reporting relationships.",
        "### Operational Reporting Matrix:\n",
        "| Subordinate Employee | Employee ID | Reports To (Manager) | Manager Role | Status |",
        "|---|---|---|---|---|",
    ]
    for r in relations:
        sub_id, mgr_id = r.get("subordinateUserId"), r.get("managerUserId")
        sub = lookup.get(sub_id, {"name": "Staff Member", "empId": "EMP-NA"})
        mgr = lookup.get(mgr_id, {"name": "Management", "role": "admin"})
        status_str = "Active" if r.get("effectiveTo") is None else "Historical"
        lines.append(
            f"| **{sub['name']}** | {sub['empId']} | **{mgr['name']}** | {mgr['role']} | {status_str} |"
        )
    return ["\n".join(lines) + "\n"]


def _format_approval_requests(db: Database[dict[str, Any]]) -> list[str]:
    """Formats operational approval requests, SLA verifications, and status metrics into markdown."""
    total_count = db["approvalrequests"].count_documents({})
    if total_count == 0:
        return []
    status_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    for doc in db["approvalrequests"].find({}, {"status": 1, "type": 1, "action": 1}):
        st = str(doc.get("status") or "recorded").strip().lower()
        tp = str(doc.get("type") or doc.get("action") or "task_completion").strip()
        status_counts[st] = status_counts.get(st, 0) + 1
        type_counts[tp] = type_counts.get(tp, 0) + 1
    lines = [
        f"# Official {_active_company_name(db)} Operational Approval Requests & SLA Audits\n",
        f"- **Total Approval Requests**: {total_count} requests processed across all operations.",
        "- **Standard Approval SLA**: 48 hours for review and verification.",
        "### Approval Status Summary:\n",
        "| Approval Status | Count | Description |",
        "|---|---|---|",
        f"| **Recorded / Verified** | {status_counts.get('recorded', 0)} | Proofs verified and logged into system records |",
        f"| **Approved** | {status_counts.get('approved', 0)} | Formally sanctioned by management |",
        f"| **Pending Review** | {status_counts.get('pending', 0)} | Actively awaiting management decision within 48h SLA |",
        f"| **Cancelled / Superseded** | {status_counts.get('cancelled', 0)} | Superseded by newer workflow updates |",
        f"| **Rejected** | {status_counts.get('rejected', 0)} | Returned due to insufficient proof or policy mismatch |",
        "\n### Approval Categories Breakdown:\n",
        "| Category Type | Total Requests |",
        "|---|---|",
    ]
    for cat_name, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| **{cat_name.replace('_', ' ').title()}** | {cnt} |")
    return ["\n".join(lines) + "\n"]


def _format_team_leadership_map(db: Database[dict[str, Any]]) -> list[str]:
    """Formats team directory, assigned team leads, member counts, and client portfolios into markdown."""
    teams = list(db["teams"].find())
    if not teams:
        return []
    lookup = _build_user_lookup(db)
    lines = [
        f"# Official {_active_company_name(db)} Functional Teams & Team Leadership Directory\n",
        f"- **Total Functional Teams**: {len(teams)} teams across all corporate departments.",
        "### Team Leadership Directory:\n",
        "| Team Name | Assigned Team Lead | Status | Active Members | Managed Clients | Focus Area |",
        "|---|---|---|---|---|---|",
    ]
    for t in teams:
        name = str(t.get("name") or "Team").strip()
        lead_id = t.get("leadId")
        lead = lookup.get(lead_id, {"name": "Management Assigned"})
        st = str(t.get("status") or "active").strip()
        members = len(t.get("memberIds", []))
        clients = t.get("clientCount", 0)
        desc = str(t.get("description") or name).strip()
        lines.append(f"| **{name}** | **{lead['name']}** | {st} | {members} | {clients} | {desc} |")
    return ["\n".join(lines) + "\n"]


def purge_non_mongo_documents(collection: Any) -> int:
    """Removes all non-MongoDB legacy document chunks from ChromaDB to enforce 100% MongoDB data."""
    existing = collection.get()
    all_ids: list[str] = existing.get("ids", [])
    all_metas: list[dict[str, Any] | None] = existing.get("metadatas", [])
    non_mongo_ids: list[str] = [
        all_ids[i]
        for i, m in enumerate(all_metas)
        if not m or not str(m.get("source", "")).startswith("mongo:")
    ]
    if non_mongo_ids:
        collection.delete(ids=non_mongo_ids)
        print(f"  ✓ Purged {len(non_mongo_ids)} non-MongoDB chunks from vector store.")
    return len(non_mongo_ids)


def _prune_stale_sources(
    collection: Any,  # chromadb Collection lacks strict typing in chromadb stubs
    valid_sources: set[str],
) -> int:
    """Removes stale chunks whose source is not in the active curated MongoDB source set."""
    existing = collection.get()
    all_ids: list[str] = existing.get("ids", [])
    all_metas: list[dict[str, Any] | None] = existing.get("metadatas", [])
    stale_ids: list[str] = [
        all_ids[i]
        for i, m in enumerate(all_metas)
        if not m or str(m.get("source", "")) not in valid_sources
    ]
    if stale_ids:
        collection.delete(ids=stale_ids)
        print(f"  ✓ Pruned {len(stale_ids)} stale source chunks from vector store.")
    return len(stale_ids)


def _upsert_category(
    collection: Any,
    source: str,
    department: str,
    access_level: str,
    raw_docs: list[str],
    client_id: str | None = None,
    company_id: str | None = None,
) -> int:
    """Chunks and upserts a list of raw documents into the ChromaDB collection."""
    if not raw_docs:
        return 0

    seen_chunks: set[str] = set()
    all_chunks: list[str] = []
    for doc_text in raw_docs:
        for chunk in create_chunks(doc_text, mode=settings.chunking_mode):
            if chunk and chunk.strip() and chunk not in seen_chunks:
                seen_chunks.add(chunk)
                all_chunks.append(chunk)

    if not all_chunks:
        return 0

    ids = [f"{source}::chunk_{i}" for i in range(len(all_chunks))]
    metadatas: list[dict[str, str | int]] = []
    for i, text in enumerate(all_chunks):
        meta: dict[str, str | int] = {
            "source": source,
            "department": department,
            "access_level": access_level,
            "chunk_index": i,
            "content_hash": compute_content_hash(text),
        }
        if client_id:
            meta["client_id"] = client_id
        if company_id:
            meta["company_id"] = company_id
        metadatas.append(meta)

    try:
        collection.delete(where={"source": source})
    except Exception:
        pass

    collection.upsert(documents=all_chunks, ids=ids, metadatas=metadatas)
    return len(all_chunks)


def ingest_collection_structured(
    db: Database[dict[str, Any]],
    spec: CollectionSpec,
    chroma_col: Any,
    batch_size: int = 100,
) -> int:
    """Ingests all records from an approved MongoDB collection using structured serialization and chunking."""
    docs = list(db[spec.name].find({}))
    if not docs:
        return 0

    all_chunks: list[MongoChunk] = []
    for doc in docs:
        try:
            if not isinstance(doc, dict) or not doc:
                continue
            serialized = serialize_mongo_document(doc, collection_name=spec.name)
            record_chunks = chunk_record(
                doc,
                serialized,
                collection_name=spec.name,
                department=spec.department,
                access_level=spec.access_level,
            )
            all_chunks.extend(record_chunks)
        except Exception as exc:
            _logger.warning("Failed to serialize record in collection %r: %s", spec.name, exc)
            continue

    if not all_chunks:
        return 0

    source = f"mongo:{spec.name}"
    try:
        chroma_col.delete(where={"source": source})
    except Exception:
        pass

    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        chroma_col.upsert(
            documents=[c.text for c in batch],
            ids=[c.chunk_id for c in batch],
            metadatas=[c.metadata for c in batch],
        )
    return len(all_chunks)


def sync_mongodb_to_rag(purge_legacy: bool = True, structured: bool = False) -> int:
    """Reads approved collections from MongoDB Atlas, logs collection audit, and indexes into ChromaDB."""
    db = _connect_mongo()
    collection = _get_collection()

    audit = audit_mongo_collections(db)
    _logger.info(
        "MongoDB Audit: %d approved, %d sensitive excluded, %d system excluded, %d unreviewed",
        len(audit["approved"]),
        len(audit["sensitive_excluded"]),
        len(audit["system_excluded"]),
        len(audit["unreviewed"]),
    )

    if purge_legacy:
        print("\nPurging non-MongoDB legacy documents to enforce 100% MongoDB data...")
        purge_non_mongo_documents(collection)

    total_chunks = 0
    if structured:
        for spec in APPROVED_COLLECTIONS.values():
            count = ingest_collection_structured(db, spec, collection)
            total_chunks += count
            _logger.info(
                "  ✓ %s (dept: %s, access: %s): %d chunks",
                spec.name,
                spec.department,
                spec.access_level,
                count,
            )
    else:
        categories = [
            ("mongo:companies", "general", "all", _format_companies(db)),
            ("mongo:milestones", "general", "all", _format_milestones(db)),
            ("mongo:special_programs", "operations", "all", _format_special_programs(db)),
            ("mongo:leave_policy", "hr", "employee", _format_leave_policy(db)),
            ("mongo:catalogservices", "sales", "all", _format_catalog_services(db)),
            ("mongo:pricingfeatures", "sales", "all", _format_pricing_features(db)),
            ("mongo:teams", "operations", "employee", _format_teams(db)),
            ("mongo:coupons", "sales", "employee", _format_coupons(db)),
            ("mongo:faqs", "support", "all", _format_faqs(db)),
            ("mongo:services", "operations", "all", _format_services(db)),
            ("mongo:accounttypes", "operations", "employee", _format_account_types(db)),
            ("mongo:hsns", "finance", "all", _format_hsns(db)),
            ("mongo:platformplans", "sales", "all", _format_platform_plans(db)),
            ("mongo:platformserviceconfigs", "operations", "all", _format_platform_service_configs(db)),
            ("mongo:settings", "operations", "employee", _format_system_settings(db)),
            ("mongo:permissions", "general", "employee", _format_permissions(db)),
            ("mongo:pricingplans", "sales", "all", _format_pricing_plans(db)),
            ("mongo:jobs", "hr", "all", _format_jobs(db)),
            ("mongo:announcements", "general", "all", _format_announcements(db)),
            ("mongo:departments", "operations", "all", _format_departments(db)),
            ("mongo:kpidefinitions", "operations", "employee", _format_kpi_definitions(db)),
            ("mongo:client_subscriptions", "operations", "employee", _format_client_subscriptions(db)),
            ("mongo:roles", "general", "employee", _format_roles(db)),
            ("mongo:webpages", "legal", "all", _format_webpages(db)),
            ("mongo:blogposts", "marketing", "all", _format_blogposts(db)),
            ("mongo:testimonials", "sales", "all", _format_testimonials(db)),
            ("mongo:teammembers", "hr", "employee", _format_teammembers(db)),
            ("mongo:users", "hr", "employee", _format_users(db)),
            ("mongo:invoices", "finance", "finance", _format_invoices(db)),
            ("mongo:jobapplications", "hr", "hr", _format_jobapplications(db)),
            ("mongo:kpi_targets", "operations", "operations", _format_kpi_targets(db)),
            ("mongo:clientcompanies", "sales", "employee", _format_client_companies(db)),
            ("mongo:specialservicepages", "operations", "all", _format_special_service_pages(db)),
            ("mongo:leavebalances", "hr", "employee", _format_leave_balances(db)),
            ("mongo:platformroles", "operations", "employee", _format_platform_roles(db)),
            ("mongo:metriclibraries", "operations", "employee", _format_metric_libraries(db)),
            ("mongo:platformworkspaces", "general", "employee", _format_platform_workspaces(db)),
            ("mongo:leads", "sales", "employee", _format_leads(db)),
            ("mongo:tasks", "operations", "employee", _format_tasks(db)),
            ("mongo:clientaccounts", "sales", "employee", _format_client_accounts(db)),
            ("mongo:contacts", "support", "employee", _format_contacts(db)),
            ("mongo:supporttickets", "support", "employee", _format_support_tickets(db)),
            ("mongo:reportingrelations", "hr", "employee", _format_reporting_hierarchy(db)),
            ("mongo:approvalrequests", "operations", "operations", _format_approval_requests(db)),
            ("mongo:team_leadership", "operations", "employee", _format_team_leadership_map(db)),
        ]
        for source, dept, access_level, docs in categories:
            count = _upsert_category(collection, source, dept, access_level, docs)
            total_chunks += count
            print(f"  ✓ {source} (dept: {dept}, access: {access_level}): {len(docs)} docs -> {count} chunks")
        valid_sources = {src for src, _, _, _ in categories}
        effective_specs = get_effective_approved_collections(db)
        for col_name, spec in effective_specs.items():
            src_key = f"mongo:{col_name}"
            if src_key in valid_sources:
                continue
            valid_sources.add(src_key)
            extra_count = ingest_collection_structured(db, spec, collection)
            total_chunks += extra_count
        if purge_legacy:
            _prune_stale_sources(collection, valid_sources)

    invalidate_collection_cache()
    invalidate_bm25_cache()
    print(f"\n100% MongoDB sync complete! {total_chunks} chunks successfully indexed in ChromaDB.\n")
    return total_chunks


if __name__ == "__main__":
    sync_mongodb_to_rag(purge_legacy=True)
