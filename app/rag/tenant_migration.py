"""Tenant relationship resolver, dry-run migration audit, staging backfill, and ChromaDB readiness checks."""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any  # Dynamic BSON/MongoDB and ChromaDB metadata records

from bson import json_util
from pymongo import UpdateOne
from pymongo.database import Database

from app.config import settings, validate_staging_isolation_environment
from app.rag.mongo_catalog import APPROVED_COLLECTIONS
from app.rag.mongo_serializer import extract_record_identifier, normalize_bson_value

_logger = logging.getLogger("chatbot.rag.tenant_migration")

GLOBAL_TENANT_SCOPE: str = "__global__"
PRODUCTION_DB_NAMES: frozenset[str] = frozenset({
    "fakhri2_0",
    "fakhri2.0",
    "fakhri",
    "prod",
    "production",
    "fakhri-original-backup",
})

MANUAL_REVIEW_COLLECTIONS: frozenset[str] = frozenset({
    "clientsettings",
    "orgversions",
    "kpiperiods",
    "scoresnapshots",
    "teammembers",
    "jobapplications",
    "contacts",
})

GLOBAL_CATALOG_COLLECTIONS: frozenset[str] = frozenset({
    "accounttypes",
    "announcements",
    "blogposts",
    "catalogservices",
    "companies",
    "coupons",
    "faqs",
    "hsns",
    "jobs",
    "milestones",
    "orgroletemplates",
    "permissions",
    "platformplans",
    "platformserviceconfigs",
    "pricingfeatures",
    "pricingplans",
    "roles",
    "services",
    "settings",
    "specialservicepages",
    "testimonials",
    "webpages",
})


@dataclass(frozen=True)
class TenantResolution:
    """Resolved tenant company_id and client_id for a single record without guessing."""

    status: str  # mapped | missing | ambiguous | invalid | global_shared
    company_id: str | None = None
    client_id: str | None = None
    reason: str = ""
    via: str = ""


def _norm_id(val: object) -> str | None:
    """Normalizes BSON ObjectId/string identifiers to trimmed non-empty strings."""
    if val in (None, ""):
        return None
    if isinstance(val, (dict, list)):
        return None
    s = str(normalize_bson_value(val)).strip()
    return s or None


def _is_malformed_scalar(doc: dict[str, Any], field_name: str) -> bool:
    """Returns True if an explicit tenant field exists with non-scalar malformed value."""
    if field_name not in doc or doc[field_name] is None:
        return False
    val = doc[field_name]
    if isinstance(val, (dict, list)):
        return True
    return isinstance(val, str) and not val.strip()


def _safe_find(
    db: Database[dict[str, Any]],
    col_name: str,
    query: dict[str, Any] | None = None,
    proj: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Safely fetches documents from MongoDB or mock DB collections without crashing on missing tables."""
    try:
        cur = db[col_name].find(query or {}, proj)
        return [d for d in cur if isinstance(d, dict)]
    except Exception:
        return []


def _index_users(
    db: Database[dict[str, Any]],
) -> tuple[dict[str, str], set[str], dict[str, tuple[str, str, bool]], set[str], dict[str, set[str]]]:
    """Indexes verified user workspaceId values, unambiguous emails, and user department usage."""
    user_ws: dict[str, str] = {}
    client_users: set[str] = set()
    email_map: dict[str, tuple[str, str, bool]] = {}
    ambiguous_emails: set[str] = set()
    dept_candidates: dict[str, set[str]] = {}
    proj = {"_id": 1, "workspaceId": 1, "companyId": 1, "company_id": 1, "role": 1, "email": 1, "departmentId": 1}
    for u in _safe_find(db, "users", {}, proj):
        uid = _norm_id(u.get("_id"))
        ws = _norm_id(u.get("workspaceId") or u.get("company_id") or u.get("companyId"))
        is_client = str(u.get("role") or "").strip().lower() == "client"
        if uid and is_client:
            client_users.add(uid)
        if uid and ws:
            user_ws[uid] = ws
            if did := _norm_id(u.get("departmentId")):
                dept_candidates.setdefault(did, set()).add(ws)
        em = str(u.get("email") or "").strip().lower()
        if em and uid and ws and em not in ambiguous_emails:
            prev = email_map.get(em)
            if prev is not None and prev[1] != ws:
                email_map.pop(em, None)
                ambiguous_emails.add(em)
            else:
                email_map[em] = (uid, ws, is_client)
    return user_ws, client_users, email_map, ambiguous_emails, dept_candidates


def _index_client_entities(
    db: Database[dict[str, Any]],
    user_ws: dict[str, str],
    dept_candidates: dict[str, set[str]],
) -> tuple[set[str], dict[str, tuple[str | None, str | None]], dict[str, tuple[str | None, str | None]]]:
    """Indexes clientcompanies and clientaccounts relationships to users without overwriting client company IDs."""
    cc_ids: set[str] = set()
    cc_owner: dict[str, tuple[str | None, str | None]] = {}
    for cc in _safe_find(db, "clientcompanies", {}, {"_id": 1, "clientId": 1}):
        ccid = _norm_id(cc.get("_id"))
        cid = _norm_id(cc.get("clientId"))
        if ccid:
            cc_ids.add(ccid)
            cc_owner[ccid] = (cid, user_ws.get(cid) if cid else None)

    acc_owner: dict[str, tuple[str | None, str | None]] = {}
    for ca in _safe_find(db, "clientaccounts", {}, {"_id": 1, "clientId": 1, "companyId": 1, "workspaceId": 1, "departmentIds": 1}):
        aid = _norm_id(ca.get("_id"))
        cid = _norm_id(ca.get("clientId"))
        raw_co = _norm_id(ca.get("companyId"))
        ws = _norm_id(ca.get("workspaceId")) or (user_ws.get(cid) if cid else None)
        if not ws and raw_co and raw_co in cc_owner:
            cc_cid, ws = cc_owner[raw_co]
            cid = cid or cc_cid
        if aid:
            acc_owner[aid] = (cid, ws)
        if ws and isinstance(ca.get("departmentIds"), list):
            for dep_ref in ca["departmentIds"]:
                if did := _norm_id(dep_ref):
                    dept_candidates.setdefault(did, set()).add(ws)
    return cc_ids, cc_owner, acc_owner


def _resolve_unique_ws(candidates: set[str]) -> tuple[str | None, bool]:
    """Returns unique workspaceId or marks multi-workspace candidate sets as ambiguous."""
    if len(candidates) == 1:
        return next(iter(candidates)), False
    return None, len(candidates) > 1


def _index_teams_and_departments(
    db: Database[dict[str, Any]],
    user_ws: dict[str, str],
    seed_dept_candidates: dict[str, set[str]],
) -> tuple[dict[str, str], set[str], dict[str, str], set[str]]:
    """Indexes verified workspace ownership across teams and departments."""
    team_ws: dict[str, str] = {}
    amb_teams: set[str] = set()
    dept_candidates = {k: set(v) for k, v in seed_dept_candidates.items()}
    for t in _safe_find(db, "teams", {}, {"_id": 1, "leadId": 1, "memberIds": 1, "departmentId": 1, "createdBy": 1}):
        tid = _norm_id(t.get("_id"))
        ws_set: set[str] = {user_ws[nu] for uid in [t.get("leadId"), t.get("createdBy"), *(t.get("memberIds") or [])] if (nu := _norm_id(uid)) and nu in user_ws}
        uniq, amb = _resolve_unique_ws(ws_set)
        if tid and amb:
            amb_teams.add(tid)
        elif tid and uniq:
            team_ws[tid] = uniq
        if (did := _norm_id(t.get("departmentId"))) and ws_set:
            dept_candidates.setdefault(did, set()).update(ws_set)

    dept_ws: dict[str, str] = {}
    amb_depts: set[str] = set()
    for d in _safe_find(db, "departments", {}, {"_id": 1, "createdBy": 1}):
        if not (did := _norm_id(d.get("_id"))):
            continue
        ws_set = set(dept_candidates.get(did, set()))
        if (cby := _norm_id(d.get("createdBy"))) and cby in user_ws:
            ws_set.add(user_ws[cby])
        uniq, amb = _resolve_unique_ws(ws_set)
        if amb:
            amb_depts.add(did)
        elif uniq:
            dept_ws[did] = uniq
    return team_ws, amb_teams, dept_ws, amb_depts


def _index_assignments_and_kpi_defs(
    db: Database[dict[str, Any]],
    user_ws: dict[str, str],
    team_ws: dict[str, str],
    dept_ws: dict[str, str],
) -> tuple[dict[str, str], set[str], dict[str, str], set[str]]:
    """Indexes KPI assignment workspaces including sourceAssignmentId chains and KPI definition usage."""
    assign_ws: dict[str, str] = {}
    amb_assign: set[str] = set()
    pending_sources: list[tuple[str, str]] = []
    def_candidates: dict[str, set[str]] = {}

    for ka in _safe_find(db, "kpiassignments", {}, {"_id": 1, "createdBy": 1, "scopeType": 1, "scopeId": 1, "sourceAssignmentId": 1, "kpiDefinitionId": 1}):
        if not (kaid := _norm_id(ka.get("_id"))):
            continue
        ws_set: set[str] = set()
        if (cby := _norm_id(ka.get("createdBy"))) and cby in user_ws:
            ws_set.add(user_ws[cby])
        st, sid = str(ka.get("scopeType") or "").lower(), _norm_id(ka.get("scopeId"))
        if sid:
            src_map = {"user": user_ws, "team": team_ws, "department": dept_ws}.get(st, {})
            if sid in src_map:
                ws_set.add(src_map[sid])
        uniq, amb = _resolve_unique_ws(ws_set)
        if amb:
            amb_assign.add(kaid)
        elif uniq:
            assign_ws[kaid] = uniq
            if kd := _norm_id(ka.get("kpiDefinitionId")):
                def_candidates.setdefault(kd, set()).add(uniq)
        elif src_id := _norm_id(ka.get("sourceAssignmentId")):
            pending_sources.append((kaid, src_id))

    for kaid, src_id in pending_sources:
        if src_id in amb_assign:
            amb_assign.add(kaid)
        elif src_id in assign_ws:
            assign_ws[kaid] = assign_ws[src_id]

    for kt in _safe_find(db, "kpitargets", {}, {"kpiDefinitionId": 1, "approvedBy": 1, "assignedBy": 1, "scopeType": 1, "scopeId": 1}):
        kd = _norm_id(kt.get("kpiDefinitionId"))
        if not kd:
            continue
        for uf in (kt.get("approvedBy"), kt.get("assignedBy")):
            if (nu := _norm_id(uf)) and nu in user_ws:
                def_candidates.setdefault(kd, set()).add(user_ws[nu])
        if str(kt.get("scopeType") or "").lower() == "user" and (su := _norm_id(kt.get("scopeId"))) in user_ws:
            def_candidates.setdefault(kd, set()).add(user_ws[su])

    kpi_def_ws: dict[str, str] = {}
    amb_kpi_defs: set[str] = set()
    for kd, ws_set in def_candidates.items():
        uniq, amb = _resolve_unique_ws(ws_set)
        if amb:
            amb_kpi_defs.add(kd)
        elif uniq:
            kpi_def_ws[kd] = uniq
    return assign_ws, amb_assign, kpi_def_ws, amb_kpi_defs


def _index_tasks(db: Database[dict[str, Any]], user_ws: dict[str, str]) -> tuple[dict[str, str], set[str]]:
    """Indexes non-cyclic task workspace attribution via explicit field, client.id, and assignee.id."""
    task_ws: dict[str, str] = {}
    amb_tasks: set[str] = set()
    for t in _safe_find(db, "tasks", {}, {"_id": 1, "workspaceId": 1, "companyId": 1, "client": 1, "assignee": 1}):
        if not (tid := _norm_id(t.get("_id"))):
            continue
        ws_set: set[str] = set()
        if expl := _norm_id(t.get("workspaceId") or t.get("companyId")):
            ws_set.add(expl)
        for sub_key in ("client", "assignee"):
            if isinstance(t.get(sub_key), dict) and (uid := _norm_id(t[sub_key].get("id") or t[sub_key].get("_id"))):
                if uid in user_ws:
                    ws_set.add(user_ws[uid])
        uniq, amb = _resolve_unique_ws(ws_set)
        if amb:
            amb_tasks.add(tid)
        elif uniq:
            task_ws[tid] = uniq
    return task_ws, amb_tasks


@dataclass
class TenantLookupIndex:
    """Verified cross-collection relationship index used for non-guessing tenant attribution."""

    workspaces: set[str] = field(default_factory=set)
    user_ws: dict[str, str] = field(default_factory=dict)
    client_users: set[str] = field(default_factory=set)
    unique_email_user: dict[str, tuple[str, str, bool]] = field(default_factory=dict)
    ambiguous_emails: set[str] = field(default_factory=set)
    client_company_ids: set[str] = field(default_factory=set)
    client_company_owner: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)
    account_owner: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)
    team_ws: dict[str, str] = field(default_factory=dict)
    ambiguous_teams: set[str] = field(default_factory=set)
    dept_ws: dict[str, str] = field(default_factory=dict)
    ambiguous_depts: set[str] = field(default_factory=set)
    assignment_ws: dict[str, str] = field(default_factory=dict)
    ambiguous_assignments: set[str] = field(default_factory=set)
    kpi_def_ws: dict[str, str] = field(default_factory=dict)
    ambiguous_kpi_defs: set[str] = field(default_factory=set)
    task_ws: dict[str, str] = field(default_factory=dict)
    ambiguous_tasks: set[str] = field(default_factory=set)
    sub_inv_owner: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)

    @classmethod
    def from_database(cls, db: Database[dict[str, Any]]) -> TenantLookupIndex:
        """Builds a read-only TenantLookupIndex from verified MongoDB collections."""
        workspaces: set[str] = set()
        for pw in _safe_find(db, "platformworkspaces", {}, {"workspaceId": 1, "_id": 1}):
            if wid := _norm_id(pw.get("workspaceId")):
                workspaces.add(wid)
        user_ws, client_users, email_map, amb_emails, dept_cands = _index_users(db)
        workspaces.update(user_ws.values())
        cc_ids, cc_owner, acc_owner = _index_client_entities(db, user_ws, dept_cands)
        team_ws, amb_teams, dept_ws, amb_depts = _index_teams_and_departments(db, user_ws, dept_cands)
        assign_ws, amb_assign, kpi_def_ws, amb_kpi_defs = _index_assignments_and_kpi_defs(db, user_ws, team_ws, dept_ws)
        task_ws, amb_tasks = _index_tasks(db, user_ws)

        sub_inv_owner: dict[str, tuple[str | None, str | None]] = {}
        for ev in _safe_find(db, "subscriptionevents", {"invoiceId": {"$ne": None}}, {"invoiceId": 1, "clientId": 1}):
            iid, cid = _norm_id(ev.get("invoiceId")), _norm_id(ev.get("clientId"))
            if iid:
                sub_inv_owner[iid] = (cid, user_ws.get(cid) if cid else None)

        return cls(
            workspaces=workspaces,
            user_ws=user_ws,
            client_users=client_users,
            unique_email_user=email_map,
            ambiguous_emails=amb_emails,
            client_company_ids=cc_ids,
            client_company_owner=cc_owner,
            account_owner=acc_owner,
            team_ws=team_ws,
            ambiguous_teams=amb_teams,
            dept_ws=dept_ws,
            ambiguous_depts=amb_depts,
            assignment_ws=assign_ws,
            ambiguous_assignments=amb_assign,
            kpi_def_ws=kpi_def_ws,
            ambiguous_kpi_defs=amb_kpi_defs,
            task_ws=task_ws,
            ambiguous_tasks=amb_tasks,
            sub_inv_owner=sub_inv_owner,
        )


def _extract_client_id(
    doc: dict[str, Any],
    collection_name: str,
    index: TenantLookupIndex | None,
) -> str | None:
    """Extracts verified client_id across top-level, nested client objects, and FK maps."""
    raw = doc.get("clientId") or doc.get("client_id") or doc.get("convertedClientId")
    if raw is None and isinstance(doc.get("client"), dict):
        raw = doc["client"].get("id") or doc["client"].get("_id")
    elif raw is None and doc.get("client") is not None and not isinstance(doc.get("client"), (dict, list)):
        raw = doc.get("client")
    if raw is None and collection_name == "users" and str(doc.get("role") or "").lower() == "client":
        raw = doc.get("_id")
    cid = _norm_id(raw)
    if cid or index is None:
        return cid

    if acc_id := _norm_id(doc.get("accountId") or doc.get("clientAccountId")):
        acc_cid, _ = index.account_owner.get(acc_id, (None, None))
        if acc_cid:
            return acc_cid
    if isinstance(doc.get("client"), dict):
        em = str(doc["client"].get("email") or "").strip().lower()
        if em in index.unique_email_user and index.unique_email_user[em][2]:
            return index.unique_email_user[em][0]
    if collection_name == "invoices" and (iid := _norm_id(doc.get("_id"))):
        inv_cid, _ = index.sub_inv_owner.get(iid, (None, None))
        if inv_cid:
            return inv_cid
    return None


def _collect_secondary_fk_candidates(
    doc: dict[str, Any],
    collection_name: str,
    index: TenantLookupIndex,
    candidates: set[str],
    vias: list[str],
) -> tuple[bool, str]:
    """Resolves verified secondary FKs across teams, approvals, KPIs, departments, and clientaccounts."""
    if tid := _norm_id(doc.get("teamId")):
        if tid in index.ambiguous_teams:
            return True, "ambiguous_teamId"
        if tid in index.team_ws:
            candidates.add(index.team_ws[tid])
            vias.append("teamId->teams")

    if collection_name == "clientaccounts" and isinstance(doc.get("attribution"), list):
        for entry in doc["attribution"]:
            if not isinstance(entry, dict):
                continue
            if (uid := _norm_id(entry.get("userId"))) and uid in index.user_ws:
                candidates.add(index.user_ws[uid])
                vias.append("attribution.userId->users")
            if (did := _norm_id(entry.get("departmentId"))) and did in index.dept_ws:
                candidates.add(index.dept_ws[did])
                vias.append("attribution.departmentId->departments")

    if collection_name == "approvalrequests" and isinstance(doc.get("ref"), dict):
        if str(doc["ref"].get("model") or "").strip().lower() == "task" and (rtid := _norm_id(doc["ref"].get("id"))):
            if rtid in index.ambiguous_tasks:
                return True, "ambiguous_approval_ref_task"
            if rtid in index.task_ws:
                candidates.add(index.task_ws[rtid])
                vias.append("ref.id->tasks")

    if collection_name == "kpiassignments" and (src_id := _norm_id(doc.get("sourceAssignmentId"))):
        if src_id in index.ambiguous_assignments:
            return True, "ambiguous_sourceAssignmentId"
        if src_id in index.assignment_ws:
            candidates.add(index.assignment_ws[src_id])
            vias.append("sourceAssignmentId->kpiassignments")

    if collection_name in ("departments", "kpidefinitions") and (rec_id := _norm_id(doc.get("_id"))):
        amb_set = index.ambiguous_depts if collection_name == "departments" else index.ambiguous_kpi_defs
        ws_map = index.dept_ws if collection_name == "departments" else index.kpi_def_ws
        if rec_id in amb_set:
            return True, f"ambiguous_{collection_name}_usage"
        if rec_id in ws_map:
            candidates.add(ws_map[rec_id])
            vias.append(f"{collection_name}_usage")
    return False, ""


def _collect_fk_workspace_candidates(
    doc: dict[str, Any],
    collection_name: str,
    client_id: str | None,
    index: TenantLookupIndex,
) -> tuple[set[str], bool, str]:
    """Resolves verified candidate workspaces via user, client, account, team, and scope FKs."""
    candidates: set[str] = set()
    vias: list[str] = []

    if client_id and client_id in index.user_ws:
        candidates.add(index.user_ws[client_id])
        vias.append("clientId->users")

    raw_co = _norm_id(doc.get("companyId"))
    if raw_co and raw_co in index.client_company_owner:
        _, ws = index.client_company_owner[raw_co]
        if ws:
            candidates.add(ws)
            vias.append("companyId(clientCompany)->users")

    user_ref_fields = (
        "userId", "assignedTo", "requestedBy", "subjectUserId", "decidedBy",
        "createdBy", "setBy", "computedBy", "authorId", "leadId", "user",
        "managerId", "approvedBy", "assignedBy", "fakhriUserId",
    )
    for uf in user_ref_fields:
        if (uid := _norm_id(doc.get(uf))) and uid in index.user_ws:
            candidates.add(index.user_ws[uid])
            vias.append(f"{uf}->users")

    if isinstance(doc.get("assignee"), dict) and (asg_id := _norm_id(doc["assignee"].get("id"))):
        if asg_id in index.user_ws:
            candidates.add(index.user_ws[asg_id])
            vias.append("assignee.id->users")

    if isinstance(doc.get("memberIds"), list):
        for m in doc["memberIds"]:
            if (mid := _norm_id(m)) and mid in index.user_ws:
                candidates.add(index.user_ws[mid])
                vias.append("memberIds->users")

    if acc_id := _norm_id(doc.get("accountId") or doc.get("clientAccountId")):
        _, aws = index.account_owner.get(acc_id, (None, None))
        if aws:
            candidates.add(aws)
            vias.append("accountId->clientaccounts")

    if collection_name == "invoices" and (iid := _norm_id(doc.get("_id"))):
        _, iws = index.sub_inv_owner.get(iid, (None, None))
        if iws:
            candidates.add(iws)
            vias.append("subscriptionevents.invoiceId")

    em_obj = doc.get("client") if isinstance(doc.get("client"), dict) else doc
    em = str(em_obj.get("email") or "").strip().lower()
    if em:
        if em in index.ambiguous_emails:
            return candidates, True, "ambiguous_email"
        if em in index.unique_email_user:
            candidates.add(index.unique_email_user[em][1])
            vias.append("email->users")

    if did := _norm_id(doc.get("departmentId")):
        if did in index.ambiguous_depts:
            return candidates, True, "ambiguous_departmentId"
        if did in index.dept_ws:
            candidates.add(index.dept_ws[did])
            vias.append("departmentId->departments")

    st = str(doc.get("scopeType") or "").strip().lower()
    if sid := _norm_id(doc.get("scopeId")):
        if st == "user" and sid in index.user_ws:
            candidates.add(index.user_ws[sid])
            vias.append("scopeId(user)")
        elif st == "team":
            if sid in index.ambiguous_teams:
                return candidates, True, "ambiguous_scope_team"
            if sid in index.team_ws:
                candidates.add(index.team_ws[sid])
                vias.append("scopeId(team)")
        elif st == "department":
            if sid in index.ambiguous_depts:
                return candidates, True, "ambiguous_scope_dept"
            if sid in index.dept_ws:
                candidates.add(index.dept_ws[sid])
                vias.append("scopeId(department)")

    if kaid := _norm_id(doc.get("kpiAssignmentId")):
        if kaid in index.ambiguous_assignments:
            return candidates, True, "ambiguous_kpiAssignmentId"
        if kaid in index.assignment_ws:
            candidates.add(index.assignment_ws[kaid])
            vias.append("kpiAssignmentId")

    sec_amb, sec_reason = _collect_secondary_fk_candidates(doc, collection_name, index, candidates, vias)
    if sec_amb:
        return candidates, True, sec_reason
    return candidates, False, ",".join(dict.fromkeys(vias))


def resolve_record_tenant(
    doc: dict[str, Any],
    collection_name: str,
    index: TenantLookupIndex | None = None,
) -> TenantResolution:
    """Resolves canonical tenant company_id and client_id for one record without guessing."""
    for f in ("company_id", "workspaceId", "tenantId"):
        if _is_malformed_scalar(doc, f):
            return TenantResolution(status="invalid", reason=f"Malformed {f}")

    cid = _extract_client_id(doc, collection_name, index)
    raw_co = _norm_id(doc.get("companyId"))
    is_client_company_ref = bool(index and raw_co and raw_co in index.client_company_ids)
    explicit_tenant = _norm_id(doc.get("workspaceId") or doc.get("company_id") or doc.get("tenantId"))
    if not explicit_tenant and raw_co and not is_client_company_ref:
        if not (index is not None and collection_name == "clientaccounts"):
            explicit_tenant = raw_co
    if not explicit_tenant and isinstance(doc.get("client"), dict):
        cl_co = _norm_id(doc["client"].get("companyId"))
        if cl_co and not (index and cl_co in index.client_company_ids):
            explicit_tenant = cl_co

    if index is None:
        if explicit_tenant:
            return TenantResolution(status="mapped", company_id=explicit_tenant, client_id=cid, via="explicit")
        if collection_name in GLOBAL_CATALOG_COLLECTIONS:
            return TenantResolution(status="global_shared", client_id=cid, reason="shared_catalog")
        return TenantResolution(status="missing", client_id=cid, reason="no_tenant_field")

    fk_candidates, is_ambiguous, via = _collect_fk_workspace_candidates(doc, collection_name, cid, index)
    if is_ambiguous or len(fk_candidates) > 1:
        return TenantResolution(status="ambiguous", client_id=cid, reason=via or "multiple_tenant_paths")
    if explicit_tenant and fk_candidates and explicit_tenant not in fk_candidates:
        return TenantResolution(status="invalid", client_id=cid, reason="explicit_vs_fk_mismatch")
    if explicit_tenant:
        return TenantResolution(status="mapped", company_id=explicit_tenant, client_id=cid, via="explicit")
    if len(fk_candidates) == 1:
        return TenantResolution(status="mapped", company_id=next(iter(fk_candidates)), client_id=cid, via=via)
    if collection_name in GLOBAL_CATALOG_COLLECTIONS:
        return TenantResolution(status="global_shared", client_id=cid, reason="shared_catalog")
    return TenantResolution(status="missing", client_id=cid, reason="unresolved_tenant_relationship")


def classify_migration_record(
    doc: dict[str, Any],
    collection_name: str,
    res: TenantResolution,
) -> str:
    """Classifies a resolved record into already_mapped, safely_mappable, global_shared, requires_manual_review, or unresolved."""
    if res.status == "global_shared":
        return "global_shared"
    if res.status == "mapped":
        has_ws = bool(_norm_id(doc.get("workspaceId")))
        return "already_mapped" if has_ws else "safely_mappable"
    if res.status in ("ambiguous", "invalid"):
        return "unresolved"
    if collection_name in MANUAL_REVIEW_COLLECTIONS:
        return "requires_manual_review"
    if collection_name == "leads" and str(doc.get("source") or "").strip().lower() == "website":
        return "requires_manual_review"
    return "unresolved"


def audit_chroma_tenant_metadata(chroma_col: Any) -> dict[str, Any]:
    """Audits ChromaDB collection metadata distinguishing tenant-scoped, __global__ catalog, and missing chunks."""
    total = chroma_col.count()
    if total == 0:
        return {
            "collection": getattr(chroma_col, "name", "unknown"),
            "total_chunks": 0,
            "with_company_id": 0,
            "global_shared_chunks": 0,
            "invalid_global_chunks": 0,
            "missing_company_id": 0,
            "with_client_id": 0,
            "legacy_non_mongo_chunks": 0,
        }
    data = chroma_col.get(include=["metadatas"], limit=total)
    metas = data.get("metadatas") or []
    with_co, global_shared, invalid_global, with_cl, legacy = 0, 0, 0, 0, 0
    for m in metas:
        if not isinstance(m, dict):
            continue
        co = str(m.get("company_id") or "").strip()
        col_src = str(m.get("collection_name") or "").strip()
        if not str(m.get("source") or "").startswith("mongo:"):
            legacy += 1
        if str(m.get("client_id") or "").strip():
            with_cl += 1
        if co == GLOBAL_TENANT_SCOPE:
            if col_src in GLOBAL_CATALOG_COLLECTIONS:
                global_shared += 1
            else:
                invalid_global += 1
        elif co:
            with_co += 1
    missing = len(metas) - with_co - global_shared - invalid_global
    return {
        "collection": getattr(chroma_col, "name", "unknown"),
        "total_chunks": len(metas),
        "with_company_id": with_co,
        "global_shared_chunks": global_shared,
        "invalid_global_chunks": invalid_global,
        "missing_company_id": missing,
        "with_client_id": with_cl,
        "legacy_non_mongo_chunks": legacy,
    }


def run_tenant_migration_dry_run(
    db: Database[dict[str, Any]] | None = None,
    chroma_col: Any | None = None,
) -> dict[str, Any]:
    """Runs read-only dry-run audit classifying records as mapped, missing, ambiguous, or invalid."""
    active_db = db
    if active_db is None:
        from app.rag.mongo_ingest import _connect_mongo  # noqa: PLC0415

        try:
            active_db = _connect_mongo()
            active_db.command("ping")
        except Exception as exc:
            return {"status": "NOT TESTED", "reachable": False, "error": type(exc).__name__, "strict_isolation_safe_to_enable": False}

    index = TenantLookupIndex.from_database(active_db)
    totals = {"mapped": 0, "missing": 0, "ambiguous": 0, "invalid": 0, "global_shared": 0}
    review_totals = {"already_mapped": 0, "safely_mappable": 0, "global_shared": 0, "requires_manual_review": 0, "unresolved": 0}
    per_collection: dict[str, dict[str, Any]] = {}

    for col_name in sorted(APPROVED_COLLECTIONS.keys()):
        counts = {"total": 0, "mapped": 0, "missing": 0, "ambiguous": 0, "invalid": 0, "global_shared": 0}
        bucket_counts = {"already_mapped": 0, "safely_mappable": 0, "global_shared": 0, "requires_manual_review": 0, "unresolved": 0}
        samples: dict[str, list[str]] = {"missing": [], "ambiguous": [], "invalid": []}
        for doc in active_db[col_name].find({}):
            if not isinstance(doc, dict):
                continue
            counts["total"] += 1
            res = resolve_record_tenant(doc, col_name, index=index)
            counts[res.status] += 1
            totals[res.status] += 1
            bucket = classify_migration_record(doc, col_name, res)
            bucket_counts[bucket] += 1
            review_totals[bucket] += 1
            if res.status in samples and len(samples[res.status]) < 5:
                samples[res.status].append(extract_record_identifier(doc))
        if counts["total"] > 0:
            per_collection[col_name] = {**counts, "classification": bucket_counts, "sample_ids": {k: v for k, v in samples.items() if v}}

    chroma_report = audit_chroma_tenant_metadata(chroma_col) if chroma_col is not None else None
    op_unresolved = totals["missing"] + totals["ambiguous"] + totals["invalid"]
    chroma_ok = True if chroma_report is None else (
        chroma_report["missing_company_id"] == 0
        and chroma_report.get("invalid_global_chunks", 0) == 0
        and chroma_report["legacy_non_mongo_chunks"] == 0
    )
    return {
        "status": "dry_run_complete",
        "reachable": True,
        "discovered_workspaces": sorted(index.workspaces),
        "totals": totals,
        "classification_totals": review_totals,
        "per_collection": per_collection,
        "chroma_readiness": chroma_report,
        "strict_isolation_safe_to_enable": op_unresolved == 0 and chroma_ok,
    }


def verify_staging_target(db: Database[dict[str, Any]], *, target_db_name: str, approved: bool) -> None:
    """Enforces staging-only target guard and explicit operator approval prior to any backfill writes."""
    if getattr(settings, "app_env", "").strip().lower() in ("production", "prod"):
        raise PermissionError("Refusing migration execution: APP_ENV is set to production.")
    actual = (getattr(db, "name", None) or target_db_name).strip()
    if not target_db_name.strip() or actual.lower() in PRODUCTION_DB_NAMES or target_db_name.strip().lower() in PRODUCTION_DB_NAMES:
        raise PermissionError(f"Refusing migration execution on protected database {actual!r}.")
    if getattr(settings, "app_env", "").strip().lower() == "staging":
        validate_staging_isolation_environment(settings)
    if not approved:
        raise PermissionError("Explicit approval=True is required before executing staging tenant backfill.")


def _apply_bulk_workspace_updates(
    col: Any,
    ops: list[tuple[Any, str]],
    batch_size: int = 500,
) -> int:
    """Applies idempotent workspaceId $set updates in batches via bulk_write with mock fallback."""
    modified = 0
    for start in range(0, len(ops), max(1, batch_size)):
        chunk = ops[start : start + max(1, batch_size)]
        if hasattr(col, "bulk_write"):
            requests = [
                UpdateOne(
                    {"_id": doc_id, "$or": [{"workspaceId": {"$exists": False}}, {"workspaceId": None}, {"workspaceId": ""}]},
                    {"$set": {"workspaceId": ws}},
                )
                for doc_id, ws in chunk
            ]
            res = col.bulk_write(requests, ordered=False)
            modified += int(getattr(res, "modified_count", len(chunk)))
        else:
            for doc_id, ws in chunk:
                res_one = col.update_one(
                    {"_id": doc_id, "$or": [{"workspaceId": {"$exists": False}}, {"workspaceId": None}, {"workspaceId": ""}]},
                    {"$set": {"workspaceId": ws}},
                )
                modified += int(getattr(res_one, "modified_count", 1))
    return modified


def execute_staging_tenant_backfill(
    db: Database[dict[str, Any]],
    *,
    target_db_name: str,
    approved: bool = False,
    batch_size: int = 500,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Executes idempotent batch workspaceId backfill on approved staging databases, returning a rollback manifest."""
    verify_staging_target(db, target_db_name=target_db_name, approved=approved)
    index = TenantLookupIndex.from_database(db)
    rollback_entries: list[dict[str, Any]] = []
    updated_counts: dict[str, int] = {}
    skipped_unresolved: dict[str, int] = {}

    for col_name in sorted(APPROVED_COLLECTIONS.keys()):
        if col_name in GLOBAL_CATALOG_COLLECTIONS:
            continue
        col_skipped = 0
        pending_ops: list[tuple[Any, str]] = []
        for doc in db[col_name].find({}):
            if not isinstance(doc, dict) or "_id" not in doc:
                continue
            res = resolve_record_tenant(doc, col_name, index=index)
            if res.status != "mapped" or not res.company_id:
                col_skipped += 1
                continue
            if _norm_id(doc.get("workspaceId")):
                continue
            rollback_entries.append({
                "collection": col_name,
                "_id": doc["_id"],
                "had_workspaceId": "workspaceId" in doc,
                "previous_workspaceId": doc.get("workspaceId"),
                "new_workspaceId": res.company_id,
                "via": res.via,
            })
            pending_ops.append((doc["_id"], res.company_id))

        col_updates = _apply_bulk_workspace_updates(db[col_name], pending_ops, batch_size=batch_size) if pending_ops else 0
        if col_updates:
            updated_counts[col_name] = col_updates
        if col_skipped:
            skipped_unresolved[col_name] = col_skipped

    result: dict[str, Any] = {
        "target_db": target_db_name,
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "total_updated": sum(updated_counts.values()),
        "updated_by_collection": updated_counts,
        "untouched_unresolved_by_collection": skipped_unresolved,
        "rollback_manifest": rollback_entries,
    }
    if manifest_dir is not None:
        manifest_dir.mkdir(parents=True, exist_ok=True)
        out_path = manifest_dir / f"rollback_manifest_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
        out_path.write_text(json_util.dumps(result, indent=2), encoding="utf-8")
        result["manifest_path"] = str(out_path)
    return result


def rollback_staging_tenant_backfill(
    db: Database[dict[str, Any]],
    manifest: list[dict[str, Any]],
    *,
    target_db_name: str,
    batch_size: int = 500,
) -> int:
    """Restores exact pre-migration workspaceId field states across staging collections from a backfill manifest."""
    verify_staging_target(db, target_db_name=target_db_name, approved=True)
    by_col: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest:
        col_name = str(entry.get("collection") or "")
        if col_name and entry.get("_id") is not None:
            by_col.setdefault(col_name, []).append(entry)

    reverted = 0
    for col_name, entries in by_col.items():
        col = db[col_name]
        for start in range(0, len(entries), max(1, batch_size)):
            chunk = entries[start : start + max(1, batch_size)]
            if hasattr(col, "bulk_write"):
                reqs = [
                    UpdateOne(
                        {"_id": e["_id"]},
                        {"$set": {"workspaceId": e.get("previous_workspaceId")}} if e.get("had_workspaceId") else {"$unset": {"workspaceId": ""}},
                    )
                    for e in chunk
                ]
                res = col.bulk_write(reqs, ordered=False)
                reverted += int(getattr(res, "modified_count", len(chunk)))
            else:
                for e in chunk:
                    upd = {"$set": {"workspaceId": e.get("previous_workspaceId")}} if e.get("had_workspaceId") else {"$unset": {"workspaceId": ""}}
                    res_one = col.update_one({"_id": e["_id"]}, upd)
                    reverted += int(getattr(res_one, "modified_count", 1))
    return reverted


def clone_production_to_staging_with_backup(
    mongo_client: Any,
    *,
    source_db_name: str = "fakhri2_0",
    staging_db_name: str = "fakhri2_0_staging",
    backup_dir: Path = Path("data/staging_backups"),
    approved: bool = False,
    batch_size: int = 500,
) -> dict[str, Any]:
    """Exports a read-only BSON backup of approved source collections and clones them cleanly into staging DB."""
    if source_db_name.strip().lower() == staging_db_name.strip().lower():
        raise PermissionError("Staging target DB must be distinct from source DB.")
    src_db = mongo_client[source_db_name]
    stg_db = mongo_client[staging_db_name]
    verify_staging_target(stg_db, target_db_name=staging_db_name, approved=approved)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    snap_dir = backup_dir / f"{staging_db_name}_snapshot_{ts}"
    snap_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}

    try:
        for col_name in sorted(APPROVED_COLLECTIONS.keys()):
            docs = [d for d in src_db[col_name].find({}) if isinstance(d, dict)]
            if not docs:
                continue
            (snap_dir / f"{col_name}.json").write_text(json_util.dumps(docs), encoding="utf-8")
            stg_db[col_name].drop()
            for start in range(0, len(docs), batch_size):
                stg_db[col_name].insert_many(docs[start : start + batch_size], ordered=False)
            stg_count = int(stg_db[col_name].count_documents({}))
            counts[col_name] = {"source": len(docs), "staging": stg_count}
            if stg_count != len(docs):
                raise RuntimeError(f"Staging clone count mismatch in {col_name}: {stg_count} != {len(docs)}")
    except Exception:
        try:
            mongo_client.drop_database(staging_db_name)
        except Exception:
            pass
        raise

    return {
        "source_db": source_db_name,
        "staging_db": staging_db_name,
        "backup_dir": str(snap_dir),
        "collections_cloned": len(counts),
        "total_docs_cloned": sum(v["staging"] for v in counts.values()),
        "counts_by_collection": counts,
    }


def _run_cli() -> None:
    """Staging-guarded CLI entry point for dry-run, staging clone, backfill, or rollback."""
    parser = argparse.ArgumentParser(description="Staging Tenant Migration & Safety CLI")
    parser.add_argument("--action", choices=["dry-run", "clone-staging", "migrate-staging", "rollback"], required=True)
    parser.add_argument("--target-db", default=settings.mongodb_db_name)
    parser.add_argument("--approved", action="store_true")
    parser.add_argument("--manifest", default="")
    args = parser.parse_args()

    from app.rag.mongo_ingest import _connect_mongo  # noqa: PLC0415

    if args.action == "dry-run":
        print(json.dumps(run_tenant_migration_dry_run(), indent=2, default=str))
        return
    if args.action == "clone-staging":
        from pymongo import MongoClient  # noqa: PLC0415

        mc = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=10000, datetime_conversion="DATETIME_AUTO")
        print(json_util.dumps(clone_production_to_staging_with_backup(mc, staging_db_name=args.target_db, approved=args.approved), indent=2))
        return
    db = _connect_mongo()
    if args.action == "migrate-staging":
        res = execute_staging_tenant_backfill(db, target_db_name=args.target_db, approved=args.approved, manifest_dir=Path("data/staging_backups"))
        print(json_util.dumps({k: v for k, v in res.items() if k != "rollback_manifest"}, indent=2))
        return
    manifest_data = json_util.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries = manifest_data.get("rollback_manifest", manifest_data) if isinstance(manifest_data, dict) else manifest_data
    reverted = rollback_staging_tenant_backfill(db, entries, target_db_name=args.target_db)
    print(json.dumps({"reverted": reverted, "target_db": args.target_db}, indent=2))


if __name__ == "__main__":
    _run_cli()
