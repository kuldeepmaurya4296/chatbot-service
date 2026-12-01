"""Phase 3 tests for NL query planner, pre-execution validation, filtered lists, and cross-module BI."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any  # Dynamic MongoDB test fixtures

from bson import ObjectId

from app.rag.cross_module_analytics import (
    compute_delivery_vs_kpi_bi,
    compute_revenue_vs_target_bi,
    compute_sales_funnel_bi,
    run_planned_query_for_chat,
)
from app.rag.query_planner import (
    StructuredQueryPlan,
    plan_natural_language_query,
    validate_query_plan,
)


class _FakeCursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def limit(self, n: int) -> _FakeCursor:
        self._docs = self._docs[:n]
        return self

    def __iter__(self) -> Any:
        return iter(self._docs)


def _match(doc: dict[str, Any], filt: dict[str, Any]) -> bool:
    if not filt:
        return True
    for k, cond in filt.items():
        if k == "$and":
            if not all(_match(doc, s) for s in cond):
                return False
            continue
        if k == "$or":
            if not any(_match(doc, s) for s in cond):
                return False
            continue
        val = doc.get(k.split(".")[0]) if "." not in k else (doc.get(k.split(".")[0]) or {}).get(k.split(".")[1])
        if isinstance(cond, dict):
            if "$ne" in cond and val == cond["$ne"]:
                return False
            if "$in" in cond and val not in cond["$in"]:
                return False
            if "$regex" in cond:
                import re

                flags = re.IGNORECASE if "i" in cond.get("$options", "") else 0
                if not re.search(cond["$regex"], str(val or ""), flags):
                    return False
        elif val != cond:
            return False
    return True


class _FakeCol:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def find(self, filt: dict[str, Any] | None = None) -> _FakeCursor:
        q = filt or {}
        return _FakeCursor([d for d in self._docs if _match(d, q)])

    def find_one(self, filt: dict[str, Any] | None = None, proj: Any = None) -> dict[str, Any] | None:
        del proj
        q = filt or {}
        for d in self._docs:
            if _match(d, q):
                return d
        return None


class _FakeDB:
    def __init__(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self._data = data

    def __getitem__(self, name: str) -> _FakeCol:
        return _FakeCol(self._data.get(name, []))


def test_nl_query_planner_intents_and_canonical_queries() -> None:
    """Verifies intent classification across task filter, finance, cross-module BI, schema, and clarification."""
    p1 = plan_natural_language_query("Show all high-priority tasks assigned to Nishu that were completed last month.")
    assert p1.intent == "FILTERED_LIST"
    assert p1.entities == ["tasks"]
    assert p1.filters.get("priority") == "High"
    assert p1.filters.get("status") == "Completed"
    assert p1.filters.get("assignee") == "Nishu"
    assert p1.date_range is not None and p1.date_range.period == "last_month"

    p2 = plan_natural_language_query("Last month Sales department ki paid invoices dikhao aur total amount batao.")
    assert p2.intent == "FINANCIAL_ANALYTICS"
    assert p2.filters.get("department") == "Sales"
    assert p2.filters.get("status") == "Paid"
    assert p2.date_range is not None and p2.date_range.period == "last_month"

    p3 = plan_natural_language_query("Show total actual revenue vs revenue KPI target for Q1")
    assert p3.intent == "CROSS_MODULE_ANALYTICS"
    assert p3.filters.get("bi_flow") == "revenue_vs_target"

    p4 = plan_natural_language_query("Which team has the highest overdue tasks vs KPI score?")
    assert p4.intent == "CROSS_MODULE_ANALYTICS"
    assert p4.filters.get("bi_flow") == "delivery_vs_kpi"

    p5 = plan_natural_language_query("revenue batao")
    assert p5.intent == "CLARIFICATION_REQUIRED"

    p6 = plan_natural_language_query("varsha ki kpi score kya hai ?")
    assert p6.intent == "ENTITY_360"
    assert p6.filters.get("bi_flow") != "delivery_vs_kpi"


def test_pre_execution_plan_validation_rejects_unapproved_unsafe_and_rbac() -> None:
    """Verifies query planner validator blocks unapproved collections, $-operators, secrets, and low-privilege roles."""
    # 1. Sensitive collection blocked
    bad_col = StructuredQueryPlan(intent="FILTERED_LIST", entities=["salaryslips"])
    assert validate_query_plan(bad_col, role="super-admin").valid is False

    # 2. NoSQL injection operator or passwordHash field blocked
    bad_op = StructuredQueryPlan(intent="FILTERED_LIST", entities=["tasks"], filters={"$where": "sleep(100)"})
    out_op = validate_query_plan(bad_op, role="admin")
    assert out_op.valid is False
    assert out_op.authorized is False

    bad_secret = StructuredQueryPlan(intent="FILTERED_LIST", entities=["users"], filters={"passwordHash": "abc"})
    assert validate_query_plan(bad_secret, role="admin").authorized is False

    # 3. Employee blocked from finance invoices
    fin_plan = StructuredQueryPlan(intent="FINANCIAL_ANALYTICS", entities=["invoices"], filters={"status": "Paid"})
    assert validate_query_plan(fin_plan, role="employee").authorized is False
    assert validate_query_plan(fin_plan, role="finance").authorized is True


def test_cross_module_bi_prevents_m2n_double_counting_and_enforces_rbac() -> None:
    """Verifies sales funnel, revenue-vs-target, and delivery-vs-KPI deduplication and RBAC."""
    cli_1 = ObjectId()
    emp_1 = ObjectId()
    dept_sales = ObjectId()
    kdef_rev = ObjectId()

    db = _FakeDB({
        "users": [{"_id": emp_1, "name": "Nishu", "companyId": "comp-A"}],
        "departments": [{"_id": dept_sales, "name": "Sales", "companyId": "comp-A"}],
        "leads": [
            {"_id": ObjectId(), "leadCode": "LEAD-1", "status": "won", "convertedClientId": cli_1, "companyId": "comp-A"},
            {"_id": ObjectId(), "leadCode": "LEAD-2", "status": "won", "convertedClientId": cli_1, "companyId": "comp-A"},
            {"_id": ObjectId(), "leadCode": "LEAD-3", "status": "won", "convertedClientId": None, "companyId": "comp-A"},
        ],
        "clientaccounts": [
            {"_id": ObjectId(), "clientId": cli_1, "departmentId": dept_sales, "amount": 5000, "isActive": True, "companyId": "comp-A"},
            {"_id": ObjectId(), "clientId": cli_1, "departmentId": dept_sales, "amount": 3000, "isActive": True, "companyId": "comp-A"},
        ],
        "subscriptionevents": [],
        "invoices": [
            {"_id": ObjectId(), "invoiceNumber": "INV-1", "status": "Paid", "subTotal": 5000, "amount": 5900, "taxBreakdown": {"cgst": 450, "sgst": 450}, "client": {"id": cli_1}, "date": datetime(2026, 6, 5, tzinfo=timezone.utc), "companyId": "comp-A"},
        ],
        "kpidefinitions": [
            {"_id": kdef_rev, "code": "SALES_TOTAL_REVENUE", "name": "Total Revenue", "unit": "₹", "companyId": "comp-A"},
        ],
        "kpitargets": [
            {"_id": ObjectId(), "kpiDefinitionId": kdef_rev, "targetValue": 10000, "periodStart": datetime(2026, 4, 1, tzinfo=timezone.utc), "periodEnd": datetime(2026, 6, 30, tzinfo=timezone.utc), "companyId": "comp-A"},
        ],
        "tasks": [
            {"_id": ObjectId(), "taskId": "TSK-1", "title": "Fix Catalogue", "priority": "High", "status": "Completed", "assignee": {"id": emp_1}, "createdAt": datetime(2026, 5, 10, tzinfo=timezone.utc), "updatedAt": datetime(2026, 5, 12, tzinfo=timezone.utc), "companyId": "comp-A"},
            {"_id": ObjectId(), "taskId": "TSK-2", "title": "Overdue SLA", "priority": "High", "status": "In Progress", "assignee": {"id": emp_1}, "dueDate": datetime(2025, 1, 1, tzinfo=timezone.utc), "companyId": "comp-A"},
        ],
        "scoresnapshots": [
            {"_id": ObjectId(), "scopeId": emp_1, "finalScore": 84.5, "companyId": "comp-A"},
        ],
    })

    # Funnel: 2 leads share cli_1; invoice sum must be 5900.00 ONCE (NOT 2x = 11800!) and missing convertedClientId warned
    funnel_adm = compute_sales_funnel_bi(db, role="admin", company_id="comp-A")  # type: ignore[arg-type]
    assert funnel_adm.summary["converted_unique_clients"] == 1
    assert funnel_adm.summary["subscription_billed_inr"] == "8000.00"
    assert funnel_adm.summary["paid_invoiced_revenue_inr"] == "5900.00"
    assert funnel_adm.data_coverage["missing_converted_client_id_on_won"] == 1

    # Employee sees CRM counts/subscription but finance invoiced amount is omitted cleanly
    funnel_emp = compute_sales_funnel_bi(db, role="employee", company_id="comp-A")  # type: ignore[arg-type]
    assert "paid_invoiced_revenue_inr" not in funnel_emp.summary
    assert any("finance" in w.lower() for w in funnel_emp.warnings)

    # Actual Revenue vs KPI Target
    rev_target = compute_revenue_vs_target_bi(db, role="admin", company_id="comp-A")  # type: ignore[arg-type]
    assert rev_target.summary["actual_paid_revenue_inr"] == "5900.00"
    assert rev_target.summary["target_revenue_inr"] == "10000.00"
    assert rev_target.summary["target_achievement_percent"] == "59.00"

    # Delivery Overdue vs KPI Score
    deliv = compute_delivery_vs_kpi_bi(db, role="operations", company_id="comp-A")  # type: ignore[arg-type]
    assert deliv.summary["total_overdue_tasks"] == 1
    assert deliv.breakdowns["assignee_delivery_vs_kpi"][0]["kpi_final_score"] == "84.50"

    # End-to-end chat router: Filtered high-priority tasks assigned to Nishu
    task_chunks = run_planned_query_for_chat("Show all high-priority tasks assigned to Nishu that were completed", role="employee", company_id="comp-A", db=db)  # type: ignore[arg-type]
    assert task_chunks and "TSK-1" in task_chunks[0].text
    assert "TSK-2" not in task_chunks[0].text


def test_personal_kpi_without_possessive_and_seller_directory_counts_and_no_llm_waste(monkeypatch: Any) -> None:
    """Verifies bare person KPI routing, seller/staff active/inactive counts, and zero unnecessary LLM planner calls."""
    from app.rag import query_planner  # noqa: PLC0415

    llm_calls: list[str] = []
    monkeypatch.setattr(query_planner, "_maybe_llm_refine_plan", lambda q: llm_calls.append(q) or None)

    assert plan_natural_language_query("varsha kpi score").intent == "ENTITY_360"
    assert plan_natural_language_query("kpi score of nishu").intent == "ENTITY_360"
    assert plan_natural_language_query("Marketing department kpi score").intent == "KPI_ANALYTICS"
    assert plan_natural_language_query("FETA training academy kya hai?").intent == "GENERAL_RAG"
    assert llm_calls == []

    p_seller = plan_natural_language_query("total kitne ellers hai and active and non active dono ka count bhi btao")
    assert p_seller.intent == "CROSS_MODULE_ANALYTICS"
    assert p_seller.filters.get("bi_flow") == "directory_counts"
    assert p_seller.filters.get("directory_scope") == "sellers"

    db = _FakeDB({
        "users": [
            {"_id": ObjectId(), "role": "client", "status": "active", "companyId": "comp-A"},
            {"_id": ObjectId(), "role": "client", "status": "disabled", "companyId": "comp-A"},
            {"_id": ObjectId(), "role": "employee", "status": "active", "companyId": "comp-A"},
        ],
        "clientaccounts": [
            {"_id": ObjectId(), "status": "active", "isActive": True, "companyId": "comp-A"},
            {"_id": ObjectId(), "status": "inactive", "isActive": False, "companyId": "comp-A"},
        ],
        "clientcompanies": [
            {"_id": ObjectId(), "isActive": True, "companyId": "comp-A"},
        ],
    })
    seller_chunks = run_planned_query_for_chat(
        "total kitne sellers hai active and non active dono ka count bhi btao",
        role="super-admin",
        company_id="comp-A",
        db=db,  # type: ignore[arg-type]
    )
    assert seller_chunks
    txt = seller_chunks[0].text
    assert "seller_client_users_total**: 2" in txt
    assert "seller_client_users_active**: 1" in txt
    assert "seller_client_users_non_active**: 1" in txt
    assert "clientaccounts_active**: 1" in txt
    assert "clientaccounts_non_active**: 1" in txt

    # Tenant/RBAC isolation: client role must be denied company-wide seller totals cleanly
    denied_client_chunks = run_planned_query_for_chat("total kitne sellers hai", role="client", client_id="c1", company_id="comp-A", db=db)  # type: ignore[arg-type]
    assert len(denied_client_chunks) == 1 and denied_client_chunks[0].source == "erp:query_planner" and "access denied" in denied_client_chunks[0].text.lower()

    # Grounding validator accepts IEEE-754 float-rounded 100 and active DB support phone without triggering retry
    from app.rag.db_profile import DbProfile  # noqa: PLC0415
    from app.rag.retriever import RetrievedChunk  # noqa: PLC0415
    from app.rag.security_validator import check_numerical_grounding  # noqa: PLC0415

    monkeypatch.setattr("app.rag.db_profile.get_db_profile", lambda **_kw: DbProfile(support_phone="+91 98765 00001"))
    snap_chunks = [RetrievedChunk(text="Direct Score: 23.14 | Final Score: 23.14 | Total Weight: 99.99999999999999", source="mongo:scoresnapshots", department="operations", access_level="operations", score=1.0, chunk_index=0)]
    assert check_numerical_grounding("Final score is 23.14 out of 100. Helpdesk: +91 98765 00001.", snap_chunks) == []
    assert "99999" in check_numerical_grounding("Final score is 99999.", snap_chunks)


def test_proactive_hinglish_dates_operational_counts_and_short_staff_names() -> None:
    """Verifies Hinglish date windows, task/lead/ticket live counts, short staff keys, and safe circuit errors."""
    from datetime import timedelta  # noqa: PLC0415
    from app.rag.entity_lookup import _is_indexable_label, _is_mongo_network_error  # noqa: PLC0415

    # Hinglish period & revenue parsing
    p_rev = plan_natural_language_query("is month ka revenue kitna hai", allow_llm=False)
    assert p_rev.intent == "FINANCIAL_ANALYTICS"
    assert p_rev.date_range is not None and p_rev.date_range.period == "this_month"

    # Tasks pending list vs count breakdown
    p_list_pending = plan_natural_language_query("pending tasks dikhao", allow_llm=False)
    assert p_list_pending.intent == "FILTERED_LIST"
    assert p_list_pending.filters.get("status") == "Pending"

    p_cnt_tasks = plan_natural_language_query("total kitne tasks pending hai", allow_llm=False)
    assert p_cnt_tasks.intent == "CROSS_MODULE_ANALYTICS"
    assert p_cnt_tasks.filters.get("directory_scope") == "tasks"
    assert p_cnt_tasks.filters.get("status") == "Pending"

    p_cnt_leads = plan_natural_language_query("total kitne leads hai", allow_llm=False)
    assert p_cnt_leads.filters.get("directory_scope") == "leads"

    p_cnt_tkt = plan_natural_language_query("open tickets kitne hai", allow_llm=False)
    assert p_cnt_tkt.filters.get("directory_scope") == "tickets"
    assert p_cnt_tkt.filters.get("status") == "Open"

    p_staff_role = plan_natural_language_query("disha ka role aur email kya hai", allow_llm=False)
    assert p_staff_role.intent == "ENTITY_360"

    # Paid leave / policy question mentioning "employees" must stay on RAG leave_policy, NOT staff headcount
    p_leave = plan_natural_language_query("How many paid leave days do full-time employees receive per year?", allow_llm=False)
    assert p_leave.filters.get("bi_flow") != "directory_counts"

    # Short staff first-name indexing & non-network circuit guard
    assert _is_indexable_label("disha", allow_short_staff=True) is True
    assert _is_indexable_label("sales", allow_short_staff=True) is False
    assert _is_mongo_network_error(ValueError("bad data")) is False
    assert _is_mongo_network_error(TimeoutError("socket timeout")) is True

    now = datetime.now(timezone.utc)
    db = _FakeDB({
        "tasks": [
            {"_id": ObjectId(), "status": "Pending", "dueDate": now - timedelta(days=2), "companyId": "comp-A"},
            {"_id": ObjectId(), "status": "Completed", "dueDate": now - timedelta(days=2), "companyId": "comp-A"},
        ],
        "leads": [
            {"_id": ObjectId(), "status": "Converted", "companyId": "comp-A"},
            {"_id": ObjectId(), "status": "New", "companyId": "comp-A"},
        ],
    })
    t_chunks = run_planned_query_for_chat("total kitne tasks pending hai", role="operations", company_id="comp-A", db=db)  # type: ignore[arg-type]
    assert t_chunks and "tasks_total**: 2" in t_chunks[0].text
    assert "tasks_status_pending**: 1" in t_chunks[0].text
    assert "tasks_overdue**: 1" in t_chunks[0].text

    l_chunks = run_planned_query_for_chat("total kitne leads hai", role="employee", company_id="comp-A", db=db)  # type: ignore[arg-type]
    assert l_chunks and "leads_total**: 2" in l_chunks[0].text


def test_client_catalog_not_hijacked_devanagari_finance_and_distinct_record_fusion() -> None:
    """Verifies client self-lookup skips FETA/plans, Devanagari revenue plans cleanly, and identical source/index records fuse without overwriting."""
    from app.rag.entity_lookup import _lookup_self_client_360  # noqa: PLC0415
    from app.rag.retriever import RetrievedChunk, _fuse_reciprocal_rank  # noqa: PLC0415

    class _SortCursor(_FakeCursor):
        def sort(self, *_a: Any, **_k: Any) -> _FakeCursor:
            return self

    class _ProjCol(_FakeCol):
        def find(self, filt: dict[str, Any] | None = None, _projection: Any = None) -> _SortCursor:  # type: ignore[override]
            q = filt or {}
            return _SortCursor([d for d in self._docs if _match(d, q)])

    class _ProjDB:
        def __init__(self, cols: dict[str, list[dict[str, Any]]]) -> None:
            self._cols = {k: _ProjCol(v) for k, v in cols.items()}

        def __getitem__(self, name: str) -> _ProjCol:
            return self._cols.get(name, _ProjCol([]))

    fake_client_db = _ProjDB({
        "users": [{"_id": ObjectId("6abf42362c1d35162bdf0db6"), "role": "client", "name": "Kuldeep"}],
        "clientcompanies": [],
        "clientaccounts": [],
        "tasks": [],
        "notes": [],
        "subscriptionevents": [],
        "supporttickets": [],
        "approvalrequests": [],
        "invoices": [],
    })
    assert _lookup_self_client_360(fake_client_db, "FETA training academy kya hai aur iska syllabus", "6abf42362c1d35162bdf0db6") == []  # type: ignore[arg-type]
    assert _lookup_self_client_360(fake_client_db, "Fakhri ke pricing plans aur prices kya hai", "6abf42362c1d35162bdf0db6") == []  # type: ignore[arg-type]
    assert len(_lookup_self_client_360(fake_client_db, "mera account aur plan kya hai", "6abf42362c1d35162bdf0db6")) >= 1  # type: ignore[arg-type]

    p_hi_rev = plan_natural_language_query("इस महीने का कुल रेवेन्यू और जीएसटी कितना है?", allow_llm=False)
    assert p_hi_rev.intent == "FINANCIAL_ANALYTICS"
    assert p_hi_rev.date_range is not None and p_hi_rev.date_range.period == "this_month"

    p_apps = plan_natural_language_query("total kitne job applications aaye hai", allow_llm=False)
    assert p_apps.filters.get("directory_scope") == "applications"

    t1 = RetrievedChunk(text="Task TSK-101 details", source="mongo:tasks", department="operations", access_level="employee", score=0.91, chunk_index=0)
    t2 = RetrievedChunk(text="Task TSK-102 details", source="mongo:tasks", department="operations", access_level="employee", score=0.89, chunk_index=0)
    fused = _fuse_reciprocal_rank([t1, t2], [], candidate_limit=5)
    assert len(fused) == 2


def test_human_typos_hinglish_synonyms_and_fuzzy_entity_lookup() -> None:
    """Verifies real employee/human typos, informal Hinglish synonyms, and fuzzy entity name recovery."""
    from app.rag.entity_lookup import _find_best_label_match  # noqa: PLC0415
    from app.rag.retriever import normalize_human_erp_query  # noqa: PLC0415

    assert "revenue" in normalize_human_erp_query("is mahine ka revenu or invoce kitna h").lower()
    assert "leave" in normalize_human_erp_query("ek saal me kitni chuttiyan milti h").lower()
    assert "pricing" in normalize_human_erp_query("fakhri ke prcing plns aur trainng").lower()

    assert plan_natural_language_query("total kitne employe active aur inactiv h", allow_llm=False).filters.get("directory_scope") == "staff"
    assert plan_natural_language_query("is mahine ka revenu or invoce kitna h", allow_llm=False).intent == "FINANCIAL_ANALYTICS"
    assert plan_natural_language_query("total kitne job aplications aaye h", allow_llm=False).filters.get("directory_scope") == "applications"
    assert plan_natural_language_query("varhsa ki kpi scor kya h bhai", allow_llm=False).intent == "ENTITY_360"
    assert _find_best_label_match("varhsa ki kpi scor kya h", ["varsha", "disha", "yusuf ali"]) == "varsha"
    assert _find_best_label_match("dihsa maam ka email role", ["varsha", "disha", "yusuf ali"]) == "disha"
