"""Regression tests for Step 4 Query Planner & BI Authorization Defects #8, #9, #10."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any  # Dynamic test DB fixtures

from bson import ObjectId

from app.rag.cross_module_analytics import run_planned_query_for_chat
from app.rag.historical_analytics import compute_historical_trend
from app.rag.query_planner import plan_natural_language_query, validate_query_plan


class _MemCursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def limit(self, n: int) -> _MemCursor:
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


class _SpyCol:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs
        self.queries: list[dict[str, Any]] = []

    def find(self, filt: dict[str, Any] | None = None) -> _MemCursor:
        q = filt or {}
        self.queries.append(q)
        return _MemCursor([d for d in self._docs if _match(d, q)])

    def find_one(self, filt: dict[str, Any] | None = None, proj: Any = None) -> dict[str, Any] | None:
        del proj
        q = filt or {}
        for d in self._docs:
            if _match(d, q):
                return d
        return None


class _SpyDB:
    def __init__(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self._cols = {k: _SpyCol(v) for k, v in data.items()}

    def __getitem__(self, name: str) -> _SpyCol:
        if name not in self._cols:
            self._cols[name] = _SpyCol([])
        return self._cols[name]


def test_defect8_in_progress_hyphens_priority_and_assignee_grouping() -> None:
    """Verifies in-progress/in progress, combined priority+status filters, and employee/assignee grouping."""
    p_a = plan_natural_language_query("Employees with high-priority in-progress tasks")
    p_b = plan_natural_language_query("Show all high priority tasks in progress by assignee")
    for p in (p_a, p_b):
        assert p.intent == "FILTERED_LIST"
        assert p.entities == ["tasks"]
        assert p.filters.get("priority") == "High"
        assert p.filters.get("status") == "In Progress"
        assert p.group_by == ["assignee"]

    u1, u2 = ObjectId(), ObjectId()
    db = _SpyDB({
        "users": [
            {"_id": u1, "name": "Nishu", "companyId": "comp-A"},
            {"_id": u2, "name": "Aarav", "companyId": "comp-A"},
        ],
        "tasks": [
            {"_id": ObjectId(), "taskId": "TSK-1", "title": "Fix Listing", "priority": "High", "status": "In Progress", "assignee": {"id": u1, "name": "Nishu"}, "companyId": "comp-A"},
            {"_id": ObjectId(), "taskId": "TSK-2", "title": "Audit Ads", "priority": "High", "status": "in-progress", "assignee": {"id": u2}, "companyId": "comp-A"},
            {"_id": ObjectId(), "taskId": "TSK-3", "title": "Low Task", "priority": "Low", "status": "In Progress", "assignee": {"id": u1}, "companyId": "comp-A"},
            {"_id": ObjectId(), "taskId": "TSK-4", "title": "Done Task", "priority": "High", "status": "Completed", "assignee": {"id": u1}, "companyId": "comp-A"},
        ],
    })
    chunks = run_planned_query_for_chat("Employees with high-priority in-progress tasks", role="employee", company_id="comp-A", db=db)  # type: ignore[arg-type]
    assert chunks
    txt = chunks[0].text
    assert "TSK-1" in txt and "TSK-2" in txt
    assert "TSK-3" not in txt and "TSK-4" not in txt
    assert "Grouped by Assignee / Employee" in txt
    assert "**Nishu**: 1 task(s)" in txt
    assert "**Aarav**: 1 task(s)" in txt


def test_defect9_monthly_comparison_mom_and_yoy_historical_trends() -> None:
    """Verifies Monthly revenue comparison, month-by-month, MoM, YoY classification, date range, and collections."""
    queries = (
        ("Monthly revenue comparison", None, "mom"),
        ("Month-by-month revenue breakdown for last 6 months", "last_6_months", "mom"),
        ("MoM revenue comparison FY25-26", "fy25-26", "mom"),
        ("YoY revenue comparison over last 12 months", "last_12_months", "yoy"),
    )
    for q, exp_period, exp_mode in queries:
        plan = plan_natural_language_query(q)
        assert plan.intent == "HISTORICAL_TREND", q
        assert plan.entities == ["invoices"], q
        assert plan.group_by == ["month"], q
        assert plan.filters.get("comparison_mode") == exp_mode, q
        if exp_period is not None:
            assert plan.date_range is not None and plan.date_range.period.lower() == exp_period

    db = _SpyDB({
        "invoices": [
            {"_id": ObjectId(), "invoiceNumber": "INV-Y1", "status": "Paid", "amount": 10000, "date": datetime(2025, 5, 10, tzinfo=timezone.utc), "companyId": "comp-A"},
            {"_id": ObjectId(), "invoiceNumber": "INV-Y2A", "status": "Paid", "amount": 12000, "date": datetime(2026, 4, 10, tzinfo=timezone.utc), "companyId": "comp-A"},
            {"_id": ObjectId(), "invoiceNumber": "INV-Y2B", "status": "Paid", "amount": 15000, "date": datetime(2026, 5, 10, tzinfo=timezone.utc), "companyId": "comp-A"},
        ]
    })
    res = compute_historical_trend(db, role="finance", metric_domain="revenue", company_id="comp-A")  # type: ignore[arg-type]
    assert res.source_collections == ["invoices"]
    series = res.breakdowns["monthly_series"]
    assert [r["month"] for r in series] == ["2025-05", "2026-04", "2026-05"]
    assert series[2]["mom_change_percent"] == "25.00"
    assert series[2]["yoy_change_percent"] == "50.00"


def test_defect10_revenue_vs_target_enforces_rbac_before_execution() -> None:
    """Verifies employee, client, finance, and operations cannot run revenue_vs_target while admin can."""
    plan = plan_natural_language_query("Show actual revenue vs target for Q1")
    assert plan.intent == "CROSS_MODULE_ANALYTICS"
    assert plan.filters.get("bi_flow") == "revenue_vs_target"

    for denied_role in ("employee", "client", "finance", "operations"):
        outcome = validate_query_plan(plan, role=denied_role, company_id="comp-A")
        assert outcome.authorized is False, denied_role
        assert outcome.valid is False, denied_role

    assert validate_query_plan(plan, role="admin", company_id="comp-A").authorized is True

    # Confirm unauthorized roles do NOT trigger any DB queries during chat planning execution
    kdef_id = ObjectId()
    db = _SpyDB({
        "invoices": [{"_id": ObjectId(), "invoiceNumber": "INV-1", "status": "Paid", "amount": 5900, "date": datetime(2026, 5, 5, tzinfo=timezone.utc), "companyId": "comp-A"}],
        "kpidefinitions": [{"_id": kdef_id, "code": "SALES_TOTAL_REVENUE", "unit": "₹", "companyId": "comp-A"}],
        "kpitargets": [{"_id": ObjectId(), "kpiDefinitionId": kdef_id, "targetValue": 10000, "periodStart": datetime(2026, 4, 1, tzinfo=timezone.utc), "periodEnd": datetime(2026, 6, 30, tzinfo=timezone.utc), "companyId": "comp-A"}],
    })
    for denied_role in ("employee", "client"):
        out = run_planned_query_for_chat("Show actual revenue vs target for Q1", role=denied_role, company_id="comp-A", db=db)  # type: ignore[arg-type]
        assert out and "access denied" in out[0].text.lower()
        assert db["invoices"].queries == []
        assert db["kpitargets"].queries == []

    adm_out = run_planned_query_for_chat("Show actual revenue vs target for Q1", role="admin", company_id="comp-A", db=db)  # type: ignore[arg-type]
    assert adm_out and "5,900.00" in adm_out[0].text
