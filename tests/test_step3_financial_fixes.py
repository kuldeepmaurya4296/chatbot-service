"""Regression tests for Step 3 Financial Engine Defects #5 and #6."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any  # Dynamic test DB fixtures

from bson import ObjectId

from app.rag.analytics_engine import (
    _compute_kpi_achv,
    compute_invoice_analytics,
    compute_kpi_analytics,
    compute_subscription_metrics,
    validate_invoice_gst,
)


class _MemCursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def limit(self, n: int) -> _MemCursor:
        self._docs = self._docs[:n]
        return self

    def __iter__(self) -> Any:
        return iter(self._docs)


class _MemCol:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def find(self, filt: dict[str, Any] | None = None) -> _MemCursor:
        del filt
        return _MemCursor(self._docs)


class _MemDB:
    def __init__(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self._data = data

    def __getitem__(self, name: str) -> _MemCol:
        return _MemCol(self._data.get(name, []))


def test_defect5_lower_is_better_kpi_zero_negative_null_and_cap() -> None:
    """Verifies lower_is_better returns score cap on zero/negative actual, blocks null inflation, and handles positive values."""
    # Direct unit tests for zero, negative, null, and positive values
    assert _compute_kpi_achv(Decimal("0"), Decimal("5"), "lower_is_better", Decimal("100")) == Decimal("100.00")
    assert _compute_kpi_achv(Decimal("0"), Decimal("5"), "lower_is_better", Decimal("120")) == Decimal("120.00")
    assert _compute_kpi_achv(Decimal("10"), Decimal("5"), "lower_is_better", Decimal("100")) == Decimal("50.00")
    assert _compute_kpi_achv(Decimal("2"), Decimal("5"), "lower_is_better", Decimal("100")) == Decimal("100.00")
    assert _compute_kpi_achv(Decimal("-1"), Decimal("5"), "higher_is_better", Decimal("100")) == Decimal("0.00")
    assert _compute_kpi_achv(Decimal("-1"), Decimal("5"), "lower_is_better", Decimal("100")) == Decimal("100.00")
    assert _compute_kpi_achv(None, Decimal("5"), "lower_is_better", Decimal("100")) == Decimal("0.00")
    assert _compute_kpi_achv(Decimal("0"), None, "lower_is_better", Decimal("100")) == Decimal("0.00")
    assert _compute_kpi_achv(Decimal("0"), Decimal("-2"), "lower_is_better", Decimal("100")) == Decimal("0.00")

    k_low = ObjectId()
    k_high = ObjectId()
    dept_id = ObjectId()
    db = _MemDB({
        "departments": [{"_id": dept_id, "name": "Ops", "companyId": "comp-A"}],
        "kpidefinitions": [
            {"_id": k_low, "code": "SLA_BREACH", "name": "SLA Breaches", "direction": "lower_is_better", "capPercent": 110},
            {"_id": k_high, "code": "WIN_RATE", "name": "Win Rate", "direction": "higher_is_better", "capPercent": 100},
        ],
        "kpiperformancerecords": [
            # Zero actual with positive target -> capped at 110.00%
            {"_id": ObjectId(), "kpiDefinitionId": k_low, "scopeType": "department", "scopeId": dept_id, "targetValue": 5, "actualValue": 0, "weight": 50, "companyId": "comp-A"},
            # Null actual -> MUST stay 0.00% and emit null warning (never reward lower_is_better cap!)
            {"_id": ObjectId(), "kpiDefinitionId": k_low, "scopeType": "department", "scopeId": dept_id, "targetValue": 5, "actualValue": None, "weight": 50, "companyId": "comp-A"},
            # Negative actual on higher_is_better -> clamped at 0.00% and warned
            {"_id": ObjectId(), "kpiDefinitionId": k_high, "scopeType": "department", "scopeId": dept_id, "targetValue": 10, "actualValue": -3, "weight": 50, "companyId": "comp-A"},
        ],
    })
    res = compute_kpi_analytics(db, role="operations", company_id="comp-A")  # type: ignore[arg-type]
    assert res.authorized is True
    rows = res.breakdowns["kpi_records"]
    assert rows[0]["achievement_percent"] == "110.00"
    assert rows[1]["achievement_percent"] == "0.00"
    assert rows[1]["actual"] == "null"
    assert rows[2]["achievement_percent"] == "0.00"
    assert any("null" in w.lower() for w in res.warnings)
    assert any("negative" in w.lower() for w in res.warnings)


def test_defect6_invoice_dedup_duplicate_numbers_negative_flags_and_credit_notes() -> None:
    """Verifies _id dedup, duplicate invoiceNumber warnings, negative blocking, and credit-note handling."""
    shared_oid = ObjectId()
    db = _MemDB({
        "invoices": [
            # Duplicate _id twice -> counted ONCE
            {"_id": shared_oid, "invoiceNumber": "INV-100", "status": "Paid", "subTotal": 1000, "amount": 1180, "taxBreakdown": {"cgst": 90, "sgst": 90}, "date": datetime(2026, 6, 1, tzinfo=timezone.utc)},
            {"_id": shared_oid, "invoiceNumber": "INV-100", "status": "Paid", "subTotal": 1000, "amount": 1180, "taxBreakdown": {"cgst": 90, "sgst": 90}, "date": datetime(2026, 6, 1, tzinfo=timezone.utc)},
            # Distinct _id sharing invoiceNumber INV-100 -> flagged with duplicate invoiceNumber warning
            {"_id": ObjectId(), "invoiceNumber": "INV-100", "status": "Paid", "subTotal": 500, "amount": 590, "taxBreakdown": {"cgst": 45, "sgst": 45}, "date": datetime(2026, 6, 2, tzinfo=timezone.utc)},
            # Anomalous negative non-credit-note invoice -> explicitly flagged and EXCLUDED from ordinary revenue
            {"_id": ObjectId(), "invoiceNumber": "INV-NEG-ERR", "status": "Paid", "subTotal": -500, "amount": -500, "taxBreakdown": {}, "date": datetime(2026, 6, 3, tzinfo=timezone.utc)},
            # Legitimate explicit credit note -> tracked separately and deducted cleanly in net_revenue_after_adjustments_inr
            {"_id": ObjectId(), "invoiceNumber": "CN-001", "documentType": "credit_note", "status": "Paid", "subTotal": -100, "amount": -118, "taxBreakdown": {"cgst": -9, "sgst": -9}, "date": datetime(2026, 6, 4, tzinfo=timezone.utc)},
        ],
        "clientaccounts": [
            {"_id": shared_oid, "isActive": True, "amount": 5000, "discount": 0, "plan": "Monthly", "marketplace": "Amazon"},
            {"_id": shared_oid, "isActive": True, "amount": 5000, "discount": 0, "plan": "Monthly", "marketplace": "Amazon"},
            {"_id": ObjectId(), "isActive": True, "amount": -1500, "discount": 0, "plan": "Monthly", "marketplace": "Flipkart"},
        ],
        "platformplans": [{"name": "Enterprise", "pricing": {"baseFeePaise": 2499900}}],
    })

    # Verify validate_invoice_gst flags negative non-credit-note invoice
    neg_gst = validate_invoice_gst(db["invoices"]._docs[3])
    assert neg_gst.valid is False
    assert any("negative" in w.lower() for w in neg_gst.warnings)

    res = compute_invoice_analytics(db, role="finance", company_id="comp-A")  # type: ignore[arg-type]
    # Positive ordinary invoices: INV-100 (1180 once) + second INV-100 (590) = 1770.00
    assert res.summary["invoice_count"] == 2
    assert res.summary["grand_total_inr"] == "1770.00"
    assert res.summary["paid_total_inr"] == "1770.00"
    assert res.summary["credit_note_count"] == 1
    assert res.summary["credit_note_adjustment_total_inr"] == "-118.00"
    assert res.summary["net_revenue_after_adjustments_inr"] == "1652.00"
    assert res.summary["negative_amount_count"] == 1
    assert res.summary["negative_anomaly_total_inr"] == "-500.00"
    assert res.data_coverage["deduplicated_id_count"] == 1
    assert "INV-100" in res.data_coverage["duplicate_invoice_numbers"]
    assert any("Duplicate invoiceNumber" in w for w in res.warnings)
    assert any("Negative non-credit-note" in w for w in res.warnings)

    sub = compute_subscription_metrics(db, role="finance", company_id="comp-A")  # type: ignore[arg-type]
    assert sub.summary["active_accounts"] == 1
    assert sub.summary["mrr_inr"] == "5000.00"
    assert sub.summary["negative_subscription_count"] == 1
    assert sub.summary["negative_subscription_total_inr"] == "-1500.00"
    assert sub.summary["platform_plan_catalog_mrr_inr"]["enterprise"] == "24999.00"
    assert any("Negative subscription amount" in w for w in sub.warnings)
