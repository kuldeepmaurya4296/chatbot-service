"""Regression tests for Step 5 Reporting & Export Defect #7."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any  # Dynamic mock DB/MongoDB collections

import pytest
from bson import ObjectId

from app.rag.reporting import (
    ExportJobManager,
    generate_filtered_report,
    iter_filtered_report_csv_chunks,
)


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
        val = doc.get(k)
        if isinstance(cond, dict):
            if "$ne" in cond and val == cond["$ne"]:
                return False
            if "$in" in cond and val not in cond["$in"]:
                return False
            if "$regex" in cond:
                import re

                if not re.search(cond["$regex"], str(val or ""), re.IGNORECASE):
                    return False
        elif val != cond:
            return False
    return True


class _MemCol:
    def __init__(self, docs: list[dict[str, Any]] | None = None) -> None:
        self._docs = list(docs or [])

    def find(self, filt: dict[str, Any] | None = None) -> _MemCursor:
        q = filt or {}
        return _MemCursor([d for d in self._docs if _match(d, q)])

    def find_one(self, filt: dict[str, Any] | None = None) -> dict[str, Any] | None:
        q = filt or {}
        for d in self._docs:
            if _match(d, q):
                return d
        return None

    def update_one(self, filt: dict[str, Any], update: dict[str, Any], upsert: bool = False) -> None:
        doc = self.find_one(filt)
        vals = update.get("$set", {})
        if doc is not None:
            doc.update(vals)
        elif upsert:
            new_doc = {**filt, **vals}
            self._docs.append(new_doc)


class _MemDB:
    def __init__(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self._data = data

    def __getitem__(self, name: str) -> _MemCol:
        return _MemCol(self._data.get(name, []))


def test_defect7_summary_totals_match_exported_rows_with_period_and_department_filters() -> None:
    """Verifies identical period, department, and status filters govern both summary totals and exported rows."""
    dept_sales = ObjectId()
    dept_ops = ObjectId()
    cli_sales = ObjectId()
    cli_ops = ObjectId()
    inv_q3_sales_1 = ObjectId()
    inv_q3_sales_2 = ObjectId()

    db = _MemDB({
        "departments": [
            {"_id": dept_sales, "name": "Sales", "companyId": "comp-A"},
            {"_id": dept_ops, "name": "DMAX", "companyId": "comp-A"},
        ],
        "clientaccounts": [
            {"_id": ObjectId(), "clientId": cli_sales, "departmentId": dept_sales, "isActive": True, "companyId": "comp-A"},
            {"_id": ObjectId(), "clientId": cli_ops, "departmentId": dept_ops, "isActive": True, "companyId": "comp-A"},
        ],
        "subscriptionevents": [
            {"_id": ObjectId(), "invoiceId": inv_q3_sales_1, "departmentId": dept_sales, "companyId": "comp-A"},
            {"_id": ObjectId(), "invoiceId": inv_q3_sales_2, "departmentId": dept_sales, "companyId": "comp-A"},
        ],
        "invoices": [
            # In Q3 FY26-27 (Oct-Dec 2026) & Sales & Pending/Overdue -> INCLUDED
            {"_id": inv_q3_sales_1, "invoiceNumber": "INV-Q3-S1", "status": "Pending", "subTotal": 1000, "amount": 1180, "taxBreakdown": {"cgst": 90, "sgst": 90}, "client": {"id": cli_sales}, "date": datetime(2026, 10, 10, tzinfo=timezone.utc), "companyId": "comp-A"},
            {"_id": inv_q3_sales_2, "invoiceNumber": "INV-Q3-S2", "status": "Overdue", "subTotal": 2000, "amount": 2360, "taxBreakdown": {"cgst": 180, "sgst": 180}, "client": {"id": cli_sales}, "date": datetime(2026, 11, 10, tzinfo=timezone.utc), "companyId": "comp-A"},
            # Duplicate _id -> deduplicated ONCE
            {"_id": inv_q3_sales_1, "invoiceNumber": "INV-Q3-S1", "status": "Pending", "subTotal": 1000, "amount": 1180, "taxBreakdown": {"cgst": 90, "sgst": 90}, "client": {"id": cli_sales}, "date": datetime(2026, 10, 10, tzinfo=timezone.utc), "companyId": "comp-A"},
            # Different department (DMAX) in Q3 -> EXCLUDED when department="Sales"
            {"_id": ObjectId(), "invoiceNumber": "INV-Q3-OPS", "status": "Pending", "subTotal": 5000, "amount": 5900, "taxBreakdown": {"cgst": 450, "sgst": 450}, "client": {"id": cli_ops}, "date": datetime(2026, 10, 15, tzinfo=timezone.utc), "companyId": "comp-A"},
            # Different quarter (Q1 FY26-27) in Sales -> EXCLUDED when period="Q3 FY26-27"
            {"_id": ObjectId(), "invoiceNumber": "INV-Q1-S", "status": "Pending", "subTotal": 7000, "amount": 8260, "taxBreakdown": {"cgst": 630, "sgst": 630}, "client": {"id": cli_sales}, "date": datetime(2026, 5, 10, tzinfo=timezone.utc), "companyId": "comp-A"},
            # Paid in Q3 Sales -> EXCLUDED from pending_invoices
            {"_id": ObjectId(), "invoiceNumber": "INV-Q3-PAID", "status": "Paid", "subTotal": 4000, "amount": 4720, "taxBreakdown": {"cgst": 360, "sgst": 360}, "client": {"id": cli_sales}, "date": datetime(2026, 10, 20, tzinfo=timezone.utc), "companyId": "comp-A"},
        ],
    })

    raw_json, mime, _, count = generate_filtered_report(
        "pending_invoices", role="finance", fmt="json", company_id="comp-A", period="Q3 FY26-27", department="Sales", db=db  # type: ignore[arg-type]
    )
    assert "application/json" in mime
    payload = json.loads(raw_json.decode("utf-8"))
    records = payload["records"]
    summary = payload["summary"]

    # Summary totals MUST exactly match exported dataset!
    assert count == 2
    assert len(records) == 2
    assert summary["invoice_count"] == 2
    exported_sum = sum(Decimal(str(r["amount"])) for r in records)
    assert exported_sum == Decimal(summary["grand_total_inr"]) == Decimal("3540.00")
    assert {r["invoiceNumber"] for r in records} == {"INV-Q3-S1", "INV-Q3-S2"}


def test_defect7_durable_export_job_persistence_and_streaming_csv(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies ExportJobManager persists across instances in injected MongoDB col and streams CSV cleanly."""
    monkeypatch.setenv("EXPORT_STORAGE_DIR", str(tmp_path / "exports"))
    shared_mongo_col = _MemCol()

    db = _MemDB({
        "clientaccounts": [
            {"_id": ObjectId(), "clientId": ObjectId(), "plan": "Growth", "marketplace": "Amazon", "amount": 1000, "companyId": "comp-A"}
            for _ in range(5)
        ],
    })

    # Streamed CSV chunks yield header + rows incrementally
    chunks = list(iter_filtered_report_csv_chunks("plan_clients", role="admin", company_id="comp-A", plan="Growth", batch_size=2, db=db))  # type: ignore[arg-type]
    assert len(chunks) >= 3  # header chunk + multiple batched chunks
    csv_text = b"".join(chunks).decode("utf-8-sig")
    parsed = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(parsed) == 5

    # Durable persistence across two independent ExportJobManager instances (simulating restart/multi-worker)
    mgr_writer = ExportJobManager(col=shared_mongo_col)  # type: ignore[arg-type]
    rec = mgr_writer.create_job(user_id="adm_1", role="admin", company_id="comp-A", client_id=None, report_type="plan_clients", fmt="csv", plan="Growth")

    mgr_worker = ExportJobManager(col=shared_mongo_col)  # type: ignore[arg-type]
    done = mgr_worker.execute_job(rec.job_id, db=db)  # type: ignore[arg-type]
    assert done.status == "completed"
    assert done.row_count == 5

    mgr_reader = ExportJobManager(col=shared_mongo_col)  # type: ignore[arg-type]
    auth_rec = mgr_reader.get_authorized_job(rec.job_id, user_id="adm_1", company_id="comp-A")
    assert auth_rec is not None and auth_rec.status == "completed"
    with pytest.raises(PermissionError):
        mgr_reader.get_authorized_job(rec.job_id, user_id="adm_1", company_id="comp-B")
