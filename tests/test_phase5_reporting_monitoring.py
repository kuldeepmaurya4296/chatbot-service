"""Phase 5 comprehensive tests for XLSX/PDF/filtered exports, background jobs, deep health, Prometheus metrics, /sessions, and historical trends."""
from __future__ import annotations

import io
import os
import zipfile
from datetime import datetime, timedelta, timezone
from typing import Any  # Dynamic MongoDB test fixtures

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient

from app.auth.jwt import create_access_token
from app.main import app
from app.middleware.rate_limit import limiter
from app.rag.historical_analytics import compute_historical_trend
from app.rag.reporting import export_jobs, generate_filtered_report, render_rows_pdf, render_rows_xlsx
from app.rag.session_manager import session_manager
from scripts.rag_eval import run_erp_intelligence_eval

client = TestClient(app)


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
            if not all(_match(doc, sub) for sub in cond):
                return False
            continue
        if k == "$or":
            if not any(_match(doc, sub) for sub in cond):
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


class _FakeCol:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def find(self, filt: dict[str, Any] | None = None) -> _FakeCursor:
        q = filt or {}
        return _FakeCursor([d for d in self._docs if _match(d, q)])


class _FakeDB:
    def __init__(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self._data = data

    def __getitem__(self, name: str) -> _FakeCol:
        return _FakeCol(self._data.get(name, []))


@pytest.fixture(autouse=True)
def _reset_rate_limiter_and_exports(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    limiter.reset()
    monkeypatch.setenv("EXPORT_STORAGE_DIR", str(tmp_path / "exports"))
    yield


def test_xlsx_pdf_renderers_and_filtered_reports() -> None:
    """Verifies stdlib OOXML XLSX, valid PDF 1.4, and multi-entity filtered reports."""
    rows = [{"invoiceNumber": "INV-101", "status": "Pending", "amount": "5900.00"}]
    xlsx_bytes = render_rows_xlsx("Pending Invoices Q3", rows, summary={"total": "5900.00"})
    assert xlsx_bytes[:2] == b"PK"
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
        sheet_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "INV-101" in sheet_xml
        assert "5900.00" in sheet_xml

    pdf_bytes = render_rows_pdf("FY Revenue Report", rows, summary={"paid_total_inr": "5900.00"})
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf_bytes
    assert b"INV-101" in pdf_bytes

    db = _FakeDB({
        "invoices": [
            {"_id": ObjectId(), "invoiceNumber": "INV-Q3-1", "status": "Pending", "subTotal": 5000, "amount": 5900, "taxBreakdown": {"cgst": 450, "sgst": 450}, "date": datetime(2026, 10, 15, tzinfo=timezone.utc), "companyId": "comp-A"},
            {"_id": ObjectId(), "invoiceNumber": "INV-Q3-B", "status": "Pending", "subTotal": 9000, "amount": 9000, "taxBreakdown": {}, "date": datetime(2026, 10, 15, tzinfo=timezone.utc), "companyId": "comp-B"},
        ],
        "clientaccounts": [
            {"_id": ObjectId(), "clientId": ObjectId(), "plan": "Enterprise", "marketplace": "Amazon", "amount": 25000, "companyId": "comp-A"},
        ],
        "departments": [],
        "subscriptionevents": [],
    })

    data, mime, fname, count = generate_filtered_report(
        "pending_invoices", role="finance", fmt="xlsx", company_id="comp-A", period="Q3 FY26-27", db=db  # type: ignore[arg-type]
    )
    assert count == 1
    assert fname.endswith(".xlsx")
    assert "spreadsheetml" in mime
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml_txt = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "INV-Q3-1" in xml_txt
        assert "INV-Q3-B" not in xml_txt

    with pytest.raises(PermissionError):
        generate_filtered_report("pending_invoices", role="employee", fmt="csv", company_id="comp-A", db=db)  # type: ignore[arg-type]


def test_background_export_jobs_rbac_tenant_isolation_and_expiry() -> None:
    """Verifies export jobs enforce RBAC at creation, tenant ownership on download, and expiry purge."""
    db = _FakeDB({
        "clientaccounts": [
            {"_id": ObjectId(), "clientId": ObjectId(), "plan": "Growth", "marketplace": "Flipkart", "amount": 9999, "companyId": "comp-A"},
        ],
    })
    with pytest.raises(PermissionError):
        export_jobs.create_job(
            user_id="emp_a", role="employee", company_id="comp-A", client_id=None,
            report_type="pending_invoices", fmt="csv",
        )

    job = export_jobs.create_job(
        user_id="adm_a", role="admin", company_id="comp-A", client_id=None,
        report_type="plan_clients", fmt="csv", plan="Growth",
    )
    done = export_jobs.execute_job(job.job_id, plan="Growth", db=db)  # type: ignore[arg-type]
    assert done.status == "completed"
    assert os.path.exists(done.file_path)

    # Cross-company or cross-user access must raise PermissionError
    with pytest.raises(PermissionError):
        export_jobs.get_authorized_job(job.job_id, user_id="adm_a", company_id="comp-B")
    with pytest.raises(PermissionError):
        export_jobs.get_authorized_job(job.job_id, user_id="adm_other", company_id="comp-A")

    # Purge after expiration
    purged = export_jobs.purge_expired_exports(now_utc=datetime.now(timezone.utc) + timedelta(hours=30))
    assert purged >= 1
    assert not os.path.exists(done.file_path)


def test_deep_health_and_prometheus_metrics_without_secret_or_pii_leaks() -> None:
    """Verifies /health/live, /health/ready, /health/deep, and low-cardinality /metrics."""
    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "alive"

    deep = client.get("/health/deep")
    assert deep.status_code in (200, 503)
    body = deep.json()
    assert body["status"] in ("ok", "degraded", "unhealthy")
    assert "mongodb" in body["dependencies"]
    assert "chromadb" in body["dependencies"]
    assert "mongodb+srv://" not in deep.text

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "chatbot_http_requests_total" in metrics.text
    assert "chatbot_http_request_duration_seconds_bucket" in metrics.text


def test_sessions_rest_api_crud_idor_and_export() -> None:
    """Verifies /sessions list, search, rename, pin, IDOR protection, export, and delete."""
    tok_a = create_access_token(user_id="sess_user_a", role="employee", company_id="comp-A")
    tok_b = create_access_token(user_id="sess_user_b", role="employee", company_id="comp-A")
    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}

    created = client.post("/sessions", json={"title": "Q1 Revenue Review"}, headers=hdr_a)
    assert created.status_code == 200
    sid = created.json()["session_id"]
    session_manager.save_user_message(sid, "sess_user_a", "Sales revenue batao", company_id="comp-A")

    listed = client.get("/sessions?search=Revenue", headers=hdr_a)
    assert listed.status_code == 200
    assert any(item["session_id"] == sid for item in listed.json())

    # User B must receive 403 on User A's session
    assert client.get(f"/sessions/{sid}", headers=hdr_b).status_code == 403
    assert client.patch(f"/sessions/{sid}", json={"title": "Hacked"}, headers=hdr_b).status_code == 403

    patched = client.patch(f"/sessions/{sid}", json={"title": "Pinned Revenue", "pinned": True}, headers=hdr_a)
    assert patched.status_code == 200
    assert patched.json()["pinned"] is True

    exp = client.post(f"/sessions/{sid}/export?fmt=pdf", headers=hdr_a)
    assert exp.status_code == 200
    assert exp.content.startswith(b"%PDF-1.4")

    deleted = client.delete(f"/sessions/{sid}", headers=hdr_a)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True


def test_historical_trend_bi_and_eval_suite() -> None:
    """Verifies chronological monthly trend math and offline CI evaluation suite."""
    db = _FakeDB({
        "invoices": [
            {"_id": ObjectId(), "status": "Paid", "amount": 10000, "date": datetime(2026, 4, 15, tzinfo=timezone.utc), "companyId": "comp-A"},
            {"_id": ObjectId(), "status": "Paid", "amount": 15000, "date": datetime(2026, 5, 15, tzinfo=timezone.utc), "companyId": "comp-A"},
        ],
        "scoresnapshots": [
            {"_id": ObjectId(), "periodStart": datetime(2026, 4, 1, tzinfo=timezone.utc), "finalScore": 70, "companyId": "comp-A"},
            {"_id": ObjectId(), "periodStart": datetime(2026, 5, 1, tzinfo=timezone.utc), "finalScore": 84, "companyId": "comp-A"},
        ],
    })
    rev_tr = compute_historical_trend(db, role="finance", metric_domain="revenue", company_id="comp-A")  # type: ignore[arg-type]
    assert rev_tr.summary["months_covered"] == 2
    assert rev_tr.summary["trend_direction"] == "improving"
    assert rev_tr.summary["overall_change_percent"] == "50.00"

    kpi_tr = compute_historical_trend(db, role="operations", metric_domain="kpi", company_id="comp-A")  # type: ignore[arg-type]
    assert kpi_tr.summary["trend_direction"] == "improving"
    assert kpi_tr.summary["overall_change_percent"] == "20.00"

    eval_out = run_erp_intelligence_eval()
    assert eval_out["pass_rate"] == 1.0
