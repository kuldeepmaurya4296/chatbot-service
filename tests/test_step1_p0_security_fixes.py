"""Regression and adversarial tests for Step 1 P0 security defects (#1, #3, #4)."""
from __future__ import annotations

import re
from typing import Any  # Dynamic spy DB and FastAPI payloads

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient

from app.auth.jwt import create_access_token
from app.config import settings
from app.main import app
from app.middleware.rate_limit import limiter
from app.rag import reporting
from app.rag.relationship_engine import _reconstruct_raw_ids
from app.rag.session_manager import reset_memory_store, session_manager

client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_state() -> Any:
    limiter.reset()
    reset_memory_store()
    yield
    reset_memory_store()


def test_defect1_reporting_never_falls_back_to_empty_filter_and_escapes_regex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies None tenant filters fail closed before DB find() and regex metacharacters in plan are escaped."""
    class _SpyCursor:
        def __init__(self, docs: list[dict[str, Any]]) -> None:
            self._docs = docs

        def limit(self, n: int) -> list[dict[str, Any]]:
            return self._docs[:n]

    class _SpyCol:
        def __init__(self) -> None:
            self.queries: list[dict[str, Any]] = []

        def find(self, q: dict[str, Any]) -> _SpyCursor:
            self.queries.append(q)
            return _SpyCursor([])

    class _SpyDB:
        def __init__(self) -> None:
            self.col = _SpyCol()

        def __getitem__(self, name: str) -> _SpyCol:
            return self.col

    spy_db = _SpyDB()

    # 1. Force build_tenant_mongo_filter -> None and confirm NO unfiltered db.find({}) runs
    with monkeypatch.context() as mp:
        mp.setattr(reporting, "build_tenant_mongo_filter", lambda *a, **k: None)
        with pytest.raises(PermissionError):
            reporting.generate_filtered_report(
                "pending_invoices", role="finance", company_id="comp-A", db=spy_db  # type: ignore[arg-type]
            )
        assert {} not in spy_db.col.queries
        assert all("comp-A" in str(q) for q in spy_db.col.queries)
        spy_db.col.queries.clear()
        with pytest.raises(PermissionError):
            reporting.generate_filtered_report(
                "plan_clients", role="admin", plan="Growth", company_id="comp-A", db=spy_db  # type: ignore[arg-type]
            )
        assert spy_db.col.queries == []

    # 2. strict require_tenant_isolation=True with missing company_id fails closed with zero DB queries
    with monkeypatch.context() as mp:
        mp.setattr(settings, "require_tenant_isolation", True)
        with pytest.raises(PermissionError):
            reporting.generate_filtered_report("pending_invoices", role="finance", company_id=None, db=spy_db)  # type: ignore[arg-type]
        with pytest.raises(PermissionError):
            reporting.generate_filtered_report("plan_clients", role="admin", company_id=None, db=spy_db)  # type: ignore[arg-type]
        with pytest.raises(PermissionError):
            reporting.export_jobs.get_authorized_job("nonexistent", user_id="u1", company_id=None)
        assert spy_db.col.queries == []

    # 3. Verify plan regex metacharacters are safely escaped with re.escape()
    with monkeypatch.context() as mp:
        mp.setattr(settings, "require_tenant_isolation", False)
        reporting.generate_filtered_report(
            "plan_clients", role="admin", plan="Growth.*[a-z](test)+", company_id="comp-A", db=spy_db  # type: ignore[arg-type]
        )
    assert len(spy_db.col.queries) == 1
    assert spy_db.col.queries[0]["$and"][0]["plan"]["$regex"] == re.escape("Growth.*[a-z](test)+")


def test_defect3_sessions_enforce_company_id_across_all_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies identical user_ids in Company A and Company B are strictly isolated across /sessions."""
    tok_a = create_access_token("shared_user", "employee", company_id="comp-A")
    tok_b = create_access_token("shared_user", "employee", company_id="comp-B")
    tok_no_co = create_access_token("shared_user", "employee")
    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}
    hdr_no_co = {"Authorization": f"Bearer {tok_no_co}"}

    # 1. Create sessions under identical user_id for Comp A and Comp B
    resp_a = client.post("/sessions", json={"title": "Alpha Quarterly Plan"}, headers=hdr_a)
    resp_b = client.post("/sessions", json={"title": "Beta Secret Plan"}, headers=hdr_b)
    assert resp_a.status_code == 200 and resp_b.status_code == 200
    sid_a = resp_a.json()["session_id"]
    sid_b = resp_b.json()["session_id"]
    assert resp_a.json()["company_id"] == "comp-A"

    session_manager.save_user_message(sid_a, "shared_user", "Alpha confidential query", company_id="comp-A")
    session_manager.save_user_message(sid_b, "shared_user", "Beta confidential query", company_id="comp-B")

    # 2. List & Search only return sessions inside caller's company
    list_a = client.get("/sessions?search=Plan", headers=hdr_a).json()
    assert [s["session_id"] for s in list_a] == [sid_a]
    list_b = client.get("/sessions?search=Plan", headers=hdr_b).json()
    assert [s["session_id"] for s in list_b] == [sid_b]

    # 3. Cross-company retrieve, rename, pin, archive, export, and delete ALL return 403
    assert client.get(f"/sessions/{sid_a}", headers=hdr_b).status_code == 403
    assert client.patch(f"/sessions/{sid_a}", json={"title": "Tampered", "pinned": True}, headers=hdr_b).status_code == 403
    assert client.post(f"/sessions/{sid_a}/update", json={"archived": True}, headers=hdr_b).status_code == 403
    assert client.post(f"/sessions/{sid_a}/export?fmt=json", headers=hdr_b).status_code == 403
    assert client.delete(f"/sessions/{sid_a}", headers=hdr_b).status_code == 403
    assert client.post(f"/sessions/{sid_a}/delete", headers=hdr_b).status_code == 403

    # Also omitting company_id cannot read a comp-A session
    assert client.get(f"/sessions/{sid_a}", headers=hdr_no_co).status_code == 403

    # 4. Same user within Comp A still owns full lifecycle cleanly
    assert client.get(f"/sessions/{sid_a}", headers=hdr_a).status_code == 200
    assert client.post(f"/sessions/{sid_a}/export?fmt=csv", headers=hdr_a).status_code == 200
    assert client.patch(f"/sessions/{sid_a}", json={"pinned": True, "archived": True}, headers=hdr_a).status_code == 200

    # 5. Strict tenant mode fails closed when company_id is absent
    monkeypatch.setattr(settings, "require_tenant_isolation", True)
    assert client.get("/sessions", headers=hdr_no_co).status_code == 403
    assert client.post("/sessions", json={"title": "NoTenant"}, headers=hdr_no_co).status_code == 403


def test_defect4_reconstruct_raw_ids_enforces_tenant_and_rbac_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies _reconstruct_raw_ids applies RBAC and company_id filtering on intermediate relationship hops."""
    oid_a = ObjectId()
    oid_b = ObjectId()
    docs_in_db = [
        {"_id": oid_a, "companyId": "comp-A", "plan": "Enterprise"},
        {"_id": oid_b, "companyId": "comp-B", "plan": "Competitor"},
    ]

    class _Col:
        def __init__(self) -> None:
            self.seen_filters: list[dict[str, Any]] = []

        def find(self, q: dict[str, Any]) -> list[dict[str, Any]]:
            self.seen_filters.append(q)
            matched: list[dict[str, Any]] = []
            for d in docs_in_db:
                q_str = str(q)
                if "comp-A" in q_str and d["companyId"] != "comp-A":
                    continue
                matched.append(d)
            return matched

    class _DB:
        def __init__(self) -> None:
            self.col = _Col()

        def __getitem__(self, name: str) -> _Col:
            return self.col

    db = _DB()
    # Caller from comp-A passes IDs pointing to both comp-A and comp-B -> ONLY comp-A doc returned
    res = _reconstruct_raw_ids(
        [{"_id": str(oid_a)}, {"_id": str(oid_b)}],
        db,  # type: ignore[arg-type]
        "clientaccounts",
        role="employee",
        company_id="comp-A",
    )
    assert len(res) == 1
    assert res[0]["_id"] == oid_a
    assert "comp-A" in str(db.col.seen_filters[0])

    # Client role must be blocked from non-self collection (invoices / leads) without touching DB
    blocked_res = _reconstruct_raw_ids(
        [{"_id": str(oid_a)}],
        db,  # type: ignore[arg-type]
        "invoices",
        role="client",
        client_id="cli-1",
        company_id="comp-A",
    )
    assert blocked_res == []

    # Strict tenant isolation with missing company_id returns [] without querying DB
    monkeypatch.setattr(settings, "require_tenant_isolation", True)
    prev_queries = len(db.col.seen_filters)
    assert _reconstruct_raw_ids(
        [{"_id": str(oid_a)}],
        db,  # type: ignore[arg-type]
        "clientaccounts",
        role="employee",
        company_id=None,
    ) == []
    assert len(db.col.seen_filters) == prev_queries
