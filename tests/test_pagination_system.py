"""Comprehensive unit & HTTP API tests covering ChatGPT-style server pagination & all 10 edge cases."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import patch

from bson import ObjectId
from fastapi.testclient import TestClient

from app.auth.jwt import create_access_token
from app.main import app
from app.middleware.rate_limit import limiter
from app.rag.entity_pagination import DEFAULT_PAGE_SIZE, MAX_BATCH_SIZE, build_pagination_meta


class _TrackingCursor:
    """In-memory MongoDB cursor verifying DB-level .sort().skip().limit() without full load."""

    def __init__(self, docs: list[dict[str, Any]], stats: dict[str, int]) -> None:
        self._docs = list(docs)
        self._stats = stats
        self._skipped = 0
        self._limited: int | None = None

    def sort(self, spec: Any, direction: int = 1) -> _TrackingCursor:
        if isinstance(spec, list):
            for field_name, d_dir in reversed(spec):
                self._docs.sort(key=lambda r: str(r.get(field_name) or ""), reverse=(d_dir < 0))
        else:
            self._docs.sort(key=lambda r: str(r.get(spec) or ""), reverse=(direction < 0))
        return self

    def max_time_ms(self, ms: int) -> _TrackingCursor:
        del ms
        return self

    def skip(self, n: int) -> _TrackingCursor:
        self._skipped = max(0, n)
        self._docs = self._docs[self._skipped :]
        return self

    def limit(self, n: int) -> _TrackingCursor:
        self._limited = max(0, n)
        self._docs = self._docs[: self._limited]
        return self

    def __iter__(self) -> Any:
        self._stats["yielded_docs"] += len(self._docs)
        return iter(self._docs)


class _TrackingCollection:
    """In-memory MongoDB collection implementing find/count_documents and DB filter ops."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)
        self.stats = {"find_calls": 0, "count_calls": 0, "yielded_docs": 0}

    @staticmethod
    def _val(doc: dict[str, Any], path: str) -> Any:
        cur: Any = doc
        for part in path.split("."):
            if not isinstance(cur, dict):
                return None
            cur = cur.get(part)
        return cur

    @classmethod
    def _match(cls, doc: dict[str, Any], filt: dict[str, Any]) -> bool:
        if not filt:
            return True
        if "$and" in filt:
            return all(cls._match(doc, sub) for sub in filt["$and"])
        if "$or" in filt:
            return any(cls._match(doc, sub) for sub in filt["$or"])
        for k, cond in filt.items():
            v = cls._val(doc, k)
            if isinstance(cond, dict):
                if "$in" in cond:
                    if isinstance(v, list):
                        if not any(x in cond["$in"] for x in v):
                            return False
                    elif v not in cond["$in"]:
                        return False
                if "$regex" in cond:
                    import re  # noqa: PLC0415

                    flags = re.IGNORECASE if "i" in str(cond.get("$options", "")) else 0
                    if not re.search(str(cond["$regex"]), str(v or ""), flags):
                        return False
            elif v != cond:
                return False
        return True

    def find(self, filt: dict[str, Any] | None = None) -> _TrackingCursor:
        self.stats["find_calls"] += 1
        matched = [d for d in self._docs if self._match(d, filt or {})]
        return _TrackingCursor(matched, self.stats)

    def count_documents(self, filt: dict[str, Any] | None = None, maxTimeMS: int = 2500) -> int:
        del maxTimeMS
        self.stats["count_calls"] += 1
        return sum(1 for d in self._docs if self._match(d, filt or {}))


class _TrackingDB:
    def __init__(self, cols: dict[str, _TrackingCollection]) -> None:
        self._cols = cols

    def __getitem__(self, name: str) -> _TrackingCollection:
        return self._cols.get(name, _TrackingCollection([]))


def _make_users(count: int, *, duplicate_oid: bool = False) -> list[dict[str, Any]]:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    docs: list[dict[str, Any]] = []
    shared_oid = ObjectId()
    for i in range(count):
        oid = shared_oid if (duplicate_oid and i in (19, 20)) else ObjectId()
        docs.append({
            "_id": oid,
            "name": f"Client {i + 1:03d}",
            "role": "client",
            "status": "active" if i % 2 == 0 else "inactive",
            "plan": "Elite" if i % 3 == 0 else "Basic",
            "companyId": "comp-1",
            "createdAt": (base + timedelta(minutes=i)).isoformat(),
            "password": "secret-should-strip",
        })
    return docs


def test_pagination_meta_boundary_counts() -> None:
    """Validates exact PaginationMeta across 0, 10, 20, 21, and 100 records."""
    assert DEFAULT_PAGE_SIZE == 20

    m0 = build_pagination_meta(0, page=1, page_size=20)
    assert (m0.currentPage, m0.pageSize, m0.totalRecords, m0.totalPages, m0.hasNextPage, m0.hasPreviousPage) == (1, 20, 0, 0, False, False)

    m10 = build_pagination_meta(10, page=1, page_size=20)
    assert (m10.totalRecords, m10.totalPages, m10.hasNextPage, m10.hasPreviousPage) == (10, 1, False, False)

    m20 = build_pagination_meta(20, page=1, page_size=20)
    assert (m20.totalRecords, m20.totalPages, m20.hasNextPage, m20.hasPreviousPage) == (20, 1, False, False)

    m21_p1 = build_pagination_meta(21, page=1, page_size=20)
    assert (m21_p1.totalRecords, m21_p1.totalPages, m21_p1.hasNextPage, m21_p1.hasPreviousPage) == (21, 2, True, False)

    m21_p2 = build_pagination_meta(21, page=2, page_size=20)
    assert (m21_p2.totalRecords, m21_p2.totalPages, m21_p2.hasNextPage, m21_p2.hasPreviousPage) == (21, 2, False, True)

    m100 = build_pagination_meta(100, page=1, page_size=20)
    assert m100.model_dump() == {
        "currentPage": 1,
        "pageSize": 20,
        "totalRecords": 100,
        "totalPages": 5,
        "hasNextPage": True,
        "hasPreviousPage": False,
    }


def test_api_resource_db_pagination_record_count_boundaries_and_memory_efficiency() -> None:
    """Tests 0, 10, 20, 21, and 105 records over GET /api/resource without loading full dataset."""
    limiter.reset()
    client = TestClient(app)
    tok = create_access_token("adm-1", "super-admin")
    headers = {"Authorization": f"Bearer {tok}"}

    for count, exp_pages, exp_p1_len, exp_has_next in [
        (0, 0, 0, False),
        (10, 1, 10, False),
        (20, 1, 20, False),
        (21, 2, 20, True),
        (105, 6, 20, True),
    ]:
        users_col = _TrackingCollection(_make_users(count))
        db = _TrackingDB({"users": users_col})
        with patch("app.api.resources._get_read_db", return_value=db):
            resp = client.get("/api/resource?resource=clients&page=1&limit=20", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["data"]) == exp_p1_len
        assert body["pagination"] == {
            "currentPage": 1,
            "pageSize": 20,
            "totalRecords": count,
            "totalPages": exp_pages,
            "hasNextPage": exp_has_next,
            "hasPreviousPage": False,
        }
        # Only 1 page worth of docs fetched from cursor
        assert users_col.stats["yielded_docs"] == exp_p1_len
        assert all("password" not in row for row in body["data"])

    # Walk all 6 pages of 105 records -> exact 20,20,20,20,20,5 with zero duplicates
    big_col = _TrackingCollection(_make_users(105))
    big_db = _TrackingDB({"users": big_col})
    collected_ids: list[str] = []
    with patch("app.api.resources._get_read_db", return_value=big_db):
        for page_num in range(1, 7):
            resp = client.get(f"/api/resource/clients?page={page_num}&limit=20", headers=headers)
            assert resp.status_code == 200
            pg = resp.json()
            assert pg["pagination"]["currentPage"] == page_num
            assert pg["pagination"]["hasPreviousPage"] is (page_num > 1)
            assert pg["pagination"]["hasNextPage"] is (page_num < 6)
            collected_ids.extend(r["_id"] for r in pg["data"])
    assert len(collected_ids) == 105
    assert len(set(collected_ids)) == 105
    assert big_col.stats["yielded_docs"] == 105
    limiter.reset()


def test_api_resource_validation_search_filter_sort_and_rbac() -> None:
    """Verifies page/limit validation, search + status/plan filters, deterministic sorting, and RBAC."""
    limiter.reset()
    client = TestClient(app)
    emp_tok = create_access_token("emp-1", "employee", company_id="comp-1")
    fin_tok = create_access_token("fin-1", "finance", company_id="comp-1")
    emp_headers = {"Authorization": f"Bearer {emp_tok}"}
    fin_headers = {"Authorization": f"Bearer {fin_tok}"}

    users_col = _TrackingCollection(_make_users(50))
    invoices_col = _TrackingCollection([
        {"_id": ObjectId(), "invoiceNumber": "INV-1", "status": "paid", "companyId": "comp-1", "createdAt": "2026-01-01T00:00:00Z"},
    ])
    db = _TrackingDB({"users": users_col, "invoices": invoices_col})

    with patch("app.api.resources._get_read_db", return_value=db):
        # Invalid page & limit rejected cleanly with 422; unsafe sort field rejected with 400
        assert client.get("/api/resource?resource=clients&page=0&limit=20", headers=emp_headers).status_code == 422
        assert client.get(f"/api/resource?resource=clients&page=1&limit={MAX_BATCH_SIZE + 1}", headers=emp_headers).status_code == 422
        assert client.get("/api/resource?resource=clients&sort_by=$where", headers=emp_headers).status_code == 400

        # Search + filter + ascending sort by name
        filtered = client.get(
            "/api/resource?resource=clients&status=active&plan=Elite&q=Client&sort_by=name&sort_dir=asc&page=1&limit=20",
            headers=emp_headers,
        )
        assert filtered.status_code == 200
        fbody = filtered.json()
        assert fbody["pagination"]["totalRecords"] > 0
        assert all(r["status"] == "active" and r["plan"] == "Elite" for r in fbody["data"])
        names = [r["name"] for r in fbody["data"]]
        assert names == sorted(names)

        # RBAC: employee cannot read finance invoices or restricted secret collections
        assert client.get("/api/resource?resource=invoices", headers=emp_headers).status_code == 403
        assert client.get("/api/resource?resource=otps", headers=emp_headers).status_code == 403
        # Finance role CAN read invoices
        assert client.get("/api/resource?resource=invoices", headers=fin_headers).status_code == 200
    limiter.reset()
