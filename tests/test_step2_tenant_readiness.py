"""Tests for Step 2: tenant relationship resolution, Chroma metadata tagging, and dry-run reporting."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any  # Dynamic test fixtures

from bson import ObjectId

from app.rag.incremental_sync import sync_collection_incremental
from app.rag.mongo_catalog import CollectionSpec
from app.rag.mongo_ingest import ingest_collection_structured
from app.rag.record_chunker import chunk_record
from app.rag.sync_state import CheckpointManager
from app.rag.tenant_migration import (
    TenantLookupIndex,
    audit_chroma_tenant_metadata,
    resolve_record_tenant,
    run_tenant_migration_dry_run,
)


class _MemCursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def __iter__(self) -> Any:
        return iter(self._docs)


class _MemCol:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def find(self, query: dict[str, Any] | None = None, proj: dict[str, Any] | None = None) -> _MemCursor:
        del query, proj
        return _MemCursor(self._docs)

    def find_one(self, query: dict[str, Any] | None = None, proj: dict[str, Any] | None = None) -> dict[str, Any] | None:
        del query, proj
        return self._docs[0] if self._docs else None

    def count_documents(self, query: dict[str, Any] | None = None) -> int:
        del query
        return len(self._docs)


class _MemDB:
    def __init__(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self._data = data

    def __getitem__(self, name: str) -> _MemCol:
        return _MemCol(self._data.get(name, []))


class _MemChroma:
    def __init__(self, name: str = "test_col") -> None:
        self.name = name
        self.rows: dict[str, dict[str, Any]] = {}

    def count(self) -> int:
        return len(self.rows)

    def upsert(self, documents: list[str], ids: list[str], metadatas: list[dict[str, Any]]) -> None:
        for cid, doc, meta in zip(ids, documents, metadatas):
            self.rows[cid] = {"doc": doc, "meta": meta}

    def delete(self, where: dict[str, Any] | None = None, ids: list[str] | None = None) -> None:
        if ids:
            for cid in ids:
                self.rows.pop(cid, None)
        if where and "source" in where:
            src = where["source"]
            for cid in [k for k, v in self.rows.items() if v["meta"].get("source") == src]:
                self.rows.pop(cid, None)

    def get(self, where: dict[str, Any] | None = None, include: list[str] | None = None, limit: int = 1000) -> dict[str, Any]:
        del include
        items = list(self.rows.items())
        if where and "doc_key" in where:
            items = [(k, v) for k, v in items if v["meta"].get("doc_key") == where["doc_key"]]
        items = items[:limit]
        return {"ids": [k for k, _ in items], "metadatas": [v["meta"] for _, v in items]}


def test_step2_resolves_workspace_and_never_guesses_or_confuses_client_company() -> None:
    """Verifies legacy collections map via workspace/FKs, reject clientCompany confusion, and flag ambiguity/invalid."""
    u_client = ObjectId()
    u_emp = ObjectId()
    u_other_ws = ObjectId()
    cc_id = ObjectId()
    inv_orphan = ObjectId()

    db = _MemDB({
        "platformworkspaces": [{"_id": ObjectId(), "workspaceId": "ws-alpha"}],
        "users": [
            {"_id": u_client, "role": "client", "workspaceId": "ws-alpha", "email": "cl@alpha.example"},
            {"_id": u_emp, "role": "employee", "workspaceId": "ws-alpha", "email": "emp@alpha.example"},
            {"_id": u_other_ws, "role": "client", "workspaceId": "ws-beta", "email": "dup@example.com"},
            {"_id": ObjectId(), "role": "client", "workspaceId": "ws-alpha", "email": "dup@example.com"},
        ],
        "clientcompanies": [{"_id": cc_id, "clientId": u_client, "name": "BrandCo"}],
        "clientaccounts": [
            # Real production pattern: companyId stores clientcompanies._id, NOT tenant workspace
            {"_id": ObjectId(), "companyId": cc_id, "clientId": u_client, "plan": "Growth"},
        ],
        "invoices": [
            {"_id": ObjectId(), "invoiceNumber": "INV-MAPPED", "client": {"id": u_client, "email": "cl@alpha.example"}},
            {"_id": ObjectId(), "invoiceNumber": "INV-DUP-EMAIL", "client": {"email": "dup@example.com"}},
            {"_id": inv_orphan, "invoiceNumber": "INV-ORPHAN", "client": {"email": "nobody@missing.example"}},
            {"_id": ObjectId(), "invoiceNumber": "INV-MISMATCH", "workspaceId": "ws-beta", "client": {"id": u_client}},
        ],
        "tasks": [
            {"_id": ObjectId(), "taskId": "TSK-1", "client": {"id": u_client}, "assignee": {"id": u_emp}},
            {"_id": ObjectId(), "taskId": "TSK-CROSS-WS", "client": {"id": u_other_ws}, "assignee": {"id": u_emp}},
        ],
    })

    idx = TenantLookupIndex.from_database(db)  # type: ignore[arg-type]

    # clientaccounts resolves to ws-alpha (not cc_id) + client_id
    acc_doc = db["clientaccounts"]._docs[0]
    res_acc = resolve_record_tenant(acc_doc, "clientaccounts", index=idx)
    assert res_acc.status == "mapped"
    assert res_acc.company_id == "ws-alpha"
    assert res_acc.client_id == str(u_client)

    invs = db["invoices"]._docs
    assert resolve_record_tenant(invs[0], "invoices", index=idx).status == "mapped"
    assert resolve_record_tenant(invs[0], "invoices", index=idx).company_id == "ws-alpha"
    assert resolve_record_tenant(invs[1], "invoices", index=idx).status == "ambiguous"
    assert resolve_record_tenant(invs[1], "invoices", index=idx).company_id is None
    assert resolve_record_tenant(invs[2], "invoices", index=idx).status == "missing"
    assert resolve_record_tenant(invs[2], "invoices", index=idx).company_id is None
    assert resolve_record_tenant(invs[3], "invoices", index=idx).status == "invalid"

    tasks = db["tasks"]._docs
    assert resolve_record_tenant(tasks[0], "tasks", index=idx).company_id == "ws-alpha"
    assert resolve_record_tenant(tasks[1], "tasks", index=idx).status == "ambiguous"

    # Dry-run report aggregates accurately and marks strict isolation unsafe due to missing/ambiguous/invalid
    report = run_tenant_migration_dry_run(db=db)  # type: ignore[arg-type]
    assert report["reachable"] is True
    assert report["totals"]["mapped"] >= 4
    assert report["totals"]["missing"] >= 1
    assert report["totals"]["ambiguous"] >= 2
    assert report["totals"]["invalid"] >= 1
    assert report["strict_isolation_safe_to_enable"] is False


def test_step2_newly_indexed_chroma_chunks_include_company_and_client_metadata(tmp_path: Path) -> None:
    """Verifies ingest_collection_structured and sync_collection_incremental tag Chroma chunks accurately."""
    u_client = ObjectId()
    cc_id = ObjectId()
    db = _MemDB({
        "platformworkspaces": [{"_id": ObjectId(), "workspaceId": "ws-alpha"}],
        "users": [{"_id": u_client, "role": "client", "workspaceId": "ws-alpha", "email": "cl@alpha.example"}],
        "clientcompanies": [{"_id": cc_id, "clientId": u_client, "name": "AlphaBrand"}],
        "clientaccounts": [{
            "_id": ObjectId(),
            "companyId": cc_id,
            "clientId": u_client,
            "marketplace": "Amazon",
            "plan": "Growth",
            "updatedAt": datetime(2026, 11, 20, tzinfo=timezone.utc),
        }],
    })
    idx = TenantLookupIndex.from_database(db)  # type: ignore[arg-type]
    acc = db["clientaccounts"]._docs[0]
    chunks = chunk_record(acc, "Account Growth", "clientaccounts", "sales", "employee", tenant_index=idx)
    assert chunks[0].metadata["company_id"] == "ws-alpha"
    assert chunks[0].metadata["client_id"] == str(u_client)

    chroma = _MemChroma()
    spec = CollectionSpec("clientaccounts", "sales", "employee")
    ingest_collection_structured(db, spec, chroma, tenant_index=idx)  # type: ignore[arg-type]
    audit = audit_chroma_tenant_metadata(chroma)
    assert audit["total_chunks"] == 1
    assert audit["with_company_id"] == 1
    assert audit["missing_company_id"] == 0
    assert audit["with_client_id"] == 1

    chroma2 = _MemChroma()
    ckpt = CheckpointManager(checkpoint_path=tmp_path / "ckpt.json")
    sync_collection_incremental(db, spec, chroma2, ckpt, tenant_index=idx)  # type: ignore[arg-type]
    audit2 = audit_chroma_tenant_metadata(chroma2)
    assert audit2["with_company_id"] == 1 and audit2["with_client_id"] == 1


def test_step2_unreachable_mongo_stops_and_reports_not_tested(monkeypatch: Any) -> None:
    """Verifies dry-run stops and reports NOT TESTED instead of simulating live DB success."""
    monkeypatch.setattr("app.rag.mongo_ingest._connect_mongo", lambda: (_ for _ in ()).throw(RuntimeError("Atlas timeout")))
    res = run_tenant_migration_dry_run(db=None)
    assert res["reachable"] is False
    assert res["status"] == "NOT TESTED"
    assert res["strict_isolation_safe_to_enable"] is False
