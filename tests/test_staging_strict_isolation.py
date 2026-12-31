"""Comprehensive acceptance tests for staging tenant migration, Chroma __global__ indexing, and strict isolation."""
from __future__ import annotations

import hashlib
from typing import Any  # Dynamic BSON/MongoDB and ChromaDB fixtures

import chromadb
import pytest
from bson import ObjectId
from fastapi.testclient import TestClient

from app.auth.jwt import create_access_token
from app.config import settings, validate_staging_isolation_environment
from app.main import app
from app.middleware.rate_limit import limiter
from app.rag.bm25 import get_bm25_index, invalidate_bm25_cache
from app.rag.cross_module_analytics import compute_revenue_vs_target_bi
from app.rag.entity_lookup import invalidate_entity_cache, lookup_entity_360
from app.rag.entity_pagination import build_tenant_mongo_filter
from app.rag.entity_tools import search_entity
from app.rag.identity import invalidate_identity_cache, resolve_user_identity
from app.rag.mongo_catalog import CollectionSpec
from app.rag.mongo_ingest import ingest_collection_structured
from app.rag.query_planner import plan_natural_language_query, validate_query_plan
from app.rag.record_chunker import chunk_record
from app.rag.relationship_engine import _reconstruct_raw_ids, explore_relationships
from app.rag.reporting import ExportJobManager, generate_filtered_report
from app.rag.retriever import _build_where_clause, invalidate_collection_cache, retrieve
from app.rag.session_manager import reset_memory_store, session_manager
from app.rag.tenant_migration import (
    GLOBAL_TENANT_SCOPE,
    TenantLookupIndex,
    audit_chroma_tenant_metadata,
    execute_staging_tenant_backfill,
    resolve_record_tenant,
    rollback_staging_tenant_backfill,
    run_tenant_migration_dry_run,
    verify_staging_target,
)

client = TestClient(app)


class _MemCursor:
    """In-memory pymongo cursor mock supporting sort, limit, and iteration."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def sort(self, key: Any, direction: int = 1) -> _MemCursor:
        del key, direction
        return self

    def limit(self, n: int) -> _MemCursor:
        self._docs = self._docs[:n]
        return self

    def __iter__(self) -> Any:
        return iter(self._docs)


def _match(doc: dict[str, Any], filt: dict[str, Any]) -> bool:
    """Evaluates subset of MongoDB query operators for isolated multi-tenant fixtures."""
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
        val = doc.get(k.split(".")[0]) if "." not in k else (doc.get(k.split(".")[0]) or {}).get(k.split(".")[1])
        if isinstance(cond, dict):
            if "$exists" in cond and bool(k in doc) != bool(cond["$exists"]):
                return False
            if "$ne" in cond and val == cond["$ne"]:
                return False
            if "$in" in cond and val not in cond["$in"]:
                return False
            if "$regex" in cond:
                import re  # noqa: PLC0415

                flags = re.IGNORECASE if "i" in cond.get("$options", "") else 0
                if not re.search(cond["$regex"], str(val or ""), flags):
                    return False
        elif val != cond:
            return False
    return True


class _MemCol:
    """In-memory MongoDB collection supporting idempotent update_one and upsert."""

    def __init__(self, docs: list[dict[str, Any]] | None = None) -> None:
        self._docs = list(docs or [])

    def find(self, filt: dict[str, Any] | None = None, proj: dict[str, int] | None = None) -> _MemCursor:
        del proj
        q = filt or {}
        return _MemCursor([d for d in self._docs if _match(d, q)])

    def find_one(self, filt: dict[str, Any] | None = None, proj: dict[str, int] | None = None) -> dict[str, Any] | None:
        del proj
        q = filt or {}
        for d in self._docs:
            if _match(d, q):
                return d
        return None

    def count_documents(self, filt: dict[str, Any] | None = None, **kwargs: Any) -> int:
        del kwargs
        q = filt or {}
        return sum(1 for d in self._docs if _match(d, q))

    def update_one(self, filt: dict[str, Any], update: dict[str, Any], upsert: bool = False) -> Any:
        doc = self.find_one(filt)
        if doc is None:
            if not upsert:
                return type("_Res", (), {"modified_count": 0})()
            doc = {"_id": filt.get("_id", ObjectId())}
            self._docs.append(doc)
        if "$set" in update:
            doc.update(update["$set"])
        if "$unset" in update:
            for k in update["$unset"]:
                doc.pop(k, None)
        return type("_Res", (), {"modified_count": 1})()

    def index_information(self) -> dict[str, Any]:
        return {"_id_": {"key": [("_id", 1)]}}


class _MemDB:
    """In-memory MongoDB database container for staging backfill & rollback verification."""

    def __init__(self, name: str, data: dict[str, list[dict[str, Any]]]) -> None:
        self.name = name
        self._data = {k: _MemCol(v) for k, v in data.items()}

    def list_collection_names(self) -> list[str]:
        return list(self._data.keys())

    def __getitem__(self, name: str) -> _MemCol:
        if name not in self._data:
            self._data[name] = _MemCol([])
        return self._data[name]


@pytest.fixture(autouse=True)
def _reset_isolation_state() -> Any:
    limiter.reset()
    reset_memory_store()
    invalidate_entity_cache()
    invalidate_identity_cache()
    invalidate_bm25_cache()
    invalidate_collection_cache()
    yield
    reset_memory_store()
    invalidate_entity_cache()
    invalidate_identity_cache()
    invalidate_bm25_cache()
    invalidate_collection_cache()


def _build_phase_a_staging_fixture() -> tuple[_MemDB, dict[str, Any]]:
    """Constructs realistic mirror of newly discovered FKs, manual-review portals, and orphans."""
    u_emp = ObjectId()
    u_cli = ObjectId()
    team_id = ObjectId()
    dep_id = ObjectId()
    kdef_id = ObjectId()
    ka_mapped_id = ObjectId()
    task_mapped_id = ObjectId()
    inv_orphan_id = ObjectId()
    cc_id = ObjectId()

    db = _MemDB(
        "fakhri2_0_staging",
        {
            "platformworkspaces": [{"_id": ObjectId(), "workspaceId": "ws-staging"}],
            "users": [
                {"_id": u_emp, "role": "employee", "workspaceId": "ws-staging", "departmentId": dep_id, "name": "Dev Emp"},
                {"_id": u_cli, "role": "client", "workspaceId": "ws-staging", "email": "cli@ws.example", "name": "Dev Client"},
            ],
            "departments": [{"_id": dep_id, "code": "DEP-SALES", "name": "Sales"}],
            "teams": [{"_id": team_id, "name": "Team Alpha", "leadId": u_emp}],
            "kpidefinitions": [{"_id": kdef_id, "code": "SALES_TOTAL_REVENUE", "unit": "₹"}],
            "kpiassignments": [
                {"_id": ka_mapped_id, "kpiDefinitionId": kdef_id, "scopeType": "user", "scopeId": u_emp},
                {"_id": ObjectId(), "kpiDefinitionId": kdef_id, "scopeType": "user", "scopeId": ObjectId(), "sourceAssignmentId": ka_mapped_id, "status": "inactive"},
            ],
            "kpitargets": [{"_id": ObjectId(), "kpiDefinitionId": kdef_id, "approvedBy": u_emp, "targetValue": 50000}],
            "tasks": [{"_id": task_mapped_id, "taskId": "TSK-1", "client": {"id": u_cli}, "assignee": {"id": u_emp}}],
            "approvalrequests": [{"_id": ObjectId(), "type": "task_completion", "ref": {"model": "Task", "id": task_mapped_id}, "requestedBy": ObjectId()}],
            "leads": [
                {"_id": ObjectId(), "name": "CRM Team Lead", "teamId": team_id},
                {"_id": ObjectId(), "name": "Web Portal Lead", "source": "website", "email": "web@external.example"},
            ],
            "clientcompanies": [{"_id": cc_id, "clientId": u_cli, "name": "BrandCo"}],
            "clientaccounts": [{"_id": ObjectId(), "companyId": ObjectId(), "clientId": ObjectId(), "managerId": u_emp, "plan": "Growth"}],
            "flexsellattributions": [{"_id": ObjectId(), "fakhriUserId": u_emp, "flexsellCustomerId": "FS-1"}],
            "invoices": [{"_id": inv_orphan_id, "invoiceNumber": "INV-OLD-1", "client": {"email": "deleted@old.example"}, "amount": 5000}],
            "faqs": [{"_id": ObjectId(), "question": "What are support hours?", "answer": "Mon-Fri 10am-6pm IST."}],
        },
    )
    ids = {"inv_orphan_id": inv_orphan_id, "u_cli": u_cli}
    return db, ids


def test_phase_a_and_b_fk_resolution_safety_guards_idempotency_and_rollback(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies new deterministic FKs, production block, idempotent backfill, and exact rollback."""
    db, ids = _build_phase_a_staging_fixture()
    monkeypatch.setattr(settings, "app_env", "staging")
    monkeypatch.setattr(settings, "mongodb_db_name", "fakhri2_0_staging")
    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path / "staging_chroma"))
    monkeypatch.setenv("SYNC_CHECKPOINT_PATH", str(tmp_path / "staging_ckpt.json"))

    # Phase A dry-run validates deterministic FK mappings without guessing orphans/manual review
    rep = run_tenant_migration_dry_run(db=db)  # type: ignore[arg-type]
    assert rep["totals"]["ambiguous"] == 0
    assert rep["totals"]["invalid"] == 0
    assert rep["totals"]["global_shared"] == 1
    assert rep["per_collection"]["leads"]["classification"]["requires_manual_review"] == 1
    assert rep["per_collection"]["leads"]["classification"]["safely_mappable"] == 1
    assert rep["per_collection"]["invoices"]["classification"]["unresolved"] == 1
    assert rep["strict_isolation_safe_to_enable"] is False

    # Production DB protection refuses backfill even with approved=True
    prod_db = _MemDB("fakhri2_0", {})
    with pytest.raises(PermissionError):
        verify_staging_target(prod_db, target_db_name="fakhri2_0", approved=True)  # type: ignore[arg-type]
    with pytest.raises(PermissionError):
        execute_staging_tenant_backfill(db, target_db_name="fakhri2_0_staging", approved=False)  # type: ignore[arg-type]

    # Execute approved staging backfill idempotently
    exec_res = execute_staging_tenant_backfill(db, target_db_name="fakhri2_0_staging", approved=True)  # type: ignore[arg-type]
    assert exec_res["total_updated"] == 12
    assert db["approvalrequests"]._docs[0]["workspaceId"] == "ws-staging"
    assert db["leads"]._docs[0]["workspaceId"] == "ws-staging"
    assert db["clientaccounts"]._docs[0]["workspaceId"] == "ws-staging"
    assert db["clientaccounts"]._docs[0]["companyId"] != "ws-staging"
    assert "workspaceId" not in db["leads"]._docs[1]  # Web intake untouched
    assert "workspaceId" not in db["invoices"]._docs[0]  # Unresolved orphan untouched & never deleted
    assert db["invoices"]._docs[0]["_id"] == ids["inv_orphan_id"]

    # Second run is a clean idempotent no-op
    exec_res_2 = execute_staging_tenant_backfill(db, target_db_name="fakhri2_0_staging", approved=True)  # type: ignore[arg-type]
    assert exec_res_2["total_updated"] == 0

    # Rollback restores exact pre-migration field presence
    reverted = rollback_staging_tenant_backfill(db, exec_res["rollback_manifest"], target_db_name="fakhri2_0_staging")  # type: ignore[arg-type]
    assert reverted == 12
    assert "workspaceId" not in db["approvalrequests"]._docs[0]
    assert "workspaceId" not in db["leads"]._docs[0]


def test_phase_c_two_synthetic_companies_and_global_shared_in_real_chroma_and_bm25(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests ChromaDB + BM25 isolation using two synthetic companies plus approved __global__ catalog chunks."""
    u_a, u_b = ObjectId(), ObjectId()
    cli_a = ObjectId()
    db = _MemDB(
        "fakhri2_0_staging",
        {
            "platformworkspaces": [{"_id": ObjectId(), "workspaceId": "comp-alpha"}, {"_id": ObjectId(), "workspaceId": "comp-beta"}],
            "users": [
                {"_id": u_a, "role": "employee", "workspaceId": "comp-alpha", "name": "Alpha Lead"},
                {"_id": cli_a, "role": "client", "workspaceId": "comp-alpha", "name": "Alpha Client"},
                {"_id": u_b, "role": "employee", "workspaceId": "comp-beta", "name": "Beta Lead"},
            ],
            "tasks": [
                {"_id": ObjectId(), "taskId": "TSK-A1", "title": "Alpha Confidential Launch", "assignee": {"id": u_a}},
                {"_id": ObjectId(), "taskId": "TSK-B1", "title": "Beta Secret Acquisition", "assignee": {"id": u_b}},
            ],
            "faqs": [{"_id": ObjectId(), "question": "What is standard GST rate?", "answer": "Standard GST rate is 18%."}],
        },
    )
    idx = TenantLookupIndex.from_database(db)  # type: ignore[arg-type]
    chroma_dir = str(tmp_path / "staging_chroma")
    monkeypatch.setattr(settings, "chroma_persist_dir", chroma_dir)
    monkeypatch.setattr(settings, "chroma_collection", "staging_iso")
    monkeypatch.setattr(settings, "chunking_mode", "section")
    monkeypatch.setattr(settings, "table_max_rows_per_chunk", 0)
    monkeypatch.setattr(settings, "require_tenant_isolation", True)

    client_ch = chromadb.PersistentClient(path=chroma_dir)
    col = client_ch.get_or_create_collection(
        name="staging_iso_section",
        metadata={"hnsw:space": "cosine", "embedding_model": settings.embedding_model, "chunking_mode": "section"},
    )
    ingest_collection_structured(db, CollectionSpec("tasks", "operations", "employee"), col, tenant_index=idx)  # type: ignore[arg-type]
    ingest_collection_structured(db, CollectionSpec("faqs", "support", "all"), col, tenant_index=idx)  # type: ignore[arg-type]

    # Add an unindexed orphan chunk lacking company_id to ensure strict isolation rejects it
    col.add(
        ids=["orphan_no_tenant"],
        documents=["Alpha Confidential Launch unmigrated leak"],
        metadatas=[{"source": "mongo:tasks", "collection_name": "tasks", "department": "operations", "access_level": "employee", "chunk_index": 0}],
    )
    audit_pre = audit_chroma_tenant_metadata(col)
    assert audit_pre["with_company_id"] == 2
    assert audit_pre["global_shared_chunks"] == 1
    assert audit_pre["missing_company_id"] == 1

    # Remove untagged chunk to verify clean 100% metadata state
    col.delete(ids=["orphan_no_tenant"])
    audit_clean = audit_chroma_tenant_metadata(col)
    assert audit_clean["missing_company_id"] == 0 and audit_clean["invalid_global_chunks"] == 0

    # Verify Chroma where-clause isolation: Alpha sees Alpha + __global__ FAQs, NEVER Beta
    got_alpha = col.get(where=_build_where_clause("employee", company_id="comp-alpha"))["documents"]  # type: ignore[arg-type]
    assert any("Alpha Confidential" in d for d in got_alpha)
    assert any("Standard GST" in d for d in got_alpha)
    assert all("Beta Secret" not in d for d in got_alpha)

    got_beta = col.get(where=_build_where_clause("employee", company_id="comp-beta"))["documents"]  # type: ignore[arg-type]
    assert any("Beta Secret" in d for d in got_beta)
    assert any("Standard GST" in d for d in got_beta)
    assert all("Alpha Confidential" not in d for d in got_beta)

    # Verify real BM25 strict isolation + approved global_shared visibility
    bm25_a = get_bm25_index("staging_iso_section", role="employee", company_id="comp-alpha")
    bm25_hits_a = bm25_a.search("Confidential Secret GST", top_n=5)
    assert any("Alpha Confidential" in c.text for c in bm25_hits_a)
    assert any("Standard GST" in c.text for c in bm25_hits_a)
    assert all("Beta Secret" not in c.text for c in bm25_hits_a)

    # Missing company_id raises PermissionError inside Chroma & BM25
    with pytest.raises(PermissionError):
        _build_where_clause("employee", company_id=None)
    assert retrieve("Alpha Confidential", role="employee", company_id=None) == []


def test_phase_d_strict_isolation_across_all_surfaces_and_identical_user_ids(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests strict REQUIRE_TENANT_ISOLATION=True across chat, sessions, identity, Entity360, BI, and exports."""
    monkeypatch.setattr(settings, "require_tenant_isolation", True)
    monkeypatch.setenv("EXPORT_STORAGE_DIR", str(tmp_path / "exports"))

    tok_a = create_access_token("identical_uid", "employee", company_id="comp-alpha")
    tok_b = create_access_token("identical_uid", "employee", company_id="comp-beta")
    tok_no_co = create_access_token("identical_uid", "employee")
    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}
    hdr_no_co = {"Authorization": f"Bearer {tok_no_co}"}

    # 1. All endpoints fail closed with HTTP 403 when company_id is absent (including temporary=True chat)
    assert client.post("/chat", json={"message": "hello", "temporary": True}, headers=hdr_no_co).status_code == 403
    assert client.post("/chat", json={"message": "hello", "temporary": False}, headers=hdr_no_co).status_code == 403
    assert client.get("/sessions", headers=hdr_no_co).status_code == 403
    assert client.get("/entities/search?q=alpha", headers=hdr_no_co).status_code == 403

    # 2. Identical user_id across Company A and Company B stays strictly separated
    sa = client.post("/sessions", json={"title": "Alpha Only"}, headers=hdr_a).json()["session_id"]
    sb = client.post("/sessions", json={"title": "Beta Only"}, headers=hdr_b).json()["session_id"]
    assert client.get(f"/sessions/{sa}", headers=hdr_b).status_code == 403
    assert client.get(f"/sessions/{sb}", headers=hdr_a).status_code == 403
    assert [s["session_id"] for s in client.get("/sessions", headers=hdr_a).json()] == [sa]

    # 3. Identity lookup fails closed with zero MongoDB calls when company_id absent
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "mongodb_uri", "mongodb://invalid-should-not-connect:27017")
    ident = resolve_user_identity("identical_uid", "employee", company_id=None)
    assert ident["company"] == ""

    # 4. Mongo filters, Entity 360, BI, and export jobs enforce strict company_id
    assert build_tenant_mongo_filter({}, role="employee", company_id=None, collection_name="tasks") is None
    plan = plan_natural_language_query("Show actual revenue vs target for Q1")
    assert not validate_query_plan(plan, role="admin", company_id=None).authorized

    db = _MemDB(
        "fakhri2_0_staging",
        {
            "invoices": [{"_id": ObjectId(), "invoiceNumber": "INV-B", "status": "Paid", "amount": 9000, "companyId": "comp-beta"}],
            "kpidefinitions": [{"_id": ObjectId(), "code": "SALES_TOTAL_REVENUE", "unit": "₹", "companyId": "comp-beta"}],
            "kpitargets": [{"_id": ObjectId(), "targetValue": 10000, "companyId": "comp-beta"}],
        },
    )
    rev_bi = compute_revenue_vs_target_bi(db, role="admin", company_id=None)  # type: ignore[arg-type]
    assert rev_bi.authorized is False
    with pytest.raises(PermissionError):
        generate_filtered_report("pending_invoices", role="finance", company_id=None, db=db)  # type: ignore[arg-type]

    mgr = ExportJobManager(col=_MemCol())  # type: ignore[arg-type]
    with pytest.raises(PermissionError):
        mgr.create_job(user_id="identical_uid", role="admin", company_id=None, client_id=None, report_type="plan_clients", fmt="csv")
    assert search_entity("Alpha", role="employee", company_id=None, db=db) == []  # type: ignore[arg-type]
    assert lookup_entity_360("TSK-1", role="employee", company_id=None, db=db) == []  # type: ignore[arg-type]
    assert _reconstruct_raw_ids([{"_id": ObjectId()}], db, "invoices", role="finance", company_id=None) == []  # type: ignore[arg-type]
    from app.models.entities import EntityIdentity  # noqa: PLC0415

    ident_a = EntityIdentity(type="User", name="User B", id=str(ObjectId()), collection="users")
    assert explore_relationships(db, ident_a, role="admin", company_id=None).entity is None  # type: ignore[arg-type]


def test_phase1_and_3_staging_env_validator_untagged_rejection_and_global_policy(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies staging env validator blocks prod targets, rejects untagged chunks, and enforces catalog RBAC."""
    monkeypatch.setattr(settings, "app_env", "staging")
    monkeypatch.setattr(settings, "mongodb_db_name", "fakhri2_0")
    with pytest.raises(PermissionError):
        validate_staging_isolation_environment(settings)

    monkeypatch.setattr(settings, "mongodb_db_name", "fakhri2_0_staging")
    monkeypatch.setattr(settings, "chroma_persist_dir", "./chroma_db")
    with pytest.raises(PermissionError):
        validate_staging_isolation_environment(settings)

    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path / "stg_chroma"))
    monkeypatch.setenv("SYNC_CHECKPOINT_PATH", "data/sync_checkpoints.json")
    with pytest.raises(PermissionError):
        validate_staging_isolation_environment(settings)

    monkeypatch.setenv("SYNC_CHECKPOINT_PATH", str(tmp_path / "stg_ckpt.json"))
    validate_staging_isolation_environment(settings)

    # Reject untagged operational chunks & enforce access_level policy across __global__ collections
    u_a = ObjectId()
    db = _MemDB(
        "fakhri2_0_staging",
        {
            "platformworkspaces": [{"_id": ObjectId(), "workspaceId": "comp-alpha"}],
            "users": [{"_id": u_a, "role": "employee", "workspaceId": "comp-alpha", "name": "Alpha Emp"}],
            "invoices": [
                {"_id": ObjectId(), "invoiceNumber": "INV-MAPPED", "amount": 1000, "client": {"id": u_a}},
                {"_id": ObjectId(), "invoiceNumber": "INV-UNTAGGED", "amount": 2000, "client": {"email": "orphan@x.com"}},
            ],
            "coupons": [{"_id": ObjectId(), "code": "STAFFONLY20"}],
            "faqs": [{"_id": ObjectId(), "question": "Public FAQ?", "answer": "Available to clients."}],
        },
    )
    idx = TenantLookupIndex.from_database(db)  # type: ignore[arg-type]
    ch = chromadb.PersistentClient(path=str(tmp_path / "stg_chroma")).get_or_create_collection("stg_reject_test")

    kept_invs = ingest_collection_structured(db, CollectionSpec("invoices", "finance", "finance"), ch, tenant_index=idx, reject_untagged=True)  # type: ignore[arg-type]
    assert kept_invs == 1
    ingest_collection_structured(db, CollectionSpec("coupons", "sales", "employee"), ch, tenant_index=idx, reject_untagged=True)  # type: ignore[arg-type]
    ingest_collection_structured(db, CollectionSpec("faqs", "support", "all"), ch, tenant_index=idx, reject_untagged=True)  # type: ignore[arg-type]

    audit = audit_chroma_tenant_metadata(ch)
    assert audit["with_company_id"] == 1 and audit["global_shared_chunks"] == 2 and audit["missing_company_id"] == 0

    # Client sees all-access FAQ (__global__) but NEVER staff-only coupons (__global__, access_level=employee)
    cli_docs = ch.get(where=_build_where_clause("client", client_id=str(ObjectId()), company_id="comp-alpha"))["documents"]  # type: ignore[arg-type]
    assert any("Public FAQ" in d for d in cli_docs)
    assert all("STAFFONLY20" not in d for d in cli_docs)
