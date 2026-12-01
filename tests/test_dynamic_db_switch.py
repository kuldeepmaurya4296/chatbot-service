"""Tests for dynamic database profile discovery, RBAC auto-classification, and live DB switching."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import pytest
from fastapi.testclient import TestClient

from app.auth.jwt import create_access_token
from app.config import settings
from app.main import app
from app.rag.db_profile import DbProfile, build_db_profile
from app.rag.db_switcher import parse_db_name_from_uri, switch_active_database, update_env_database_config, wipe_vector_and_sync_state
from app.rag.mongo_catalog import classify_collection_spec, get_effective_approved_collections
from app.rag.prompt import get_no_context_message, get_system_prompt
from app.rag.retriever import RetrievedChunk, get_collection_name
from app.rag.security_validator import check_fabricated_artifacts, check_prompt_leakage

client = TestClient(app)


class _MiniCur:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def max_time_ms(self, _ms: int) -> "_MiniCur":
        return self

    def limit(self, n: int) -> "_MiniCur":
        return _MiniCur(self._docs[:n])

    def sort(self, *_a: Any, **_k: Any) -> "_MiniCur":
        return self

    def __iter__(self):
        return iter(self._docs)


class _MiniCol:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def count_documents(self, filt: dict[str, Any] | None = None, **_kw: Any) -> int:
        return len(list(self.find(filt)))

    def find(self, filt: dict[str, Any] | None = None, *_a: Any, **_k: Any) -> _MiniCur:
        if not filt:
            return _MiniCur(self._docs)
        import re as _re

        out = []
        for d in self._docs:
            ok = True
            for k, v in filt.items():
                if k == "$or" and isinstance(v, list):
                    sub_match = False
                    for branch in v:
                        if isinstance(branch, dict) and all(
                            (_re.search(str(bv["$regex"]), str(d.get(bk, "")), _re.IGNORECASE if "i" in str(bv.get("$options", "")) else 0)
                             if isinstance(bv, dict) and "$regex" in bv else d.get(bk) == bv)
                            for bk, bv in branch.items()
                        ):
                            sub_match = True
                            break
                    if not sub_match:
                        ok = False
                elif isinstance(v, dict) and "$ne" in v:
                    if d.get(k) == v["$ne"]:
                        ok = False
                elif isinstance(v, dict) and "$regex" in v:
                    flags = _re.IGNORECASE if "i" in str(v.get("$options", "")) else 0
                    if not _re.search(str(v["$regex"]), str(d.get(k, "")), flags):
                        ok = False
                elif d.get(k) != v:
                    ok = False
            if ok:
                out.append(d)
        return _MiniCur(out)

    def aggregate(self, pipeline: list[dict[str, Any]], **_kw: Any) -> _MiniCur:
        grp = next((st["$group"] for st in pipeline if isinstance(st, dict) and "$group" in st), None)
        if not grp:
            return _MiniCur(self._docs)
        key_expr = str(grp.get("_id", "")).lstrip("$")
        counts: dict[Any, int] = {}
        for d in self._docs:
            val = d.get(key_expr)
            counts[val] = counts.get(val, 0) + 1
        return _MiniCur([{"_id": k, "count": cnt} for k, cnt in counts.items()])

    def find_one(self, filt: dict[str, Any] | None = None, *_a: Any, **_k: Any) -> dict[str, Any] | None:
        hits = list(self.find(filt))
        return hits[0] if hits else None


class _MiniDB:
    def __init__(self, name: str, data: dict[str, list[dict[str, Any]]]) -> None:
        self.name = name
        self._cols = {k: _MiniCol(v) for k, v in data.items()}

    def list_collection_names(self) -> list[str]:
        return list(self._cols.keys())

    def __getitem__(self, name: str) -> _MiniCol:
        return self._cols.setdefault(name, _MiniCol([]))


def _make_acme_db() -> _MiniDB:
    return _MiniDB(
        "acme_erp",
        {
            "companies": [
                {
                    "_id": "comp1",
                    "name": "Acme Commerce Pvt Ltd",
                    "legalEntityName": "ACME GLOBAL GROUP",
                    "tagline": "Automating Supply Chains",
                    "website": "https://acmecommerce.com",
                    "contact": {
                        "address": {"full": "Mumbai HQ, India"},
                        "phone": {"primary": "+91 98765 00001"},
                        "email": {"info": "hello@acmecommerce.com"},
                    },
                }
            ],
            "departments": [
                {"_id": "d1", "name": "Logistics", "code": "DEP-LOG"},
                {"_id": "d2", "name": "People Ops", "code": "DEP-HR"},
            ],
            "teams": [{"_id": "t1", "name": "Warehouse Core"}],
            "users": [
                {"_id": "u1", "name": "Riya Patel", "role": "hr", "designation": "HR Lead", "employeeId": "STAFF-101", "email": "riya@acmecommerce.com"},
                {"_id": "u2", "name": "Karan Verma", "role": "super-admin", "designation": "CTO", "employeeId": "STAFF-100", "email": "karan@acmecommerce.com"},
                {"_id": "u3", "name": "BlueWave Stores", "role": "client", "email": "ops@bluewave.io"},
            ],
            "tasks": [{"_id": "tsk1", "taskId": "TKT-204", "title": "Audit Mumbai Hub"}],
            "invoices": [{"_id": "inv1", "invoiceNumber": "ACME26IN001", "status": "paid", "amount": 5000}],
            "warehouses": [{"_id": "w1", "name": "Bhiwandi Fulfillment Center", "capacity": 5000}],
            "vendor_invoices": [{"_id": "vi1", "invoiceNumber": "VEND-10", "total": 2000}],
            "payroll_secrets": [{"_id": "ps1", "salary": 999999}],
            "users_passwords": [{"_id": "up1", "hash": "abc"}],
        },
    )


def test_dynamic_db_profile_and_collection_rbac_classification() -> None:
    """Verifies DbProfile and RBAC classifier adapt completely to any brand-new company DB."""
    acme_db = _make_acme_db()
    prof = build_db_profile(acme_db)

    assert prof.company_name == "Acme Commerce Pvt Ltd"
    assert prof.brand_name == "Acme AI"
    assert prof.monogram == "A"
    assert prof.email_domain == "acmecommerce.com"
    assert "acmecommerce.com" in prof.allowed_domains
    assert prof.counts["employees"] == 2
    assert prof.counts["clients"] == 1
    assert prof.counts["departments"] == 2
    assert any("Riya Patel" in c["contact"] for c in prof.support_contacts)
    assert any(q["query"] == "TKT-204" for q in prof.quick_entities)

    effective = get_effective_approved_collections(acme_db)
    assert "warehouses" in effective
    assert effective["warehouses"].title_field == "name"
    assert effective["warehouses"].access_level == "employee"
    assert "vendor_invoices" in effective
    assert effective["vendor_invoices"].access_level == "finance"
    # Sensitive collections remain strictly excluded even in new unknown DBs
    assert "payroll_secrets" not in effective
    assert "users_passwords" not in effective
    assert classify_collection_spec("customer_passwords", acme_db) is None


def test_prompts_and_security_validator_adapt_to_live_db_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies system prompt, no-context fallbacks, leakage detection, and URL allowlist follow active DB."""
    acme_prof = build_db_profile(_make_acme_db())
    monkeypatch.setattr("app.rag.db_profile.get_db_profile", lambda *_a, **_k: acme_prof)

    sys_prompt = get_system_prompt()
    assert "Acme Commerce Pvt Ltd" in sys_prompt
    assert "Fakhri IT Services" not in sys_prompt

    who_msg = get_no_context_message("who are you?")
    assert "Acme Commerce Pvt Ltd" in who_msg
    assert "Fakhri" not in who_msg

    assert check_prompt_leakage("You are an intelligent Enterprise ERP Copilot & Assistant for Acme Commerce Pvt Ltd.") is True

    fab = check_fabricated_artifacts(
        "Visit https://acmecommerce.com/portal for details.",
        [RetrievedChunk(text="Company portal active.", source="mongo:companies", department="general", access_level="all", score=0.9, chunk_index=0)],
        question="company portal",
    )
    assert fab["fabricated_urls"] == []


def test_workspace_info_endpoint_respects_auth_and_privacy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies GET /workspace/info masks internal staff/DB metadata for unauthenticated production callers."""
    acme_prof = build_db_profile(_make_acme_db())
    monkeypatch.setattr("app.api.workspace.get_db_profile", lambda *_a, **_k: acme_prof)
    monkeypatch.setattr(settings, "app_env", "production")

    anon_resp = client.get("/workspace/info")
    assert anon_resp.status_code == 200
    anon_data = anon_resp.json()
    assert anon_data["company_name"] == "Acme Commerce Pvt Ltd"
    assert anon_data["brand_name"] == "Acme AI"
    assert anon_data["support_contacts"] == []
    assert anon_data["role_personas"] == {}
    assert anon_data["database_name"] == ""

    admin_tok = create_access_token("karan_verma", "super-admin")
    admin_resp = client.get("/workspace/info", headers={"Authorization": f"Bearer {admin_tok}"})
    assert admin_resp.status_code == 200
    admin_data = admin_resp.json()
    assert admin_data["database_name"] == "acme_erp"
    assert len(admin_data["support_contacts"]) >= 1
    assert len(admin_data["quick_entities"]) >= 1


def test_switch_database_security_wipe_and_env_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies DB URL parsing, .env backup/update, ChromaDB wipe, RBAC guard, and /sync/switch-database."""
    assert parse_db_name_from_uri("mongodb+srv://u:p@cluster.example.net/brand_new_erp?retryWrites=true") == "brand_new_erp"
    with pytest.raises(ValueError):
        parse_db_name_from_uri("http://invalid-url/db")

    # .env backup + atomic rewrite
    env_file = tmp_path / ".env"
    env_file.write_text("MONGODB_URI=mongodb+srv://old\nMONGODB_DB_NAME=old_db\n", encoding="utf-8")
    backup = update_env_database_config("mongodb+srv://new@host/new_db", "new_db", env_path=env_file)
    assert backup is not None and backup.exists()
    assert "MONGODB_DB_NAME=new_db" in env_file.read_text(encoding="utf-8")

    # ChromaDB wipe clears existing chunks without Windows file-lock errors
    chroma_dir = tmp_path / "chroma_wipe_test"
    col_name = get_collection_name(settings.chunking_mode)
    c = chromadb.PersistentClient(path=str(chroma_dir))
    col = c.get_or_create_collection(name=col_name)
    col.add(ids=["stale-1"], documents=["old database record"], metadatas=[{"source": "mongo:users"}])
    assert col.count() == 1

    cp_file = tmp_path / "checkpoints.json"
    cp_file.write_text('{"users": {"status": "success"}}', encoding="utf-8")
    purged = wipe_vector_and_sync_state(chroma_persist_dir=str(chroma_dir), checkpoint_path=cp_file)
    assert purged == 1
    assert chromadb.PersistentClient(path=str(chroma_dir)).get_or_create_collection(name=col_name).count() == 0
    assert cp_file.read_text(encoding="utf-8") == "{}"

    # RBAC on POST /sync/switch-database
    assert client.post("/sync/switch-database", json={"mongodb_uri": "mongodb+srv://u:p@host/db"}).status_code == 401
    emp_tok = create_access_token("emp_u", "employee")
    assert client.post(
        "/sync/switch-database",
        json={"mongodb_uri": "mongodb+srv://u:p@host/db"},
        headers={"Authorization": f"Bearer {emp_tok}"},
    ).status_code == 403

    # Invalid URI returns 400 safely before mutating anything
    admin_tok = create_access_token("founder_u", "founder")
    bad_resp = client.post(
        "/sync/switch-database",
        json={"mongodb_uri": "https://not-a-mongo-uri/test"},
        headers={"Authorization": f"Bearer {admin_tok}"},
    )
    assert bad_resp.status_code == 400

    # End-to-end mocked DB switch via API
    acme_prof = build_db_profile(_make_acme_db())
    monkeypatch.setattr(
        "app.api.sync.switch_active_database",
        lambda uri, db_name=None, **_kw: {
            "status": "ok",
            "database_name": "acme_erp",
            "company_name": "Acme Commerce Pvt Ltd",
            "brand_name": "Acme AI",
            "collections_discovered": 10,
            "collections_synced": 8,
            "previous_chunks_purged": 500,
            "total_chunks": 120,
            "elapsed_seconds": 1.2,
            "message": "Switched to 'acme_erp' (Acme Commerce Pvt Ltd).",
            "profile": acme_prof,
        },
    )
    ok_resp = client.post(
        "/sync/switch-database",
        json={"mongodb_uri": "mongodb+srv://u:p@cluster.example.net/acme_erp"},
        headers={"Authorization": f"Bearer {admin_tok}"},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["database_name"] == "acme_erp"
    assert body["previous_chunks_purged"] == 500
    assert body["total_chunks"] == 120
    assert body["workspace_info"]["brand_name"] == "Acme AI"


def test_unseen_db_has_zero_legacy_hardcodes_and_auto_learns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies a brand-new unseen database runs with zero legacy hardcodes across prompts, prefixes, and verification."""
    from app.rag.condense import get_condense_system_prompt
    from app.rag.db_brain import _BRAIN_CACHE, learn_db_brain
    from app.rag.db_switcher import verify_active_db_readiness
    from app.rag.entity_resolver import resolve_entity

    clinic_db = _MiniDB(
        "aurora_clinic_db",
        {
            "companies": [
                {
                    "_id": "c1",
                    "name": "Aurora Health Clinic",
                    "website": "https://aurorahealth.org",
                    "contact": {
                        "address": {"full": "Bengaluru Medical Park"},
                        "phone": {"primary": "+91 80000 12345"},
                        "email": {"info": "care@aurorahealth.org"},
                    },
                }
            ],
            "departments": [{"_id": "d1", "name": "Cardiology Care", "code": "DEP-CARD"}],
            "patients": [
                {"_id": "p1", "patientCode": "PAT-101", "name": "Rohan Kulkarni", "status": "admitted"},
                {"_id": "p2", "patientCode": "PAT-102", "name": "Meera Iyer", "status": "discharged"},
            ],
            "emptyrecords": [],
        },
    )

    clinic_profile = build_db_profile(clinic_db)  # type: ignore[arg-type]
    assert clinic_profile.company_name == "Aurora Health Clinic"
    assert "aurorahealth.org" in clinic_profile.allowed_domains

    _BRAIN_CACHE.clear()
    try:
        brain = learn_db_brain(clinic_db, force_refresh=True, save_to_disk=False)  # type: ignore[arg-type]
        assert brain is not None
        assert "PAT-" in brain.code_prefixes

        monkeypatch.setattr("app.rag.db_profile.get_db_profile", lambda **_kw: clinic_profile)
        monkeypatch.setattr("app.rag.db_brain.get_cached_brain", lambda *_a, **_kw: brain)

        sys_p = get_system_prompt()
        no_ctx = get_no_context_message("English")
        cond_p = get_condense_system_prompt()
        joined = f"{sys_p}\n{no_ctx}\n{cond_p}".lower()
        assert "aurora health clinic" in joined
        for legacy_tok in ("fakhri", "bhopal", "91091", "feta", "fisipl", "disha damwani", "ali asgar", "psoa"):
            assert legacy_tok not in joined

        ident, ambiguous, _ = resolve_entity("PAT-101", role="super-admin", db=clinic_db)  # type: ignore[arg-type]
        assert not ambiguous and ident is not None and ident.code == "PAT-101"

        findings = check_fabricated_artifacts(
            "Patient PAT-101 and PAT-999 seen via https://aurorahealth.org/care and https://evil.invalid/steal",
            [RetrievedChunk(text="Patient PAT-101 Rohan Kulkarni", source="mongo:patients", department="general", access_level="employee", score=1.0, chunk_index=0)],
        )
        assert "PAT-101" not in findings["fabricated_ids"] and "PAT-999" in findings["fabricated_ids"]
        assert "https://evil.invalid/steal" in findings["fabricated_urls"]
        assert not any("aurorahealth.org" in u for u in findings["fabricated_urls"])

        monkeypatch.setattr("app.rag.retriever.retrieve", lambda q, **_kw: [RetrievedChunk(text="Total Stored Documents**: 2", source="mongo:patients", department="general", access_level="employee", score=1.0, chunk_index=0)] if "patients" in q else [RetrievedChunk(text="Total Stored Documents**: 0", source="mongo:emptyrecords", department="general", access_level="employee", score=1.0, chunk_index=0)])
        v_res = verify_active_db_readiness(clinic_db, brain)
        assert v_res["total"] >= 4 and v_res["passed"] == v_res["total"]
    finally:
        _BRAIN_CACHE.clear()
