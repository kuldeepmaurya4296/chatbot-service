"""Unit and integration tests for universal DbBrain learning, safe ChatGPT Mongo agent, and unseen DB onboarding."""
from __future__ import annotations

import json
import re
from typing import Any

import pytest
from bson import ObjectId


class _MemCursor:
    """In-memory pymongo cursor mock supporting sort, limit, max_time_ms, and iteration."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def sort(self, key_or_list: Any, direction: int = 1) -> "_MemCursor":
        if isinstance(key_or_list, list) and key_or_list:
            field, d = key_or_list[0]
        else:
            field, d = str(key_or_list), direction
        self._docs.sort(key=lambda x: str(x.get(field, "")), reverse=(d < 0))
        return self

    def limit(self, n: int) -> "_MemCursor":
        self._docs = self._docs[:n]
        return self

    def max_time_ms(self, _ms: int) -> "_MemCursor":
        return self

    def __iter__(self):
        return iter(self._docs)


def _matches_filter(doc: dict[str, Any], filt: dict[str, Any]) -> bool:
    if not filt:
        return True
    for k, v in filt.items():
        if k == "$and":
            if not all(_matches_filter(doc, sub) for sub in v):
                return False
            continue
        if k == "$or":
            if not any(_matches_filter(doc, sub) for sub in v):
                return False
            continue
        actual = doc
        for part in k.split("."):
            actual = actual.get(part) if isinstance(actual, dict) else None
        if isinstance(v, dict):
            if "$regex" in v:
                flags = re.IGNORECASE if "i" in str(v.get("$options", "")) else 0
                if not re.search(str(v["$regex"]), str(actual or ""), flags):
                    return False
            elif "$in" in v:
                if isinstance(actual, list):
                    if not any(x in v["$in"] for x in actual):
                        return False
                elif actual not in v["$in"]:
                    return False
            elif "$ne" in v:
                if actual == v["$ne"]:
                    return False
            elif "$exists" in v:
                if bool(v["$exists"]) != (k in doc):
                    return False
        else:
            if actual != v:
                return False
    return True


class _MemCollection:
    """In-memory pymongo collection mock with safe $group aggregation."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def find(self, filt: dict[str, Any] | None = None, _proj: dict[str, int] | None = None) -> _MemCursor:
        matched = [dict(d) for d in self._docs if _matches_filter(d, filt or {})]
        return _MemCursor(matched)

    def find_one(self, filt: dict[str, Any] | None = None) -> dict[str, Any] | None:
        for d in self._docs:
            if _matches_filter(d, filt or {}):
                return dict(d)
        return None

    def count_documents(self, filt: dict[str, Any] | None = None, maxTimeMS: int | None = None) -> int:
        del maxTimeMS
        return sum(1 for d in self._docs if _matches_filter(d, filt or {}))

    def aggregate(self, pipeline: list[dict[str, Any]], maxTimeMS: int | None = None) -> list[dict[str, Any]]:
        del maxTimeMS
        rows = [dict(d) for d in self._docs]
        for st in pipeline:
            if "$match" in st:
                rows = [r for r in rows if _matches_filter(r, st["$match"])]
            elif "$group" in st:
                grp_spec = st["$group"]
                id_expr = str(grp_spec.get("_id", "")).lstrip("$")
                counts: dict[Any, int] = {}
                for r in rows:
                    key = r.get(id_expr) if id_expr else None
                    counts[key] = counts.get(key, 0) + 1
                rows = [{"_id": k, "count": v} for k, v in counts.items()]
            elif "$sort" in st:
                k, d = next(iter(st["$sort"].items()))
                rows.sort(key=lambda x: x.get(k, 0), reverse=(d < 0))
            elif "$limit" in st:
                rows = rows[: int(st["$limit"])]
        return rows


class _MemDB:
    """In-memory database mock for arbitrary unseen schemas."""

    def __init__(self, name: str, data: dict[str, list[dict[str, Any]]]) -> None:
        self.name = name
        self._cols = {k: _MemCollection(v) for k, v in data.items()}

    def list_collection_names(self) -> list[str]:
        return list(self._cols.keys())

    def __getitem__(self, item: str) -> _MemCollection:
        return self._cols.get(item, _MemCollection([]))


def _make_unseen_clinic_db() -> tuple[_MemDB, dict[str, ObjectId]]:
    pid_1, pid_2 = ObjectId(), ObjectId()
    did_1 = ObjectId()
    db = _MemDB(
        "aurora_clinic_db",
        {
            "companies": [{"_id": ObjectId(), "name": "Aurora Clinic", "tagline": "Care First"}],
            "patients": [
                {"_id": pid_1, "patientCode": "PAT-101", "name": "Rohan Mehra", "status": "admitted", "department": "Cardiology"},
                {"_id": pid_2, "patientCode": "PAT-102", "name": "Meera Kapoor", "status": "discharged", "department": "Dental"},
            ],
            "doctors": [
                {"_id": did_1, "doctorCode": "DOC-09", "name": "Dr. Kavita Rao", "department": "Cardiology"},
            ],
            "appointments": [
                {"_id": ObjectId(), "appointmentCode": "APT-9001", "patientId": pid_1, "doctorId": did_1, "status": "confirmed", "visitType": "followup"},
                {"_id": ObjectId(), "appointmentCode": "APT-9002", "patientId": pid_2, "doctorId": did_1, "status": "completed", "visitType": "new"},
            ],
            "patientfeedbacks": [],
            "invoices": [
                {"_id": ObjectId(), "invoiceNumber": "AUR-2026-01", "patientId": pid_1, "amount": 4500, "status": "Paid"},
            ],
            "otps": [{"_id": ObjectId(), "otp": "998877"}],
            "salaryslips": [{"_id": ObjectId(), "netSalary": 85000}],
        },
    )
    return db, {"pid_1": pid_1, "did_1": did_1}


def test_db_brain_learns_unseen_schema_prefixes_aliases_and_rbac() -> None:
    """Verifies DbBrain discovers prefixes, dynamic compound aliases, enums, and FKs on a completely unseen DB."""
    from app.rag.db_brain import build_role_schema_prompt, generate_collection_aliases, invalidate_db_brain, learn_db_brain

    invalidate_db_brain()
    db, _ = _make_unseen_clinic_db()
    brain = learn_db_brain(db, force_refresh=True)  # type: ignore[arg-type]
    assert brain is not None
    assert brain.db_name == "aurora_clinic_db"
    # Excluded sensitive collections must never enter brain
    assert "otps" not in brain.collections
    assert "salaryslips" not in brain.collections
    # Dynamic prefixes learned from records
    assert brain.code_prefixes.get("PAT-") == "patients"
    assert brain.code_prefixes.get("APT-") == "appointments"
    assert brain.code_prefixes.get("DOC-") == "doctors"
    assert "AUR-2026-" in brain.code_prefixes or any("AUR" in p for p in brain.code_prefixes)
    # Compound collection name splitting works generically
    assert "patient feedbacks" in generate_collection_aliases("patientfeedbacks")
    assert "subscription events" in generate_collection_aliases("subscriptionevents")
    # Dynamic FK inference works cleanly on unseen patientId / doctorId
    assert brain.collections["appointments"].ref_fields.get("patientId") == "patients"
    assert brain.collections["appointments"].ref_fields.get("doctorId") == "doctors"
    # Enum discovery works
    assert set(brain.collections["appointments"].enums.get("status", ())) == {"confirmed", "completed"}

    # Employee role prompt hides finance (`invoices`), super-admin includes it
    emp_schema = build_role_schema_prompt(brain, "employee", "invoices status")
    sa_schema = build_role_schema_prompt(brain, "super-admin", "invoices status")
    assert "**invoices**" not in emp_schema
    assert "**invoices**" in sa_schema


def test_mongo_agent_security_rbac_agg_and_self_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies safe execution, RBAC/operator blocking, FK resolution, and Gemini JSON self-correction."""
    from app.rag import mongo_agent
    from app.rag.db_brain import learn_db_brain

    db, _ = _make_unseen_clinic_db()
    brain = learn_db_brain(db, force_refresh=True)  # type: ignore[arg-type]
    assert brain is not None

    # 1. Safe group-by aggregation + FK resolution in search_text
    agg = mongo_agent.execute_safe_mongo_tool(
        db,
        {"action": "aggregate", "collection": "appointments", "pipeline": [{"$group": {"_id": "$status", "count": {"$sum": 1}}}, {"$sort": {"count": -1}}]},
        role="super-admin",
        brain=brain,
    )
    assert agg["returned"] == 2
    srch = mongo_agent.execute_safe_mongo_tool(
        db,
        {"action": "search_text", "collection": "appointments", "query_text": "APT-9001"},
        role="super-admin",
        brain=brain,
    )
    assert srch["returned"] == 1
    assert any(meta.get("label") == "Rohan Mehra" for meta in srch["resolved_refs"].values())

    # 2. Blocks sensitive collections, RBAC violations, and unsafe Mongo operators
    with pytest.raises(PermissionError):
        mongo_agent.execute_safe_mongo_tool(db, {"action": "count", "collection": "otps"}, role="super-admin", brain=brain)
    with pytest.raises(PermissionError):
        mongo_agent.execute_safe_mongo_tool(db, {"action": "find", "collection": "invoices"}, role="employee", brain=brain)
    with pytest.raises(ValueError):
        mongo_agent.execute_safe_mongo_tool(db, {"action": "find", "collection": "appointments", "filter": {"$where": "this.a > 1"}}, role="super-admin", brain=brain)
    with pytest.raises(ValueError):
        mongo_agent.execute_safe_mongo_tool(db, {"action": "aggregate", "collection": "appointments", "pipeline": [{"$lookup": {"from": "invoices"}}]}, role="super-admin", brain=brain)
    with pytest.raises(ValueError):
        mongo_agent.execute_safe_mongo_tool(db, {"action": "find", "collection": "appointments", "filter": {"passwordHash": "x"}}, role="super-admin", brain=brain)

    # 3. End-to-end run_dynamic_db_agent self-correction loop (Round 1 misses -> Round 2 succeeds)
    calls = iter([
        json.dumps({"tool_calls": [{"action": "find", "collection": "appointments", "filter": {"status": "nonexistent_val"}}]}),
        json.dumps({"tool_calls": [{"action": "search_text", "collection": "appointments", "query_text": "APT-9001"}]}),
    ])
    monkeypatch.setattr(mongo_agent, "get_active_llm_provider", lambda: "gemini")
    monkeypatch.setattr(mongo_agent, "complete_json_llm", lambda *_a, **_kw: next(calls))

    chunks = mongo_agent.run_dynamic_db_agent(
        "APT-9001 kis patient aur doctor ka appointment hai?",
        role="super-admin",
        db=db,  # type: ignore[arg-type]
        brain=brain,
    )
    assert any(c.source == "mongo:appointments" and "Rohan Mehra" in c.text and "Dr. Kavita Rao" in c.text for c in chunks)


def test_dynamic_entity_tools_and_prefix_lookup_on_unseen_db() -> None:
    """Verifies dynamic collection inspection + dynamic code prefix dispatch without hardcoded Fakhri schemas."""
    from app.rag.db_brain import learn_db_brain
    from app.rag.entity_lookup import _detect_explicit_targets, _dispatch_target
    from app.rag.entity_tools import inspect_mentioned_collection_for_chat

    db, _ = _make_unseen_clinic_db()
    brain = learn_db_brain(db, force_refresh=True)  # type: ignore[arg-type]

    # Dynamic inspection on unseen empty & populated collections
    insp = inspect_mentioned_collection_for_chat(
        "Kya patient feedbacks (patientfeedbacks) aur appointments records hain?",
        role="super-admin",
        db=db,  # type: ignore[arg-type]
    )
    assert any(c.source == "mongo:patientfeedbacks" and "Total Stored Documents**: 0" in c.text for c in insp)
    assert any(c.source == "mongo:appointments" and "Total Stored Documents**: 2" in c.text for c in insp)

    # Dynamic business code prefix detection & lookup
    hits = _detect_explicit_targets("APT-9001 status dikhao", db=db)  # type: ignore[arg-type]
    assert any(kind == "dynamic_code" and val == "appointments::APT-9001" for kind, val in hits)
    d_chunks = _dispatch_target(db, "dynamic_code", "appointments::APT-9001", "super-admin", None)  # type: ignore[arg-type]
    assert any(c.source == "mongo:appointments" and "APT-9001" in c.text and "Rohan Mehra" in c.text for c in d_chunks)
    assert brain is not None


def test_compound_fk_paise_grounding_and_auto_onboard_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies compound FK stem resolution, paise-to-rupee grounding math, and auto_onboard self-verification."""
    from app.rag.db_brain import _infer_ref_target, learn_db_brain
    from app.rag.entity_lookup import _detect_explicit_targets, _dispatch_target
    from app.rag.entity_tools import inspect_mentioned_collection_for_chat
    from app.rag.retriever import RetrievedChunk
    from app.rag.security_validator import check_numerical_grounding
    from scripts import auto_onboard_db

    assert _infer_ref_target("fakhriUserId", [ObjectId()], {"users", "flexsellattributions"}) == "users"
    assert _infer_ref_target("primaryAccountId", [ObjectId()], {"users", "clientaccounts"}) == "clientaccounts"

    paise_chunk = RetrievedChunk(
        text="planName: Premium | amountPaise: 2242000 | listPricePaise: 2360000",
        source="mongo:subscriptionevents",
        department="sales",
        access_level="employee",
        score=1.0,
        chunk_index=0,
    )
    assert check_numerical_grounding("Amount: ₹22,420 (List Price: ₹23,600)", [paise_chunk]) == []

    db, _ = _make_unseen_clinic_db()
    brain = learn_db_brain(db, force_refresh=True)  # type: ignore[arg-type]
    assert brain is not None

    def _offline_retrieve(q: str, role: str = "super-admin", **_kw: Any) -> list[RetrievedChunk]:
        if role == "employee":
            return []
        hits = inspect_mentioned_collection_for_chat(q, role=role, db=db)  # type: ignore[arg-type]
        for kind, val in _detect_explicit_targets(q, db=db):  # type: ignore[arg-type]
            hits.extend(_dispatch_target(db, kind, val, role, None))  # type: ignore[arg-type]
        if "Rohan Mehra" in q:
            hits.append(RetrievedChunk(text="Patient: Rohan Mehra (PAT-101)", source="mongo:patients", department="general", access_level="employee", score=1.0, chunk_index=0))
        return hits

    monkeypatch.setattr(auto_onboard_db, "retrieve", _offline_retrieve)
    probes = auto_onboard_db.run_self_verification(db, brain, role="super-admin", include_chat=False)
    assert all(p.passed for p in probes)
