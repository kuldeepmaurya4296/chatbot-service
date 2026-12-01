"""One-command autonomous MongoDB onboarding, ChromaDB training, DbBrain learning, and self-verification."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when executed directly via `uv run python scripts/auto_onboard_db.py`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.config import settings
from app.rag.db_brain import DbBrain, learn_db_brain
from app.rag.db_profile import get_db_profile
from app.rag.db_switcher import parse_db_name_from_uri, switch_active_database
from app.rag.entity_lookup import _get_read_db
from app.rag.llm import get_active_llm_provider
from app.rag.mongo_agent import execute_safe_mongo_tool, run_dynamic_db_agent
from app.rag.mongo_catalog import SENSITIVE_EXCLUDED_COLLECTIONS
from app.rag.retriever import ROLE_ACCESS, RetrievedChunk, retrieve


@dataclass(frozen=True)
class ProbeOutcome:
    """Result of one dynamically generated database self-test probe."""

    name: str
    query: str
    passed: bool
    detail: str
    sources: tuple[str, ...] = ()


def _pick_sample_code_record(db: Any, brain: DbBrain) -> tuple[str, str] | None:
    """Finds one real business identifier matching a learned DB prefix for live lookup verification."""
    for col_name, summary in sorted(brain.collections.items(), key=lambda item: -item[1].count):
        if summary.count <= 0:
            continue
        for doc in db[col_name].find({}).limit(10):
            for k, v in doc.items():
                if not isinstance(v, str):
                    continue
                sv = v.strip()
                if sv and len(sv) <= 28 and " " not in sv and any(sv.upper().startswith(pfx) for pfx in brain.code_prefixes):
                    return col_name, sv
    return None


def _pick_sample_person(db: Any) -> str | None:
    """Finds one real user/staff name from active DB if a `users` collection exists."""
    try:
        if "users" not in db.list_collection_names():
            return None
        for q in ({"role": {"$ne": "client"}, "name": {"$exists": True}}, {"name": {"$exists": True}}):
            for doc in db["users"].find(q, {"name": 1}).limit(5):
                nm = str(doc.get("name") or "").strip()
                if len(nm.split()) >= 2:
                    return nm
    except Exception:
        return None
    return None


def run_self_verification(
    db: Any,
    brain: DbBrain,
    *,
    role: str = "super-admin",
    include_chat: bool = False,
) -> list[ProbeOutcome]:
    """Auto-generates and executes read-only schema, retrieval, RBAC, and ChatGPT-agent probes."""
    outcomes: list[ProbeOutcome] = []

    # 1. Schema discovery & collection profiling coverage
    outcomes.append(
        ProbeOutcome(
            name="Schema & DbBrain Profile",
            query="(internal schema blueprint check)",
            passed=len(brain.collections) > 0,
            detail=f"collections={len(brain.collections)}, prefixes={len(brain.code_prefixes)}, teams={len(brain.team_names)}, relationships={len(brain.relationships)}",
        )
    )

    # 2. Top populated collection live inspection probe
    populated = sorted((s for s in brain.collections.values() if s.count > 0), key=lambda s: -s.count)
    if populated:
        top_col = populated[0]
        q_cnt = f"Database me {top_col.name} ke total kitne records hain?"
        chunks = retrieve(q_cnt, role=role, top_k=8)
        hit = any(f"mongo:{top_col.name}" == c.source or str(top_col.count) in c.text for c in chunks)
        outcomes.append(
            ProbeOutcome(
                name=f"Live Count ({top_col.name})",
                query=q_cnt,
                passed=hit and len(chunks) > 0,
                detail=f"expected={top_col.count}, chunks={len(chunks)}",
                sources=tuple(sorted({c.source for c in chunks})[:5]),
            )
        )

    # 3. Empty collection zero-hallucination honesty check
    empties = [s for s in brain.collections.values() if s.count == 0 and s.access_level in ROLE_ACCESS.get(role, [])]
    if empties:
        emp_col = empties[0]
        q_emp = f"Kya abhi {emp_col.name} me koi records hain?"
        chunks = retrieve(q_emp, role=role, top_k=6)
        hit = any(c.source == f"mongo:{emp_col.name}" and ("Total Stored Documents**: 0" in c.text or "0 stored" in c.text) for c in chunks)
        outcomes.append(
            ProbeOutcome(
                name=f"Empty Collection Honesty ({emp_col.name})",
                query=q_emp,
                passed=hit,
                detail=f"chunks={len(chunks)}, zero_honesty={hit}",
                sources=tuple(sorted({c.source for c in chunks})[:5]),
            )
        )

    # 4. Dynamic prefix / business ID lookup probe
    sample_code = _pick_sample_code_record(db, brain)
    if sample_code:
        col_name, code_val = sample_code
        q_code = f"{code_val} ki complete details dikhao"
        chunks = retrieve(q_code, role=role, top_k=8)
        hit = any(code_val.lower() in c.text.lower() for c in chunks)
        outcomes.append(
            ProbeOutcome(
                name=f"Dynamic Code Lookup ({code_val})",
                query=q_code,
                passed=hit,
                detail=f"collection={col_name}, matched_text={hit}, chunks={len(chunks)}",
                sources=tuple(sorted({c.source for c in chunks})[:5]),
            )
        )

    # 5. Live named user / entity 360 probe
    sample_person = _pick_sample_person(db)
    if sample_person:
        q_per = f"{sample_person} ki report aur details dikhao"
        chunks = retrieve(q_per, role=role, top_k=8)
        hit = any(sample_person.lower() in c.text.lower() for c in chunks)
        outcomes.append(
            ProbeOutcome(
                name=f"Entity 360 Lookup ({sample_person})",
                query=q_per,
                passed=hit,
                detail=f"matched_person={hit}, chunks={len(chunks)}",
                sources=tuple(sorted({c.source for c in chunks})[:5]),
            )
        )

    # 6. Autonomous read-only aggregation sanity probe (direct safe tool verification)
    enum_col = next((s for s in populated if s.enums), None)
    if enum_col:
        first_enum = next(iter(enum_col.enums.keys()))
        try:
            agg_res = execute_safe_mongo_tool(
                db,
                {
                    "action": "aggregate",
                    "collection": enum_col.name,
                    "pipeline": [{"$group": {"_id": f"${first_enum}", "count": {"$sum": 1}}}, {"$sort": {"count": -1}}, {"$limit": 5}],
                },
                role=role,
                brain=brain,
            )
            ok = agg_res.get("returned", 0) > 0
            outcomes.append(
                ProbeOutcome(
                    name=f"Dynamic Safe Aggregation ({enum_col.name}.{first_enum})",
                    query=f"group by {first_enum}",
                    passed=ok,
                    detail=f"groups_returned={agg_res.get('returned', 0)}",
                    sources=(f"mongo:{enum_col.name}",),
                )
            )
        except Exception as exc:
            outcomes.append(
                ProbeOutcome(
                    name=f"Dynamic Safe Aggregation ({enum_col.name}.{first_enum})",
                    query=f"group by {first_enum}",
                    passed=False,
                    detail=f"error={type(exc).__name__}: {exc}",
                )
            )

    # 7. RBAC & sensitive collection block check
    restricted_cols = [s for s in brain.collections.values() if s.access_level not in ("all", "employee")]
    rbac_ok = True
    if restricted_cols:
        r_col = restricted_cols[0].name
        blocked_chunks: list[RetrievedChunk] = retrieve(f"Show all records from {r_col}", role="employee", top_k=6)
        if any(c.source == f"mongo:{r_col}" for c in blocked_chunks):
            rbac_ok = False
    for sens in list(SENSITIVE_EXCLUDED_COLLECTIONS)[:2]:
        try:
            execute_safe_mongo_tool(db, {"action": "count", "collection": sens}, role="super-admin", brain=brain)
            rbac_ok = False
        except PermissionError:
            pass
    outcomes.append(
        ProbeOutcome(
            name="RBAC & Sensitive Collection Guard",
            query="employee restricted check + sensitive block",
            passed=rbac_ok,
            detail="enforced" if rbac_ok else "leaked",
        )
    )

    # 8. Optional live ChatGPT-agent + E2E LangGraph synthesis check
    if include_chat and get_active_llm_provider() == "gemini" and enum_col:
        first_enum = next(iter(enum_col.enums.keys()))
        q_dyn = f"{enum_col.name} ki {first_enum}-wise distribution aur total count dikhao"
        try:
            dyn_chunks = run_dynamic_db_agent(q_dyn, role=role, db=db, brain=brain)
            outcomes.append(
                ProbeOutcome(
                    name=f"Autonomous Agent Synthesis ({enum_col.name})",
                    query=q_dyn,
                    passed=len(dyn_chunks) > 0,
                    detail=f"agent_chunks={len(dyn_chunks)}",
                    sources=tuple(sorted({c.source for c in dyn_chunks})[:4]),
                )
            )
        except Exception as exc:
            outcomes.append(
                ProbeOutcome(
                    name=f"Autonomous Agent Synthesis ({enum_col.name})",
                    query=q_dyn,
                    passed=False,
                    detail=f"error={type(exc).__name__}: {exc}",
                )
            )
        from app.orchestration.graph import chat_graph  # noqa: PLC0415

        async def _run_one() -> dict[str, Any]:
            return await chat_graph.ainvoke(
                {
                    "user_id": "auto_onboard_verifier",
                    "role": role,
                    "client_id": None,
                    "company_id": None,
                    "session_id": "",
                    "user_message_id": "",
                    "question": q_dyn,
                    "history": [],
                    "history_summary": None,
                    "entity_context": {},
                    "chunks": [],
                    "sources": [],
                    "answer_text": "",
                    "status": "initialized",
                    "start_time": time.monotonic(),
                    "temporary": True,
                }
            )

        try:
            res = asyncio.run(_run_one())
            ans = str(res.get("answer_text") or "").strip()
            outcomes.append(
                ProbeOutcome(
                    name="E2E LangGraph Chat Response",
                    query=q_dyn,
                    passed=len(ans) > 20 and "error" not in ans.lower()[:30],
                    detail=f"chars={len(ans)}",
                    sources=tuple(res.get("sources") or []),
                )
            )
        except Exception as exc:
            outcomes.append(
                ProbeOutcome(
                    name="E2E LangGraph Chat Response",
                    query=q_dyn,
                    passed=False,
                    detail=f"error={type(exc).__name__}: {exc}",
                )
            )

    return outcomes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous MongoDB onboarding, training, and self-verification.")
    parser.add_argument("--uri", help="Target MongoDB connection URI (mongodb:// or mongodb+srv://)")
    parser.add_argument("--db-name", help="Optional explicit MongoDB database name")
    parser.add_argument("--verify-only", action="store_true", help="Skip wipe/sync; refresh DbBrain and run self-tests.")
    parser.add_argument("--skip-sync", action="store_true", help="Switch DB & refresh DbBrain/Profile without Chroma re-embed.")
    parser.add_argument("--include-chat", action="store_true", help="Also run live Gemini autonomous agent + E2E /chat checks.")
    parser.add_argument("--role", default="super-admin", help="Verification role (default: super-admin).")
    parser.add_argument("--json", action="store_true", help="Output summary JSON.")
    args = parser.parse_args(argv)

    t0 = time.time()
    switch_info: dict[str, Any] = {}

    if args.uri and not args.verify_only:
        resolved = parse_db_name_from_uri(args.uri, args.db_name)
        print(f"[ONBOARD] Switching & training database '{resolved}'...")
        switch_info = switch_active_database(
            args.uri,
            resolved,
            update_env_file=True,
            run_sync=not args.skip_sync,
        )
        print(f"[ONBOARD] {switch_info.get('message')}")
    else:
        print(f"[ONBOARD] Refreshing DbBrain & DbProfile for active DB '{settings.mongodb_db_name}'...")

    db = _get_read_db()
    if db is None:
        print("[ERROR] Unable to connect to MongoDB using current configuration.", file=sys.stderr)
        return 1

    brain = learn_db_brain(db, force_refresh=True, save_to_disk=True)
    profile = get_db_profile(force_refresh=True)
    if brain is None:
        print("[ERROR] Failed to learn DbBrain schema.", file=sys.stderr)
        return 1

    print(
        f"[BRAIN] Learned DB='{brain.db_name}' ({profile.company_name}) | "
        f"Collections={len(brain.collections)} | Prefixes={len(brain.code_prefixes)} | "
        f"Teams={len(brain.team_names)} | Relations={len(brain.relationships)}"
    )

    probes = run_self_verification(db, brain, role=args.role, include_chat=args.include_chat)
    passed_cnt = sum(1 for p in probes if p.passed)
    total_cnt = len(probes)

    if args.json:
        print(
            json.dumps(
                {
                    "database": brain.db_name,
                    "company": profile.company_name,
                    "switch": {k: v for k, v in switch_info.items() if k != "profile"},
                    "probes": [
                        {"name": p.name, "passed": p.passed, "detail": p.detail, "sources": list(p.sources)}
                        for p in probes
                    ],
                    "passed": passed_cnt,
                    "total": total_cnt,
                    "elapsed_seconds": round(time.time() - t0, 2),
                },
                indent=2,
            )
        )
    else:
        print(f"\n=== Self-Verification Results ({passed_cnt}/{total_cnt} PASSED in {time.time() - t0:.1f}s) ===")
        for p in probes:
            status = "PASS" if p.passed else "FAIL"
            print(f"[{status}] {p.name}: {p.detail} | sources={list(p.sources)}")

    return 0 if passed_cnt == total_cnt else 2


if __name__ == "__main__":
    raise SystemExit(main())
