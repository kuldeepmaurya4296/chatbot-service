"""Runtime MongoDB database validation, deep wipe, and full re-training switcher."""
from __future__ import annotations

import logging
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import chromadb
from pymongo import MongoClient

from app.config import settings
from app.rag.db_profile import DbProfile, get_db_profile, reset_all_runtime_caches
from app.rag.incremental_sync import OverallSyncResult, sync_mongodb_incremental
from app.rag.mongo_catalog import audit_mongo_collections
from app.rag.retriever import get_collection_name
from app.rag.sync_state import SyncLockError, SyncLockManager, _resolve_checkpoint_path, _resolve_lock_path

_logger = logging.getLogger("chatbot.rag.db_switcher")
_ENV_PATH = Path(".env")


def parse_db_name_from_uri(uri: str, explicit_db: str | None = None) -> str:
    """Validates a MongoDB connection URI and resolves the target database name."""
    clean_uri = (uri or "").strip()
    if not clean_uri.startswith(("mongodb://", "mongodb+srv://")):
        raise ValueError("Invalid MongoDB URL. URI must start with 'mongodb://' or 'mongodb+srv://'.")

    if explicit_db and explicit_db.strip():
        return explicit_db.strip()

    parsed = urlparse(clean_uri)
    path_db = (parsed.path or "").lstrip("/").split("?")[0].strip()
    if path_db:
        return path_db
    raise ValueError("Database name not found in MongoDB URL. Provide '/<db_name>' in URL or specify db_name.")


def verify_mongo_connection(uri: str, db_name: str) -> tuple[int, list[str]]:
    """Tests connectivity and verifies non-empty collections in the target database before mutating state."""
    client: MongoClient[dict[str, Any]] | None = None
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=6000, connectTimeoutMS=6000, datetime_conversion="DATETIME_AUTO")
        client.admin.command("ping")
        db = client[db_name]
        audit = audit_mongo_collections(db)
        usable = sorted(set(audit["approved"]) | set(audit["unreviewed"]))
        if not usable:
            raise ValueError(f"Database '{db_name}' has no readable collections.")
        return len(usable), usable
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def update_env_database_config(uri: str, db_name: str, env_path: Path | None = None) -> Path | None:
    """Safely backs up .env and updates MONGODB_URI and MONGODB_DB_NAME lines."""
    target = env_path or _ENV_PATH
    os.environ["MONGODB_URI"] = uri
    os.environ["MONGODB_DB_NAME"] = db_name
    if not target.exists():
        return None

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = target.with_name(f"{target.name}.bak_{ts}")
    shutil.copy2(target, backup)

    content = target.read_text(encoding="utf-8")
    for key, val in (("MONGODB_URI", uri), ("MONGODB_DB_NAME", db_name)):
        if re.search(rf"^{key}\s*=", content, re.MULTILINE):
            content = re.sub(rf"^{key}\s*=.*$", f"{key}={val}", content, flags=re.MULTILINE)
        else:
            suffix = "" if content.endswith("\n") else "\n"
            content += f"{suffix}{key}={val}\n"
    target.write_text(content, encoding="utf-8")
    return backup


def wipe_vector_and_sync_state(
    *,
    chroma_persist_dir: str | None = None,
    checkpoint_path: Path | None = None,
    lock_path: Path | None = None,
) -> int:
    """Clears all ChromaDB vectors, checkpoints, stale locks, and runtime caches without OS file-lock conflicts."""
    persist_dir = chroma_persist_dir or settings.chroma_persist_dir
    col_name = get_collection_name(settings.chunking_mode)
    removed_chunks = 0

    try:
        client = chromadb.PersistentClient(path=persist_dir)
        try:
            existing = client.get_collection(name=col_name)
            removed_chunks = int(existing.count())
            client.delete_collection(name=col_name)
        except Exception:
            pass
        client.get_or_create_collection(
            name=col_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": settings.embedding_model,
                "chunking_mode": settings.chunking_mode,
            },
        )
    except Exception as exc:
        _logger.warning("Chroma collection reset warning (%s)", type(exc).__name__)

    cp_file = _resolve_checkpoint_path(checkpoint_path)
    cp_file.parent.mkdir(parents=True, exist_ok=True)
    cp_file.write_text("{}", encoding="utf-8")

    lk_file = _resolve_lock_path(lock_path)
    if lk_file.exists():
        try:
            lk_file.unlink()
        except OSError:
            pass

    for brain_file in Path("data").glob("db_brain_*.json"):
        try:
            brain_file.unlink()
        except OSError:
            pass

    reset_all_runtime_caches()
    return removed_chunks


def verify_active_db_readiness(
    db: Any,
    brain: Any,
    *,
    role: str = "super-admin",
) -> dict[str, Any]:
    """Runs fast deterministic readiness probes (schema, retrieval, empty honesty, safe agg, RBAC) on switched DB."""
    from app.rag.mongo_agent import execute_safe_mongo_tool  # noqa: PLC0415
    from app.rag.mongo_catalog import SENSITIVE_EXCLUDED_COLLECTIONS  # noqa: PLC0415
    from app.rag.retriever import ROLE_ACCESS, retrieve  # noqa: PLC0415

    probes: list[dict[str, Any]] = []
    cols = getattr(brain, "collections", {}) or {}

    probes.append({
        "name": "Schema & DbBrain Profile",
        "passed": len(cols) > 0,
        "detail": f"collections={len(cols)}, prefixes={len(getattr(brain, 'code_prefixes', {}) or {})}",
    })

    populated = sorted((s for s in cols.values() if s.count > 0), key=lambda s: -s.count)
    if populated:
        top_col = populated[0]
        chunks = retrieve(f"Database me {top_col.name} ke total kitne records hain?", role=role, top_k=8)
        hit = any(f"mongo:{top_col.name}" == c.source or str(top_col.count) in c.text for c in chunks)
        probes.append({
            "name": f"Live Count ({top_col.name})",
            "passed": hit and len(chunks) > 0,
            "detail": f"expected={top_col.count}, chunks={len(chunks)}",
        })

    empties = [s for s in cols.values() if s.count == 0 and s.access_level in ROLE_ACCESS.get(role, [])]
    if empties:
        emp_col = empties[0]
        chunks = retrieve(f"Kya abhi {emp_col.name} me koi records hain?", role=role, top_k=6)
        hit = any(
            c.source == f"mongo:{emp_col.name}" and ("Total Stored Documents**: 0" in c.text or "0 stored" in c.text)
            for c in chunks
        )
        probes.append({
            "name": f"Empty Collection Honesty ({emp_col.name})",
            "passed": hit,
            "detail": f"chunks={len(chunks)}, zero_honesty={hit}",
        })

    enum_col = next((s for s in populated if getattr(s, "enums", None)), None)
    if enum_col and db is not None:
        first_enum = next(iter(enum_col.enums.keys()))
        try:
            agg_res = execute_safe_mongo_tool(
                db,
                {
                    "action": "aggregate",
                    "collection": enum_col.name,
                    "pipeline": [{"$group": {"_id": f"${first_enum}", "count": {"$sum": 1}}}, {"$limit": 5}],
                },
                role=role,
                brain=brain,
            )
            probes.append({
                "name": f"Dynamic Safe Aggregation ({enum_col.name}.{first_enum})",
                "passed": agg_res.get("returned", 0) > 0,
                "detail": f"groups={agg_res.get('returned', 0)}",
            })
        except Exception as exc:
            probes.append({
                "name": f"Dynamic Safe Aggregation ({enum_col.name}.{first_enum})",
                "passed": False,
                "detail": f"{type(exc).__name__}",
            })

    rbac_ok = True
    if db is not None:
        for sens in list(SENSITIVE_EXCLUDED_COLLECTIONS)[:2]:
            try:
                execute_safe_mongo_tool(db, {"action": "count", "collection": sens}, role=role, brain=brain)
                rbac_ok = False
            except PermissionError:
                pass
    probes.append({
        "name": "RBAC & Sensitive Collection Guard",
        "passed": rbac_ok,
        "detail": "enforced" if rbac_ok else "leaked",
    })

    passed = sum(1 for p in probes if p["passed"])
    return {"passed": passed, "total": len(probes), "probes": probes}


def switch_active_database(
    uri: str,
    db_name: str | None = None,
    *,
    update_env_file: bool = True,
    run_sync: bool = True,
    verify: bool = True,
) -> dict[str, Any]:
    """Switches runtime MongoDB database: validates target, wipes previous data, updates settings, and re-trains."""
    t0 = time.time()
    resolved_db = parse_db_name_from_uri(uri, db_name)
    collection_count, usable_collections = verify_mongo_connection(uri, resolved_db)

    lock_mgr = SyncLockManager(ttl_seconds=1800)
    if lock_mgr.is_locked():
        raise SyncLockError("Cannot switch database while an active synchronization lock is held.")

    prev_uri = settings.mongodb_uri
    prev_db = settings.mongodb_db_name

    # Apply new runtime settings & persist .env safely
    settings.mongodb_uri = uri
    settings.mongodb_db_name = resolved_db
    if update_env_file:
        update_env_database_config(uri, resolved_db)

    try:
        purged_chunks = wipe_vector_and_sync_state()
        sync_result: OverallSyncResult | None = None
        if run_sync:
            sync_result = sync_mongodb_incremental(purge_legacy=True, force_full=True)
        reset_all_runtime_caches()
        profile: DbProfile = get_db_profile(force_refresh=True)
        brain_summary: dict[str, Any] = {}
        verification_summary: dict[str, Any] = {}
        try:
            from app.rag.db_brain import learn_db_brain  # noqa: PLC0415
            from app.rag.entity_lookup import _get_read_db  # noqa: PLC0415

            brain = learn_db_brain(force_refresh=True, save_to_disk=True)
            if brain is not None:
                brain_summary = {
                    "collections_profiled": len(brain.collections),
                    "prefixes_learned": len(brain.code_prefixes),
                    "teams_learned": len(brain.team_names),
                    "relationships_learned": len(brain.relationships),
                }
                if run_sync and verify:
                    verification_summary = verify_active_db_readiness(_get_read_db(), brain)
        except Exception as exc:
            _logger.debug("DbBrain learn skipped during switch (%s)", type(exc).__name__)
    except Exception:
        settings.mongodb_uri = prev_uri
        settings.mongodb_db_name = prev_db
        reset_all_runtime_caches()
        raise

    elapsed = round(time.time() - t0, 2)
    return {
        "status": "ok",
        "database_name": resolved_db,
        "company_name": profile.company_name,
        "brand_name": profile.brand_name,
        "collections_discovered": collection_count,
        "collections_synced": len(sync_result.collections_synced) if sync_result else len(usable_collections),
        "previous_chunks_purged": purged_chunks,
        "total_chunks": sync_result.total_chunks if sync_result else 0,
        "elapsed_seconds": elapsed,
        "message": (
            f"Switched to '{resolved_db}' ({profile.company_name}). "
            f"Purged {purged_chunks} old chunks and indexed {sync_result.total_chunks if sync_result else 0} new chunks."
        ),
        "profile": profile,
        "brain_summary": brain_summary,
        "verification_summary": verification_summary,
    }
