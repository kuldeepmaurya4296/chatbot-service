"""Optimized batched incremental synchronization pipeline between MongoDB Atlas and ChromaDB."""
from __future__ import annotations

import logging
import random
import time
import tracemalloc
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, TypeVar

from pymongo.database import Database

from app.config import settings
from app.rag.bm25 import invalidate_bm25_cache
from app.rag.ingest import _get_collection
from app.rag.mongo_catalog import (
    APPROVED_COLLECTIONS,
    CollectionSpec,
    audit_mongo_collections,
    get_effective_approved_collections,
)
from app.rag.mongo_ingest import _connect_mongo, purge_non_mongo_documents
from app.rag.mongo_serializer import extract_record_identifier, serialize_mongo_document
from app.rag.record_chunker import MongoChunk, chunk_record, compute_content_hash
from app.rag.retriever import invalidate_collection_cache
from app.rag.sync_state import CheckpointManager, SyncLockManager

_logger = logging.getLogger("chatbot.rag.incremental_sync")
_T = TypeVar("_T")
_MAX_TRANSIENT_RETRIES: int = 3
_RETRY_BASE_DELAY_S: float = 0.05


@dataclass
class SyncStats:
    """Detailed telemetry and mutation counts for a single collection sync run."""

    collection_name: str
    new_documents: int = 0
    modified_documents: int = 0
    unchanged_documents: int = 0
    deleted_documents: int = 0
    empty_or_invalid_documents: int = 0
    failed_documents: int = 0
    failed_doc_ids: list[str] = field(default_factory=list)
    total_chunks_upserted: int = 0
    total_chunks_pruned: int = 0
    batches_completed: int = 0
    mongo_read_seconds: float = 0.0
    chunk_embed_upsert_seconds: float = 0.0
    status: str = "success"
    elapsed_seconds: float = 0.0


@dataclass
class OverallSyncResult:
    """Overall summary report across all synchronized MongoDB collections."""

    collections_synced: list[SyncStats] = field(default_factory=list)
    total_new: int = 0
    total_modified: int = 0
    total_unchanged: int = 0
    total_deleted: int = 0
    total_empty_invalid: int = 0
    total_failed: int = 0
    failed_doc_ids: dict[str, list[str]] = field(default_factory=dict)
    total_chunks: int = 0
    total_pruned: int = 0
    mongo_read_seconds: float = 0.0
    chunk_embed_upsert_seconds: float = 0.0
    peak_memory_mb: float = 0.0
    docs_per_minute: float = 0.0
    chunks_per_minute: float = 0.0
    status: str = "ok"
    message: str = ""
    elapsed_seconds: float = 0.0


def build_timestamp_query(
    watermark: datetime | None,
    lookback_seconds: int = 60,
    timestamp_field: str = "updatedAt",
) -> dict[str, Any]:
    """Constructs MongoDB query filter applying lookback window for clock skew tolerance."""
    if watermark is None:
        return {}
    threshold = watermark - timedelta(seconds=lookback_seconds)
    return {
        "$or": [
            {timestamp_field: {"$gte": threshold}},
            {"createdAt": {"$gte": threshold}},
        ]
    }


def prune_chunks_for_record(chroma_col: Any, collection_name: str, record_id: str) -> None:
    """Deletes all chunks belonging to a specific record using atomic doc_key matching."""
    doc_key = f"{collection_name}::{record_id}"
    try:
        chroma_col.delete(where={"doc_key": doc_key})
    except Exception as exc:
        _logger.debug("Prune chunks for doc_key %r skipped or empty: %s", doc_key, exc)


def prune_orphaned_chunks(chroma_col: Any, doc_key: str, active_chunk_ids: set[str]) -> int:
    """Deletes old chunk IDs for a record that are not present in the new chunk set."""
    try:
        res = chroma_col.get(where={"doc_key": doc_key})
        existing_ids = set(res.get("ids", []))
        orphaned = list(existing_ids - active_chunk_ids)
        if orphaned:
            chroma_col.delete(ids=orphaned)
            return len(orphaned)
    except Exception as exc:
        _logger.debug("Orphaned chunk cleanup skipped for %s: %s", doc_key, exc)
    return 0


def _bulk_prune_modified_orphans(
    chroma_col: Any,  # chromadb Collection or MockChromaCollection
    collection_name: str,
    active_ids_by_doc: dict[str, set[str]],
) -> int:
    """Deletes stale chunk IDs across modified records in one bulk metadata scan."""
    if not active_ids_by_doc:
        return 0
    try:
        res = chroma_col.get(where={"collection_name": collection_name}, include=["metadatas"])
        ids: list[str] = res.get("ids") or []
        metas: list[dict[str, Any] | None] = res.get("metadatas") or []
        if metas and len(ids) == len(metas):
            orphans: list[str] = []
            for cid, meta in zip(ids, metas):
                dk = str((meta or {}).get("doc_key", ""))
                if dk in active_ids_by_doc and cid not in active_ids_by_doc[dk]:
                    orphans.append(cid)
            if orphans:
                chroma_col.delete(ids=orphans)
                return len(orphans)
            return 0
    except Exception:
        pass
    return sum(prune_orphaned_chunks(chroma_col, dk, active_ids) for dk, active_ids in active_ids_by_doc.items())


def upsert_record_chunks(chroma_col: Any, chunks: list[MongoChunk], batch_size: int = 500) -> int:
    """Upserts deduplicated non-empty record chunks into ChromaDB in configured batch sizes."""
    if not chunks:
        return 0
    seen_ids: set[str] = set()
    clean: list[MongoChunk] = []
    for chunk in chunks:
        if chunk.text and chunk.text.strip() and chunk.chunk_id not in seen_ids:
            seen_ids.add(chunk.chunk_id)
            clean.append(chunk)
    for i in range(0, len(clean), batch_size):
        batch = clean[i : i + batch_size]
        chroma_col.upsert(
            documents=[c.text for c in batch],
            ids=[c.chunk_id for c in batch],
            metadatas=[c.metadata for c in batch],
        )
    return len(clean)


def _is_transient_sync_error(exc: Exception) -> bool:
    """Identifies transient I/O or database errors eligible for bounded retry."""
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    return any(tok in name or tok in msg for tok in ("timeout", "connection", "temporary", "reset", "unavailable", "busy", "locked"))


def _run_with_backoff(
    operation: Callable[[], _T],
    max_attempts: int = _MAX_TRANSIENT_RETRIES,
    base_delay: float = _RETRY_BASE_DELAY_S,
) -> _T:
    """Executes an operation with bounded exponential backoff and jitter on transient errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not _is_transient_sync_error(exc):
                raise
            delay = min(2.0, base_delay * (2 ** (attempt - 1))) * random.uniform(0.8, 1.2)
            _logger.warning("Transient sync failure (%s) attempt %d/%d; retrying in %.2fs", type(exc).__name__, attempt, max_attempts, delay)
            time.sleep(delay)
    raise last_exc  # type: ignore[misc]


def reconcile_collection_deletions(
    db: Database[dict[str, Any]],
    spec: CollectionSpec,
    chroma_col: Any,
    known_hashes: dict[str, str],
) -> tuple[int, list[str]]:
    """Identifies and purges ChromaDB chunks for documents removed from MongoDB collection."""
    if not known_hashes:
        return 0, []
    try:
        total_count = db[spec.name].count_documents({})
    except Exception as exc:
        _logger.error("Failed counting docs in %s; aborting deletion reconciliation: %s", spec.name, exc)
        return 0, []

    active_cursor = _apply_cursor_options(
        db[spec.name].find(
            {},
            {
                "_id": 1,
                "recordId": 1,
                "invoiceNumber": 1,
                "employeeId": 1,
                "code": 1,
                "slug": 1,
                "name": 1,
                "title": 1,
            },
        ),
        batch_size=1000,
        sort_by_id=False,
    )
    active_ids = {extract_record_identifier(doc) for doc in active_cursor if isinstance(doc, dict)}

    if total_count > 0 and (len(active_ids) == 0 or len(active_ids) < int(total_count * 0.8)):
        _logger.error(
            "Safety guard triggered: %s has %d docs in Mongo, cursor returned %d (<80%%). Aborting deletion.",
            spec.name,
            total_count,
            len(active_ids),
        )
        return 0, []

    deleted_ids = [rid for rid in known_hashes if rid not in active_ids]
    if len(known_hashes) > 10 and len(deleted_ids) > int(len(known_hashes) * 0.5):
        _logger.error(
            "Safety guard triggered: anomalous mass deletion (%d/%d) on %s blocked.",
            len(deleted_ids),
            len(known_hashes),
            spec.name,
        )
        return 0, []
    for rid in deleted_ids:
        prune_chunks_for_record(chroma_col, spec.name, rid)

    return len(deleted_ids), deleted_ids


def _collection_has_timestamps(db: Database[dict[str, Any]], collection_name: str) -> bool:
    """Checks whether at least one document in collection has updatedAt or createdAt."""
    sample = db[collection_name].find_one(
        {"$or": [{"updatedAt": {"$exists": True}}, {"createdAt": {"$exists": True}}]},
        {"_id": 1},
    )
    return sample is not None


def _process_candidate_doc(
    doc: dict[str, Any],
    spec: CollectionSpec,
    chroma_col: Any,
    current_hashes: dict[str, str],
    stats: SyncStats,
) -> list[MongoChunk]:
    """Evaluates a single document for changes, prunes stale chunks if modified, and returns new chunks."""
    if not isinstance(doc, dict) or not doc:
        stats.empty_or_invalid_documents += 1
        return []
    record_id = extract_record_identifier(doc)
    serialized = serialize_mongo_document(doc, collection_name=spec.name)
    if not serialized or not serialized.strip():
        stats.empty_or_invalid_documents += 1
        return []
    doc_hash = compute_content_hash(serialized)

    if record_id in current_hashes and current_hashes[record_id] == doc_hash:
        stats.unchanged_documents += 1
        return []

    is_modified = record_id in current_hashes
    chunks = [
        c
        for c in chunk_record(doc, serialized, collection_name=spec.name, department=spec.department, access_level=spec.access_level)
        if c.text and c.text.strip()
    ]
    if not chunks:
        stats.empty_or_invalid_documents += 1
        return []

    upsert_record_chunks(chroma_col, chunks)
    if is_modified:
        stats.modified_documents += 1
        pruned = prune_orphaned_chunks(chroma_col, f"{spec.name}::{record_id}", {c.chunk_id for c in chunks})
        stats.total_chunks_pruned += pruned
    else:
        stats.new_documents += 1

    stats.total_chunks_upserted += len(chunks)
    current_hashes[record_id] = doc_hash
    return chunks


def _apply_cursor_options(cursor: Any, batch_size: int, sort_by_id: bool = True) -> Iterable[dict[str, Any]]:
    """Applies deterministic sort and cursor batch size strictly on PyMongo-like cursors."""
    if hasattr(cursor, "batch_size"):
        if sort_by_id and hasattr(cursor, "sort"):
            cursor = cursor.sort("_id", 1)
        cursor = cursor.batch_size(batch_size)
    return cursor


def _prepare_batch(
    docs: list[dict[str, Any]],
    spec: CollectionSpec,
    current_hashes: dict[str, str],
    stats: SyncStats,
) -> tuple[list[MongoChunk], dict[str, str], dict[str, set[str]], int, int, str | None]:
    """Serializes, hash-diffs, and chunks a batch without mutating ChromaDB or committed hashes."""
    batch_chunks: list[MongoChunk] = []
    pending_hashes: dict[str, str] = {}
    modified_doc_keys: dict[str, set[str]] = {}
    new_cnt = 0
    mod_cnt = 0
    last_rid: str | None = None

    for doc in docs:
        if not isinstance(doc, dict) or not doc:
            stats.empty_or_invalid_documents += 1
            continue
        rid = extract_record_identifier(doc)
        last_rid = rid
        try:
            serialized = serialize_mongo_document(doc, collection_name=spec.name)
            if not serialized or not serialized.strip():
                stats.empty_or_invalid_documents += 1
                continue
            doc_hash = compute_content_hash(serialized)
            if current_hashes.get(rid) == doc_hash:
                stats.unchanged_documents += 1
                continue

            rec_chunks = [
                c
                for c in chunk_record(
                    doc,
                    serialized,
                    collection_name=spec.name,
                    department=spec.department,
                    access_level=spec.access_level,
                )
                if c.text and c.text.strip()
            ]
            if not rec_chunks:
                stats.empty_or_invalid_documents += 1
                continue

            if rid in current_hashes:
                mod_cnt += 1
                modified_doc_keys[f"{spec.name}::{rid}"] = {c.chunk_id for c in rec_chunks}
            else:
                new_cnt += 1
            batch_chunks.extend(rec_chunks)
            pending_hashes[rid] = doc_hash
        except Exception as exc:
            stats.failed_documents += 1
            stats.failed_doc_ids.append(rid)
            _logger.error("Failed preparing document %s in %s (%s)", rid, spec.name, type(exc).__name__)
    return batch_chunks, pending_hashes, modified_doc_keys, new_cnt, mod_cnt, last_rid


def _commit_prepared_batch(
    chroma_col: Any,
    spec: CollectionSpec,
    batch_chunks: list[MongoChunk],
    pending_hashes: dict[str, str],
    modified_doc_keys: dict[str, set[str]],
    new_cnt: int,
    mod_cnt: int,
    last_rid: str | None,
    batch_num: int,
    current_hashes: dict[str, str],
    checkpoint_mgr: CheckpointManager,
    stats: SyncStats,
    batch_size: int,
    raise_on_batch_error: bool,
) -> None:
    """Upserts a prepared batch to ChromaDB, prunes modified orphans, and commits batch checkpoint."""
    t_up = time.perf_counter()
    try:
        upserted = _run_with_backoff(lambda: upsert_record_chunks(chroma_col, batch_chunks, batch_size=batch_size))
        pruned = _bulk_prune_modified_orphans(chroma_col, spec.name, modified_doc_keys)
    except Exception as exc:
        stats.chunk_embed_upsert_seconds += time.perf_counter() - t_up
        failed_ids = list(pending_hashes.keys())
        stats.failed_documents += len(failed_ids)
        stats.failed_doc_ids.extend(failed_ids)
        _logger.error("Batch %d upsert failed in %s (%d docs): %s", batch_num, spec.name, len(failed_ids), type(exc).__name__)
        if raise_on_batch_error:
            raise
        return

    stats.chunk_embed_upsert_seconds += time.perf_counter() - t_up
    stats.new_documents += new_cnt
    stats.modified_documents += mod_cnt
    stats.total_chunks_upserted += upserted
    stats.total_chunks_pruned += pruned
    stats.batches_completed += 1
    current_hashes.update(pending_hashes)
    _logger.info(
        "Batch committed: collection=%s batch=%d new=%d modified=%d chunks=%d elapsed=%.2fs",
        spec.name,
        batch_num,
        new_cnt,
        mod_cnt,
        upserted,
        time.perf_counter() - t_up,
    )
    checkpoint_mgr.update_batch_progress(
        collection_name=spec.name,
        record_hashes=current_hashes,
        last_processed_doc_id=last_rid,
        batch_number=batch_num,
        total_chunks=stats.total_chunks_upserted,
        failed_doc_ids=stats.failed_doc_ids,
    )


def _iter_doc_batches(cursor: Iterable[dict[str, Any]], batch_size: int) -> Iterable[list[dict[str, Any]]]:
    """Yields bounded slices of documents from a cursor without buffering the full collection."""
    buf: list[dict[str, Any]] = []
    for doc in cursor:
        buf.append(doc)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf


def retry_failed_documents(
    db: Database[dict[str, Any]],
    spec: CollectionSpec,
    chroma_col: Any,
    checkpoint_mgr: CheckpointManager,
    batch_size: int | None = None,
) -> int:
    """Retries previously recorded failed document IDs in a collection and clears resolved IDs."""
    failed_ids = checkpoint_mgr.get_failed_doc_ids(spec.name)
    if not failed_ids:
        return 0
    active_bs = batch_size or settings.sync_batch_size
    ckpt = checkpoint_mgr.get_checkpoint(spec.name)
    current_hashes = dict(ckpt.record_hashes)
    stats = SyncStats(collection_name=spec.name)
    remaining_failed: list[str] = []
    repaired = 0

    for doc in db[spec.name].find({}):
        if not isinstance(doc, dict) or not doc:
            continue
        rid = extract_record_identifier(doc)
        if rid not in failed_ids:
            continue
        chunks, pending_h, mod_keys, new_c, mod_c, _ = _prepare_batch([doc], spec, current_hashes, stats)
        if chunks:
            try:
                _run_with_backoff(lambda: upsert_record_chunks(chroma_col, chunks, batch_size=active_bs))
                _bulk_prune_modified_orphans(chroma_col, spec.name, mod_keys)
                current_hashes.update(pending_h)
                repaired += new_c + mod_c
            except Exception:
                remaining_failed.append(rid)
        elif stats.failed_documents:
            remaining_failed.append(rid)

    checkpoint_mgr.update_batch_progress(
        collection_name=spec.name,
        record_hashes=current_hashes,
        last_processed_doc_id=ckpt.last_processed_doc_id,
        batch_number=ckpt.last_batch_number,
        total_chunks=ckpt.total_chunks + repaired,
        failed_doc_ids=remaining_failed,
    )
    return repaired


def sync_collection_incremental(
    db: Database[dict[str, Any]],
    spec: CollectionSpec,
    chroma_col: Any,
    checkpoint_mgr: CheckpointManager,
    lookback_seconds: int = 60,
    force_full: bool = False,
    batch_size: int | None = None,
    lock_mgr: SyncLockManager | None = None,
    raise_on_batch_error: bool = True,
) -> SyncStats:
    """Incrementally synchronizes a collection in streaming batches with batch checkpoints."""
    start_time = time.time()
    sync_run_time = datetime.now(timezone.utc)
    active_bs = max(1, batch_size or settings.sync_batch_size)
    checkpoint = checkpoint_mgr.get_checkpoint(spec.name)
    watermark = None if force_full else checkpoint_mgr.get_watermark(spec.name)

    stats = SyncStats(collection_name=spec.name)
    current_hashes = dict(checkpoint.record_hashes)
    has_ts = _collection_has_timestamps(db, spec.name)
    mongo_filter = build_timestamp_query(watermark, lookback_seconds) if (watermark and has_ts) else {}

    t_read = time.perf_counter()
    cursor = _apply_cursor_options(db[spec.name].find(mongo_filter), batch_size=active_bs)
    stats.mongo_read_seconds += time.perf_counter() - t_read

    batch_num = checkpoint.last_batch_number
    last_doc_id = checkpoint.last_processed_doc_id

    for doc_batch in _iter_doc_batches(cursor, active_bs):
        batch_num += 1
        chunks, pending_h, mod_keys, new_c, mod_c, b_last_rid = _prepare_batch(doc_batch, spec, current_hashes, stats)
        last_doc_id = b_last_rid or last_doc_id
        if chunks:
            _commit_prepared_batch(
                chroma_col=chroma_col,
                spec=spec,
                batch_chunks=chunks,
                pending_hashes=pending_h,
                modified_doc_keys=mod_keys,
                new_cnt=new_c,
                mod_cnt=mod_c,
                last_rid=last_doc_id,
                batch_num=batch_num,
                current_hashes=current_hashes,
                checkpoint_mgr=checkpoint_mgr,
                stats=stats,
                batch_size=active_bs,
                raise_on_batch_error=raise_on_batch_error,
            )
        if lock_mgr is not None:
            lock_mgr.heartbeat()

    del_count, deleted_ids = reconcile_collection_deletions(db, spec, chroma_col, current_hashes)
    stats.deleted_documents = del_count
    for rid in deleted_ids:
        current_hashes.pop(rid, None)

    checkpoint_mgr.update_checkpoint(
        spec.name,
        sync_run_time,
        current_hashes,
        len(current_hashes),
        stats.total_chunks_upserted,
        status="partial" if stats.failed_documents > 0 else "success",
        last_processed_doc_id=last_doc_id,
        last_batch_number=batch_num,
        failed_doc_ids=stats.failed_doc_ids,
    )
    stats.elapsed_seconds = round(time.time() - start_time, 3)
    return stats


def _sync_all_collections(
    db: Database[dict[str, Any]],
    chroma_col: Any,
    checkpoint_mgr: CheckpointManager,
    lock_mgr: SyncLockManager,
    force_full: bool,
    batch_size: int | None = None,
    continue_on_error: bool = False,
) -> OverallSyncResult:
    """Iterates through approved and newly discovered collections executing batched incremental sync."""
    res = OverallSyncResult()
    effective_specs = get_effective_approved_collections(db)
    for spec in effective_specs.values():
        try:
            stats = sync_collection_incremental(
                db,
                spec,
                chroma_col,
                checkpoint_mgr,
                force_full=force_full,
                batch_size=batch_size,
                lock_mgr=lock_mgr,
                raise_on_batch_error=not continue_on_error,
            )
            res.collections_synced.append(stats)
            res.total_new += stats.new_documents
            res.total_modified += stats.modified_documents
            res.total_unchanged += stats.unchanged_documents
            res.total_deleted += stats.deleted_documents
            res.total_empty_invalid += stats.empty_or_invalid_documents
            res.total_failed += stats.failed_documents
            if stats.failed_doc_ids:
                res.failed_doc_ids[spec.name] = list(stats.failed_doc_ids)
            res.total_chunks += stats.total_chunks_upserted
            res.total_pruned += stats.total_chunks_pruned
            res.mongo_read_seconds += stats.mongo_read_seconds
            res.chunk_embed_upsert_seconds += stats.chunk_embed_upsert_seconds
            lock_mgr.heartbeat()
        except Exception as exc:
            _logger.error("Failed syncing collection %s: %s", spec.name, type(exc).__name__)
            res.collections_synced.append(SyncStats(collection_name=spec.name, status=f"error: {type(exc).__name__}"))
    return res


def sync_mongodb_incremental(
    purge_legacy: bool = True,
    force_full: bool = False,
    lock_ttl: int = 1800,
    batch_size: int | None = None,
    continue_on_error: bool = True,
    profile_memory: bool = False,
) -> OverallSyncResult:
    """Coordinates batched full or incremental synchronization across approved MongoDB collections."""
    start_time = time.time()
    was_tracing = tracemalloc.is_tracing()
    if profile_memory and not was_tracing:
        tracemalloc.start()

    lock_mgr = SyncLockManager(ttl_seconds=lock_ttl)
    lock_mgr.acquire()
    try:
        db = _connect_mongo()
        chroma_col = _get_collection()
        if purge_legacy:
            purge_non_mongo_documents(chroma_col)

        checkpoint_mgr = CheckpointManager()
        audit_mongo_collections(db)

        res = _sync_all_collections(
            db,
            chroma_col,
            checkpoint_mgr,
            lock_mgr,
            force_full=force_full,
            batch_size=batch_size,
            continue_on_error=continue_on_error,
        )
        invalidate_collection_cache()
        invalidate_bm25_cache()

        res.elapsed_seconds = round(time.time() - start_time, 3)
        total_seen = res.total_new + res.total_modified + res.total_unchanged + res.total_empty_invalid
        minutes = max(res.elapsed_seconds / 60.0, 1e-6)
        res.docs_per_minute = round(total_seen / minutes, 1)
        res.chunks_per_minute = round(res.total_chunks / minutes, 1)
        res.mongo_read_seconds = round(res.mongo_read_seconds, 3)
        res.chunk_embed_upsert_seconds = round(res.chunk_embed_upsert_seconds, 3)
        if profile_memory and not was_tracing:
            _, peak = tracemalloc.get_traced_memory()
            res.peak_memory_mb = round(peak / 1048576.0, 2)
            tracemalloc.stop()

        res.message = (
            f"Synced {len(res.collections_synced)} collections in {res.elapsed_seconds}s: "
            f"{res.total_new} new, {res.total_modified} modified, "
            f"{res.total_unchanged} unchanged, {res.total_deleted} deleted, "
            f"{res.total_empty_invalid} empty/invalid, {res.total_failed} failed. "
            f"Total chunks upserted: {res.total_chunks}."
        )
        return res
    finally:
        if profile_memory and not was_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()
        lock_mgr.release()
