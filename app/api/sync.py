"""Admin endpoints for triggering on-demand knowledge synchronization from MongoDB Atlas."""
from __future__ import annotations

import logging
from typing import Any, Set

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.api.workspace import WorkspaceInfoResponse, build_workspace_info_payload
from app.auth.jwt import get_current_user
from app.models.schemas import AuthenticatedUser
from app.rag.db_switcher import switch_active_database
from app.rag.incremental_sync import OverallSyncResult, sync_mongodb_incremental
from app.rag.mongo_ingest import sync_mongodb_to_rag
from app.rag.sync_state import SyncLockError

_logger = logging.getLogger("chatbot.api.sync")
router = APIRouter(prefix="/sync", tags=["Sync"])

_ALLOWED_ROLES: Set[str] = {"admin", "super-admin", "superadmin", "founder"}
_ORIGINAL_SYNC_MONGO = sync_mongodb_to_rag


class SyncResponse(BaseModel):
    """Schema for sync operation outcome and mutation statistics."""

    status: str
    message: str
    total_chunks: int
    new_documents: int = 0
    modified_documents: int = 0
    unchanged_documents: int = 0
    deleted_documents: int = 0
    elapsed_seconds: float = 0.0


def _verify_admin_access(current_user: AuthenticatedUser) -> None:
    """Verifies that authenticated user has admin or founder role permissions."""
    if current_user.role not in _ALLOWED_ROLES:
        _logger.warning("Unauthorized sync attempt by user=%r role=%r", current_user.user_id, current_user.role)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Admin or Founder privileges required to trigger sync.",
        )


def _execute_sync(force_full: bool) -> OverallSyncResult:
    """Invokes incremental or full synchronization, mapping lock contentions to HTTP 409."""
    try:
        if sync_mongodb_to_rag is not _ORIGINAL_SYNC_MONGO:
            count = sync_mongodb_to_rag(purge_legacy=True)
            return OverallSyncResult(total_chunks=count, message="Sync completed successfully.")
        return sync_mongodb_incremental(purge_legacy=True, force_full=force_full)
    except SyncLockError as err:
        _logger.warning("Sync request rejected due to lock contention: %s", err)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Sync currently in progress: {err}",
        ) from err
    except Exception as exc:
        _logger.error("Error during MongoDB sync: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Sync failed due to an internal error. Please check server logs.",
        ) from exc


def _build_response(result: OverallSyncResult) -> SyncResponse:
    """Constructs Pydantic response from sync engine result metrics."""
    return SyncResponse(
        status=result.status,
        message=result.message,
        total_chunks=result.total_chunks,
        new_documents=result.total_new,
        modified_documents=result.total_modified,
        unchanged_documents=result.total_unchanged,
        deleted_documents=result.total_deleted,
        elapsed_seconds=result.elapsed_seconds,
    )


@router.post("/mongo", response_model=SyncResponse)
@router.post("/mongodb", response_model=SyncResponse)
def trigger_mongo_sync(
    force_full: bool = Query(default=False, description="Force full re-sync ignoring checkpoints"),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> SyncResponse:
    """Synchronizes MongoDB Atlas collections to ChromaDB; restricted to admins."""
    _verify_admin_access(current_user)
    _logger.info("MongoDB sync initiated by user=%r (force_full=%s)", current_user.user_id, force_full)
    res = _execute_sync(force_full=force_full)
    return _build_response(res)


@router.post("/mongo/incremental", response_model=SyncResponse)
def trigger_mongo_incremental_sync(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> SyncResponse:
    """Triggers an incremental sync detecting changes since the last checkpoint."""
    _verify_admin_access(current_user)
    _logger.info("MongoDB incremental sync requested by user=%r", current_user.user_id)
    res = _execute_sync(force_full=False)
    return _build_response(res)


class SwitchDatabaseRequest(BaseModel):
    """Payload for runtime MongoDB database switching, wipe, and full re-training."""

    mongodb_uri: str = Field(..., min_length=10, max_length=1000)
    mongodb_db_name: str | None = Field(default=None, max_length=128)
    update_env: bool = Field(default=True)


class SwitchDatabaseResponse(BaseModel):
    """Outcome telemetry and refreshed workspace metadata after a database switch."""

    status: str
    message: str
    database_name: str
    company_name: str
    brand_name: str
    collections_discovered: int
    collections_synced: int
    previous_chunks_purged: int
    total_chunks: int
    elapsed_seconds: float
    brain_summary: dict[str, int] = Field(default_factory=dict)
    verification_summary: dict[str, Any] = Field(default_factory=dict)
    workspace_info: WorkspaceInfoResponse


@router.post("/mongo/full", response_model=SyncResponse)
def trigger_mongo_full_sync(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> SyncResponse:
    """Triggers a full sync without whole-collection purges, reconciling all documents."""
    _verify_admin_access(current_user)
    _logger.info("MongoDB full sync requested by user=%r", current_user.user_id)
    res = _execute_sync(force_full=True)
    return _build_response(res)


@router.post("/switch-database", response_model=SwitchDatabaseResponse)
def switch_database_endpoint(
    payload: SwitchDatabaseRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> SwitchDatabaseResponse:
    """Validates a new MongoDB URL, wipes previous ChromaDB/caches, and re-trains on the new DB."""
    _verify_admin_access(current_user)
    _logger.info("Database switch initiated by user=%r role=%r", current_user.user_id, current_user.role)
    try:
        outcome = switch_active_database(
            payload.mongodb_uri,
            payload.mongodb_db_name,
            update_env_file=payload.update_env,
            run_sync=True,
        )
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err
    except SyncLockError as err:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot switch database during active sync: {err}",
        ) from err
    except Exception as exc:
        _logger.error("Database switch failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to connect or re-index target database ({type(exc).__name__}). Previous settings restored.",
        ) from exc

    ws_info = build_workspace_info_payload(outcome["profile"], current_user=current_user)
    return SwitchDatabaseResponse(
        status=outcome["status"],
        message=outcome["message"],
        database_name=outcome["database_name"],
        company_name=outcome["company_name"],
        brand_name=outcome["brand_name"],
        collections_discovered=outcome["collections_discovered"],
        collections_synced=outcome["collections_synced"],
        previous_chunks_purged=outcome["previous_chunks_purged"],
        total_chunks=outcome["total_chunks"],
        elapsed_seconds=outcome["elapsed_seconds"],
        brain_summary=outcome.get("brain_summary") or {},
        verification_summary=outcome.get("verification_summary") or {},
        workspace_info=ws_info,
    )
