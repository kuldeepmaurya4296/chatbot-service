"""Health, liveness, readiness, and secret-free deep diagnostic endpoints."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.config import settings
from app.models.schemas import HealthResponse
from app.rag.llm import get_active_llm_provider

router = APIRouter(tags=["Health"])


def _probe_mongodb() -> dict[str, Any]:
    """Probes MongoDB Atlas reachability and critical collection presence without leaking URIs."""
    from app.rag.entity_lookup import _MONGO_CIRCUIT_OPEN_UNTIL, _get_read_db  # noqa: PLC0415

    circuit_open = time.monotonic() < _MONGO_CIRCUIT_OPEN_UNTIL
    if not settings.mongodb_uri:
        return {"status": "unconfigured", "circuit_open": circuit_open, "critical_collections": {}}
    if circuit_open:
        return {"status": "degraded", "circuit_open": True, "critical_collections": {}}
    db = _get_read_db()
    if db is None:
        return {"status": "unavailable", "circuit_open": True, "critical_collections": {}}
    try:
        db.command("ping")
        cols = set(db.list_collection_names())
        critical = {c: (c in cols) for c in ("users", "tasks", "invoices", "kpidefinitions")}
        return {
            "status": "ok" if all(critical.values()) else "degraded",
            "circuit_open": False,
            "critical_collections": critical,
        }
    except Exception as exc:
        return {"status": "unavailable", "circuit_open": circuit_open, "error": type(exc).__name__}


def _probe_chromadb() -> dict[str, Any]:
    """Probes local ChromaDB persistence store and active collection chunk count."""
    import chromadb  # noqa: PLC0415
    from app.rag.retriever import get_collection_name  # noqa: PLC0415

    try:
        client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        col = client.get_collection(name=get_collection_name(settings.chunking_mode))
        return {"status": "ok", "chunk_count": int(col.count())}
    except Exception as exc:
        return {"status": "degraded", "error": type(exc).__name__}


def _probe_sync_status() -> dict[str, Any]:
    """Reads sync checkpoint timestamps cleanly without modifying checkpoint state."""
    from app.rag.sync_state import CheckpointManager  # noqa: PLC0415

    try:
        mgr = CheckpointManager()
        ckpts = mgr.load()
        latest = max((c.last_sync_timestamp for c in ckpts.values() if c.last_sync_timestamp), default=None)
        return {"collections_tracked": len(ckpts), "last_sync_timestamp": latest}
    except Exception as exc:
        return {"collections_tracked": 0, "error": type(exc).__name__}


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Returns fast liveness/health summary compatible with existing probes."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        orchestrator=settings.orchestrator,
        llm_provider=get_active_llm_provider(),
        require_tenant_isolation=bool(getattr(settings, "require_tenant_isolation", False)),
    )


@router.get("/health/live")
def get_liveness() -> dict[str, str]:
    """Lightweight Kubernetes/load-balancer liveness probe."""
    return {"status": "alive", "timestamp": datetime.now(timezone.utc).isoformat()}


@router.get("/health/deep")
@router.get("/health/ready")
def get_deep_health() -> JSONResponse:
    """Checks MongoDB, ChromaDB, LLM readiness, sync lag, and circuit breakers without exposing secrets."""
    mongo = _probe_mongodb()
    chroma = _probe_chromadb()
    sync = _probe_sync_status()
    active_llm = get_active_llm_provider()
    llm_ready = active_llm != "mock" or settings.llm_provider.lower() == "mock"

    dep_statuses = [mongo["status"], chroma["status"]]
    if all(s == "ok" for s in dep_statuses) and llm_ready:
        overall = "ok"
    elif "unavailable" in dep_statuses and settings.app_env.lower() == "production":
        overall = "unhealthy"
    else:
        overall = "degraded"

    code = 503 if overall == "unhealthy" else 200
    payload = {
        "status": overall,
        "version": "1.0.0",
        "orchestrator": settings.orchestrator,
        "dependencies": {
            "mongodb": mongo,
            "chromadb": chroma,
            "llm": {"configured_provider": settings.llm_provider, "active_provider": active_llm, "ready": llm_ready},
            "sync": sync,
        },
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    return JSONResponse(status_code=code, content=payload)
