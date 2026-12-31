"""Authenticated REST API endpoints for persistent conversation sessions, search, rename, pin, and export."""
from __future__ import annotations

from typing import Any, Literal  # Dynamic session summary payloads

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

from app.auth.jwt import get_current_user
from app.middleware.rate_limit import rate_limit_guard
from app.models.schemas import AuthenticatedUser
from app.rag.reporting import render_payload
from app.rag.session_manager import session_manager

router = APIRouter(prefix="/sessions", tags=["Sessions"], dependencies=[Depends(rate_limit_guard)])


class SessionCreateRequest(BaseModel):
    """Payload for explicitly initializing a new conversation session."""

    title: str | None = Field(default=None, max_length=120)


class SessionPatchRequest(BaseModel):
    """Payload for updating session title, pinned, or archived flags."""

    title: str | None = Field(default=None, max_length=120)
    pinned: bool | None = None
    archived: bool | None = None


@router.get("")
def list_sessions(
    search: str | None = Query(default=None, max_length=120),
    include_archived: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> list[dict[str, Any]]:
    """Lists authenticated user's sessions ordered by pin state, tenant, and recency."""
    return session_manager.list_user_sessions(
        current_user.user_id,
        company_id=current_user.company_id,
        search=search,
        include_archived=include_archived,
        limit=limit,
    )


@router.post("")
def create_session_endpoint(
    body: SessionCreateRequest | None = None,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    """Creates a new persistent conversation session bound strictly to authenticated user and company."""
    doc = session_manager.create_session(
        None, current_user.user_id, current_user.role, company_id=current_user.company_id
    )
    if body and body.title:
        session_manager.update_session_metadata(
            str(doc["session_id"]),
            current_user.user_id,
            company_id=current_user.company_id,
            title=body.title,
        )
    return {
        "session_id": str(doc["session_id"]),
        "title": (body.title if body and body.title else "New Conversation"),
        "role": current_user.role,
        "company_id": current_user.company_id,
        "created_at": doc.get("created_at"),
    }


@router.get("/{session_id}")
def get_session_endpoint(
    session_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    """Retrieves full session messages and EntityConversationContext verifying user and tenant ownership."""
    rec = session_manager.get_session(session_id, current_user.user_id, company_id=current_user.company_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or expired")
    meta = rec.get("metadata") or {}
    return {
        "session_id": str(rec["session_id"]),
        "title": str(meta.get("title") or "New Conversation"),
        "role": str(rec.get("role", "")),
        "company_id": rec.get("company_id"),
        "pinned": bool(meta.get("pinned", False)),
        "archived": bool(meta.get("archived", False)),
        "messages": list(rec.get("messages", [])),
        "summary": rec.get("summary"),
        "entity_context": meta.get("entity_context") or {},
        "created_at": str(rec.get("created_at", "")),
        "updated_at": str(rec.get("updated_at", "")),
    }


@router.patch("/{session_id}")
@router.post("/{session_id}/update")
def update_session_endpoint(
    session_id: str,
    body: SessionPatchRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    """Renames, pins, or archives a session after strict user and company ownership verification."""
    rec = session_manager.get_session(session_id, current_user.user_id, company_id=current_user.company_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    updated = session_manager.update_session_metadata(
        session_id,
        current_user.user_id,
        company_id=current_user.company_id,
        title=body.title,
        pinned=body.pinned,
        archived=body.archived,
    )
    meta = updated.get("metadata") or {}
    return {
        "session_id": session_id,
        "title": str(meta.get("title") or "New Conversation"),
        "company_id": updated.get("company_id"),
        "pinned": bool(meta.get("pinned", False)),
        "archived": bool(meta.get("archived", False)),
        "updated_at": str(updated.get("updated_at", "")),
    }


@router.delete("/{session_id}")
@router.post("/{session_id}/delete")
def delete_session_endpoint(
    session_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, bool]:
    """Deletes a conversation session strictly owned by authenticated user and company."""
    deleted = session_manager.clear_session(session_id, current_user.user_id, company_id=current_user.company_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    return {"deleted": True}


@router.post("/{session_id}/export")
def export_session_endpoint(
    session_id: str,
    fmt: Literal["csv", "json", "xlsx", "pdf"] = Query(default="json"),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Response:
    """Exports an authenticated user's session transcript cleanly enforcing company and user isolation."""
    rec = session_manager.get_session(session_id, current_user.user_id, company_id=current_user.company_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    rows = [
        {"timestamp": m.get("timestamp", ""), "role": m.get("role", ""), "content": m.get("content", "")}
        for m in (rec.get("messages") or [])
    ]
    payload, mime, fname = render_payload(
        f"Chat Transcript ({session_id})",
        fmt,
        rows,
        meta={"session_id": session_id, "role": current_user.role},
        filename_stem=f"session_{session_id[:16]}",
    )
    return Response(content=payload, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{fname}"'})
