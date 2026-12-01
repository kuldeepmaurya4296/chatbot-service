"""Safe workspace branding and runtime database capability discovery endpoint."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.auth.jwt import decode_jwt_token
from app.config import settings
from app.models.schemas import AuthenticatedUser
from app.rag.db_profile import DbProfile, get_db_profile
from app.rag.ingest import _get_collection

router = APIRouter(prefix="/workspace", tags=["Workspace"])
_opt_security = HTTPBearer(auto_error=False)


class WorkspaceInfoResponse(BaseModel):
    """Non-sensitive workspace metadata powering dynamic frontend branding and Entity Explorer."""

    database_name: str
    company_name: str
    brand_name: str
    monogram: str
    tagline: str
    support_email: str = ""
    support_phone: str = ""
    headquarters: str = ""
    email_domain: str = "company.internal"
    indexed_chunks: int = 0
    counts: dict[str, int] = Field(default_factory=dict)
    departments: list[dict[str, str]] = Field(default_factory=list)
    support_contacts: list[dict[str, str]] = Field(default_factory=list)
    quick_entities: list[dict[str, str]] = Field(default_factory=list)
    directory_resources: list[dict[str, str]] = Field(default_factory=list)
    suggested_searches: list[dict[str, Any]] = Field(default_factory=list)
    starter_prompts: list[dict[str, Any]] = Field(default_factory=list)
    role_personas: dict[str, dict[str, str]] = Field(default_factory=dict)
    is_live_loaded: bool = False


def _optional_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_opt_security),
) -> AuthenticatedUser | None:
    """Extracts authenticated user if a valid Bearer JWT is supplied, otherwise returns None."""
    if creds is None or not creds.credentials:
        return None
    try:
        return decode_jwt_token(creds.credentials)
    except HTTPException:
        return None


def _filter_by_role(items: tuple[dict[str, Any], ...], role: str) -> list[dict[str, Any]]:
    """Filters prompt/search hints against the caller's role."""
    role_low = role.lower()
    out: list[dict[str, Any]] = []
    for item in items:
        allowed = item.get("allowedRoles") or ["*"]
        if "*" in allowed or role_low in ("super-admin", "founder") or role_low in allowed:
            out.append(dict(item))
    return out


def build_workspace_info_payload(
    prof: DbProfile | None = None,
    *,
    current_user: AuthenticatedUser | None = None,
) -> WorkspaceInfoResponse:
    """Serializes active DbProfile and ChromaDB count with role-aware filtering."""
    active_prof = prof or get_db_profile()
    indexed_chunks = 0
    try:
        indexed_chunks = int(_get_collection().count())
    except Exception:
        indexed_chunks = 0

    is_dev = settings.app_env.lower().strip() == "development"
    is_staff = current_user is not None and current_user.role.lower() != "client"
    active_role = current_user.role.lower() if current_user is not None else "none"
    show_internal = is_staff or (is_dev and current_user is None)

    return WorkspaceInfoResponse(
        database_name=active_prof.db_name if show_internal else "",
        company_name=active_prof.company_name,
        brand_name=active_prof.brand_name,
        monogram=active_prof.monogram,
        tagline=active_prof.tagline,
        support_email=active_prof.support_email,
        support_phone=active_prof.support_phone,
        headquarters=active_prof.headquarters,
        email_domain=active_prof.email_domain if show_internal else "company.internal",
        indexed_chunks=indexed_chunks if show_internal else 0,
        counts=dict(active_prof.counts) if show_internal else {},
        departments=list(active_prof.departments) if show_internal else [],
        support_contacts=list(active_prof.support_contacts) if show_internal else [],
        quick_entities=list(active_prof.quick_entities) if show_internal else [],
        directory_resources=list(active_prof.directory_resources) if show_internal else [],
        suggested_searches=_filter_by_role(active_prof.suggested_searches, active_role) if show_internal else [],
        starter_prompts=_filter_by_role(active_prof.starter_prompts, active_role if current_user else "none"),
        role_personas={k: dict(v) for k, v in active_prof.role_personas.items()} if (is_dev or (current_user and current_user.role in ("super-admin", "founder"))) else {},
        is_live_loaded=active_prof.is_live_loaded,
    )


@router.get("/info", response_model=WorkspaceInfoResponse)
def get_workspace_info(
    current_user: AuthenticatedUser | None = Depends(_optional_user),
) -> WorkspaceInfoResponse:
    """Returns dynamic company branding and role-filtered DB capabilities."""
    return build_workspace_info_payload(current_user=current_user)
