"""Authenticated server-side paginated resource REST endpoints (ChatGPT-style batching of 20)."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.auth.jwt import get_current_user
from app.middleware.rate_limit import rate_limit_guard
from app.models.entities import PaginatedResourceResponse
from app.models.schemas import AuthenticatedUser
from app.rag.entity_lookup import _get_read_db
from app.rag.entity_pagination import DEFAULT_PAGE_SIZE, MAX_BATCH_SIZE, query_paginated_collection

router = APIRouter(prefix="/api", tags=["Resources"], dependencies=[Depends(rate_limit_guard)])


def _run_paginated_resource_query(
    *,
    resource: str,
    page: int,
    limit: int,
    q: str | None,
    status_filter: str | None,
    plan: str | None,
    marketplace: str | None,
    department: str | None,
    priority: str | None,
    sort_by: str | None,
    sort_dir: Literal["asc", "desc"],
    current_user: AuthenticatedUser,
) -> PaginatedResourceResponse:
    """Executes RBAC- and tenant-isolated DB-level pagination for an approved resource."""
    db = _get_read_db()
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database read client is temporarily unavailable.",
        )
    try:
        return query_paginated_collection(
            db,
            resource=resource,
            role=current_user.role,
            page=page,
            limit=limit,
            search_filter=q,
            status_filter=status_filter,
            plan_filter=plan,
            marketplace_filter=marketplace,
            department_filter=department,
            priority_filter=priority,
            sort_by=sort_by,
            sort_dir=sort_dir,
            client_id=current_user.client_id,
            company_id=current_user.company_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/resource", response_model=PaginatedResourceResponse)
def get_paginated_resource(
    resource: str = Query(default="clients", min_length=1, max_length=80, description="Resource or collection name"),
    page: int = Query(default=1, ge=1, le=10000),
    limit: int = Query(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_BATCH_SIZE),
    q: str | None = Query(default=None, max_length=120, description="Search keyword filter"),
    status_filter: str | None = Query(default=None, alias="status", max_length=64),
    plan: str | None = Query(default=None, max_length=64),
    marketplace: str | None = Query(default=None, max_length=64),
    department: str | None = Query(default=None, max_length=64),
    priority: str | None = Query(default=None, max_length=64),
    sort_by: str | None = Query(default=None, max_length=64),
    sort_dir: Literal["asc", "desc"] = Query(default="desc"),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> PaginatedResourceResponse:
    """Fetches a DB-paginated batch of records (default 20 per page) with filtering and sorting."""
    return _run_paginated_resource_query(
        resource=resource,
        page=page,
        limit=limit,
        q=q,
        status_filter=status_filter,
        plan=plan,
        marketplace=marketplace,
        department=department,
        priority=priority,
        sort_by=sort_by,
        sort_dir=sort_dir,
        current_user=current_user,
    )


@router.get("/resource/{resource_name}", response_model=PaginatedResourceResponse)
def get_paginated_named_resource(
    resource_name: str,
    page: int = Query(default=1, ge=1, le=10000),
    limit: int = Query(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_BATCH_SIZE),
    q: str | None = Query(default=None, max_length=120, description="Search keyword filter"),
    status_filter: str | None = Query(default=None, alias="status", max_length=64),
    plan: str | None = Query(default=None, max_length=64),
    marketplace: str | None = Query(default=None, max_length=64),
    department: str | None = Query(default=None, max_length=64),
    priority: str | None = Query(default=None, max_length=64),
    sort_by: str | None = Query(default=None, max_length=64),
    sort_dir: Literal["asc", "desc"] = Query(default="desc"),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> PaginatedResourceResponse:
    """RESTful path alias for GET /api/resource?resource=<name>."""
    return _run_paginated_resource_query(
        resource=resource_name,
        page=page,
        limit=limit,
        q=q,
        status_filter=status_filter,
        plan=plan,
        marketplace=marketplace,
        department=department,
        priority=priority,
        sort_by=sort_by,
        sort_dir=sort_dir,
        current_user=current_user,
    )
