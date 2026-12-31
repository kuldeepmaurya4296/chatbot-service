"""Multi-format ERP report exporters (CSV, JSON, stdlib XLSX/PDF) and tenant-isolated background jobs."""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import threading
import uuid
import zipfile
from collections.abc import Generator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal  # Dynamic report rows and job payloads
from xml.sax.saxutils import escape as xml_escape

from pymongo.collection import Collection
from pymongo.database import Database

from app.config import settings
from app.rag.analytics_engine import (
    AnalyticsResult,
    compute_invoice_analytics,
    compute_kpi_analytics,
    select_scoped_invoices,
)
from app.rag.entity_lookup import _get_read_db
from app.rag.entity_pagination import _sanitize_record, build_tenant_mongo_filter
from app.rag.mongo_catalog import APPROVED_COLLECTIONS
from app.rag.retriever import ROLE_ACCESS

_logger = logging.getLogger("chatbot.rag.reporting")
DEFAULT_RETENTION_HOURS: int = 24
MAX_SYNC_REPORT_ROWS: int = 5000

ReportFormat = Literal["csv", "json", "xlsx", "pdf"]
ReportKind = Literal["pending_invoices", "plan_clients", "department_kpis", "fy_revenue"]


def _resolve_export_dir() -> Path:
    """Returns export storage directory respecting env var or settings.export_storage_dir in staging/tests."""
    override = os.environ.get("EXPORT_STORAGE_DIR", "").strip() or getattr(settings, "export_storage_dir", "").strip()
    return Path(override) if override else Path("data/exports")


def _pdf_escape(text: str) -> str:
    """Escapes ASCII parentheses and backslashes for PDF 1.4 literal text streams."""
    clean = text.encode("latin-1", "replace").decode("latin-1")
    return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def render_rows_csv(rows: list[dict[str, Any]], columns: list[str] | None = None) -> bytes:
    """Renders tabular records as UTF-8 BOM CSV with deterministic column ordering."""
    cols = columns or (list(dict.fromkeys(k for r in rows for k in r.keys())) if rows else ["status"])
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        flat = {c: (json.dumps(row[c], default=str) if isinstance(row.get(c), (dict, list)) else row.get(c, "")) for c in cols}
        writer.writerow(flat)
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def _excel_col_name(idx_zero: int) -> str:
    """Converts zero-based column index into OOXML spreadsheet letters (A..ZZ)."""
    name = ""
    n = idx_zero + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        name = chr(65 + rem) + name
    return name


def render_rows_xlsx(
    title: str,
    rows: list[dict[str, Any]],
    summary: dict[str, Any] | None = None,
    columns: list[str] | None = None,
) -> bytes:
    """Generates a standard OOXML .xlsx workbook using Python stdlib zipfile without extra deps."""
    cols = columns or (list(dict.fromkeys(k for r in rows for k in r.keys())) if rows else ["info"])
    sheet_rows: list[list[str]] = [[title]]
    if summary:
        sheet_rows.append([f"{k}: {v}" for k, v in list(summary.items())[:8]])
    sheet_rows.append(cols)
    for r in rows:
        sheet_rows.append([str(r.get(c, "")) for c in cols])

    xml_lines = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>', '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>']
    for r_idx, row_vals in enumerate(sheet_rows, start=1):
        cells = "".join(
            f'<c r="{_excel_col_name(c_idx)}{r_idx}" t="inlineStr"><is><t>{xml_escape(str(val)[:30000])}</t></is></c>'
            for c_idx, val in enumerate(row_vals)
        )
        xml_lines.append(f'<row r="{r_idx}">{cells}</row>')
    xml_lines.append("</sheetData></worksheet>")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>')
        zf.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        zf.writestr("xl/workbook.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/package/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="ERP Report" sheetId="1" r:id="rId1"/></sheets></workbook>')
        zf.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        zf.writestr("xl/worksheets/sheet1.xml", "".join(xml_lines))
    return buf.getvalue()


def render_rows_pdf(
    title: str,
    rows: list[dict[str, Any]],
    summary: dict[str, Any] | None = None,
) -> bytes:
    """Generates a valid paginated PDF 1.4 tabular report using Python stdlib only."""
    lines: list[str] = [title, f"Generated UTC: {datetime.now(timezone.utc).isoformat()}", "-" * 72]
    if summary:
        for k, v in summary.items():
            lines.append(f"{k}: {v}")
        lines.append("-" * 72)
    for idx, row in enumerate(rows[:300], start=1):
        compact = " | ".join(f"{k}={v}" for k, v in list(row.items())[:6])
        lines.append(f"{idx}. {compact[:105]}")
    if len(rows) > 300:
        lines.append(f"... ({len(rows) - 300} additional rows omitted from PDF preview; use CSV/XLSX for full extract)")

    lines_per_page = 48
    pages_lines = [lines[i : i + lines_per_page] for i in range(0, max(1, len(lines)), lines_per_page)]
    objects: list[bytes] = [b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"]
    page_ids: list[int] = []
    font_obj_num = 3
    next_num = 4
    content_objs: list[bytes] = []
    page_objs: list[bytes] = []

    for p_lines in pages_lines:
        stream_cmds = ["BT /F1 9 Tf 40 800 Td 13 TL"]
        for ln in p_lines:
            stream_cmds.append(f"({_pdf_escape(ln)}) Tj T*")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")
        page_num, cont_num = next_num, next_num + 1
        next_num += 2
        page_ids.append(page_num)
        page_objs.append(f"{page_num} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 {font_obj_num} 0 R >> >> /Contents {cont_num} 0 R >> endobj\n".encode("latin-1"))
        content_objs.append(f"{cont_num} 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("latin-1") + stream_bytes + b"\nendstream endobj\n")

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >> endobj\n".encode("latin-1"))
    objects.append(b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
    for p_obj, c_obj in zip(page_objs, content_objs):
        objects.extend([p_obj, c_obj])

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
    return bytes(out)


def render_payload(
    title: str,
    fmt: str,
    rows: list[dict[str, Any]],
    *,
    meta: dict[str, Any] | None = None,
    filename_stem: str = "erp_report",
) -> tuple[bytes, str, str]:
    """Serializes tabular report into csv, json, xlsx, or pdf with HTTP content metadata."""
    f_norm = fmt.strip().lower()
    if f_norm == "csv":
        return render_rows_csv(rows), "text/csv; charset=utf-8", f"{filename_stem}.csv"
    if f_norm == "xlsx":
        return (
            render_rows_xlsx(title, rows, summary=meta),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            f"{filename_stem}.xlsx",
        )
    if f_norm == "pdf":
        return render_rows_pdf(title, rows, summary=meta), "application/pdf", f"{filename_stem}.pdf"
    payload = {"title": title, "generated_at": datetime.now(timezone.utc).isoformat(), **(meta or {}), "row_count": len(rows), "records": rows}
    return json.dumps(payload, indent=2, default=str, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", f"{filename_stem}.json"


def _ensure_report_access(col: str, role: str, company_id: str | None) -> None:
    """Validates collection RBAC access and mandatory tenant identity for report exports."""
    if getattr(settings, "require_tenant_isolation", False) and not company_id:
        raise PermissionError("Verified company_id claim is required for tenant exports.")
    spec = APPROVED_COLLECTIONS.get(col)
    if spec is None or spec.access_level not in ROLE_ACCESS.get(role.lower(), []):
        raise PermissionError(f"Role {role!r} is forbidden from exporting {col!r}.")


def _select_report_rows_and_meta(
    report_type: ReportKind,
    active_db: Database[dict[str, Any]],
    *,
    role: str,
    client_id: str | None,
    company_id: str | None,
    period: str | None,
    plan: str | None,
    department: str | None,
    max_records: int,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Collects summary metadata and identically filtered rows reusing core analytics filters."""
    if report_type in ("pending_invoices", "fy_revenue"):
        _ensure_report_access("invoices", role, company_id)
        status_arg = "outstanding" if report_type == "pending_invoices" else None
        res: AnalyticsResult = compute_invoice_analytics(
            active_db, role=role, client_id=client_id, company_id=company_id,
            period=period, status_filter=status_arg, department=department,
        )
        matched_invs, _ = select_scoped_invoices(
            active_db, role=role, client_id=client_id, company_id=company_id,
            period=period, status_filter=status_arg, department=department, limit=max_records,
        )
        rows = [_sanitize_record(d) for d in matched_invs[:max_records]]
        meta = {"summary": res.summary, "date_range": res.date_range, "warnings": res.warnings, "source_collections": res.source_collections}
        title = f"Pending Invoices Report ({period or 'All'})" if report_type == "pending_invoices" else f"Revenue Report ({period or 'All'})"
        return title, rows, meta

    if report_type == "plan_clients":
        _ensure_report_access("clientaccounts", role, company_id)
        base: dict[str, Any] = {"isDeleted": {"$ne": True}}
        if plan:
            base["plan"] = {"$regex": re.escape(plan), "$options": "i"}
        filt = build_tenant_mongo_filter(base, role=role, client_id=client_id, company_id=company_id, collection_name="clientaccounts")
        if filt is None:
            raise PermissionError("Missing required tenant or client scope for client report.")
        raw_accs = list(active_db["clientaccounts"].find(filt).limit(max_records))
        if department:
            dept_q = build_tenant_mongo_filter({"isDeleted": {"$ne": True}}, role=role, client_id=client_id, company_id=company_id, collection_name="departments")
            if dept_q is not None:
                depts = {str(d.get("_id")): str(d.get("name") or "") for d in active_db["departments"].find(dept_q).limit(200)}
                raw_accs = [a for a in raw_accs if department.strip().lower() in str(a.get("department") or depts.get(str(a.get("departmentId") or ""), "")).lower()]
        rows = [_sanitize_record(d) for d in raw_accs]
        return f"Clients Mapped to Plan: {plan or 'All'}", rows, {"plan": plan or "All", "department": department}

    _ensure_report_access("kpiperformancerecords", role, company_id)
    kpi_res = compute_kpi_analytics(active_db, role=role, client_id=client_id, company_id=company_id, period=period, department=department)
    if not kpi_res.authorized:
        raise PermissionError("Role lacks access to department KPI records.")
    rows = kpi_res.breakdowns.get("kpi_records", [])[:max_records]
    return f"Department KPI Scorecard ({department or 'All'})", rows, {"summary": kpi_res.summary, "warnings": kpi_res.warnings}


def preflight_report_access(
    report_type: ReportKind,
    *,
    role: str,
    client_id: str | None,
    company_id: str | None,
) -> None:
    """Validates RBAC and tenant isolation strictly before starting streaming exports."""
    col_req = "invoices" if report_type in ("pending_invoices", "fy_revenue") else ("clientaccounts" if report_type == "plan_clients" else "kpiperformancerecords")
    _ensure_report_access(col_req, role, company_id)
    if role.lower() == "client" and not client_id:
        raise PermissionError("Client report access requires verified client_id.")
    if build_tenant_mongo_filter({}, role=role, client_id=client_id, company_id=company_id, collection_name=col_req) is None:
        raise PermissionError(f"Missing required tenant or client scope for {col_req}.")


def iter_filtered_report_csv_chunks(
    report_type: ReportKind,
    *,
    role: str,
    client_id: str | None = None,
    company_id: str | None = None,
    period: str | None = None,
    plan: str | None = None,
    department: str | None = None,
    max_records: int = 50000,
    batch_size: int = 200,
    db: Database[dict[str, Any]] | None = None,
) -> Generator[bytes, None, None]:
    """Streams UTF-8 BOM CSV chunks in fixed batches instead of buffering huge exports in RAM."""
    preflight_report_access(report_type, role=role, client_id=client_id, company_id=company_id)
    active_db = db if db is not None else _get_read_db()
    if active_db is None:
        raise RuntimeError("Database unavailable for streaming export.")
    _, rows, _ = _select_report_rows_and_meta(
        report_type, active_db, role=role, client_id=client_id, company_id=company_id,
        period=period, plan=plan, department=department, max_records=max_records,
    )
    cols = list(dict.fromkeys(k for r in rows for k in r.keys())) if rows else ["status"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    yield ("\ufeff" + buf.getvalue()).encode("utf-8")
    for idx in range(0, len(rows), batch_size):
        chunk_buf = io.StringIO()
        chunk_writer = csv.DictWriter(chunk_buf, fieldnames=cols, extrasaction="ignore")
        for row in rows[idx : idx + batch_size]:
            flat = {c: (json.dumps(row[c], default=str) if isinstance(row.get(c), (dict, list)) else row.get(c, "")) for c in cols}
            chunk_writer.writerow(flat)
        yield chunk_buf.getvalue().encode("utf-8")


def generate_filtered_report(
    report_type: ReportKind,
    *,
    role: str,
    fmt: str = "csv",
    client_id: str | None = None,
    company_id: str | None = None,
    period: str | None = None,
    plan: str | None = None,
    department: str | None = None,
    max_records: int = MAX_SYNC_REPORT_ROWS,
    db: Database[dict[str, Any]] | None = None,
) -> tuple[bytes, str, str, int]:
    """Builds filtered multi-entity ERP reports enforcing RBAC, tenant isolation, and Decimal analytics."""
    preflight_report_access(report_type, role=role, client_id=client_id, company_id=company_id)
    active_db = db if db is not None else _get_read_db()
    if active_db is None:
        raise RuntimeError("Database unavailable for report generation.")
    title, rows, meta = _select_report_rows_and_meta(
        report_type, active_db, role=role, client_id=client_id, company_id=company_id,
        period=period, plan=plan, department=department, max_records=max_records,
    )
    data, mime, fname = render_payload(title, fmt, rows, meta=meta, filename_stem=report_type)
    return data, mime, fname, len(rows)


@dataclass
class ExportJobRecord:
    """Tracks lifecycle, tenant owner, file path, and retention expiry for background exports."""

    job_id: str
    owner_user_id: str
    role: str
    company_id: str | None
    report_type: str
    fmt: str
    status: str = "queued"
    created_at: str = ""
    expires_at: str = ""
    filename: str = ""
    media_type: str = ""
    file_path: str = ""
    row_count: int = 0
    error: str | None = None
    client_id: str | None = None
    period: str | None = None
    plan: str | None = None
    department: str | None = None


_EXPORT_MONGO_COL: Collection[dict[str, Any]] | None = None
_EXPORT_MONGO_TRIED: bool = False
_EXPORT_MONGO_TRIED_DB: str | None = None
_EXPORT_MONGO_INDEXED_DBS: set[str] = set()


def _get_export_jobs_collection() -> Collection[dict[str, Any]] | None:
    """Acquires MongoDB export_jobs collection scoped cleanly to active settings.mongodb_db_name."""
    global _EXPORT_MONGO_COL, _EXPORT_MONGO_TRIED, _EXPORT_MONGO_TRIED_DB
    target_db = settings.mongodb_db_name
    if _EXPORT_MONGO_TRIED and (_EXPORT_MONGO_TRIED_DB is None or _EXPORT_MONGO_TRIED_DB == target_db):
        return _EXPORT_MONGO_COL
    _EXPORT_MONGO_TRIED = True
    _EXPORT_MONGO_TRIED_DB = target_db
    if not settings.mongodb_uri:
        return None
    try:
        from app.rag.mongo_ingest import _connect_mongo  # noqa: PLC0415

        db = _connect_mongo()
        col = db["export_jobs"]
        if target_db not in _EXPORT_MONGO_INDEXED_DBS:
            col.create_index([("job_id", 1)], unique=True)
            col.create_index([("owner_user_id", 1), ("company_id", 1)])
            _EXPORT_MONGO_INDEXED_DBS.add(target_db)
        _EXPORT_MONGO_COL = col
        return _EXPORT_MONGO_COL
    except Exception as exc:
        _logger.debug("MongoDB export_jobs storage unavailable (%s)", type(exc).__name__)
        _EXPORT_MONGO_COL = None
        return None


def _doc_to_export_record(doc: dict[str, Any]) -> ExportJobRecord:
    """Converts a persisted MongoDB document cleanly into ExportJobRecord."""
    fields = ExportJobRecord.__dataclass_fields__.keys()
    clean = {k: doc[k] for k in fields if k in doc}
    return ExportJobRecord(**clean)


class ExportJobManager:
    """Manages tenant-isolated background export jobs with optional durable MongoDB persistence."""

    def __init__(self, col: Collection[dict[str, Any]] | None = None) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, ExportJobRecord] = {}
        self._col = col

    def _active_col(self) -> Collection[dict[str, Any]] | None:
        """Resolves injected or lazy MongoDB export_jobs collection, failing closed in production."""
        col = self._col if self._col is not None else _get_export_jobs_collection()
        if col is None and getattr(settings, "app_env", "").strip().lower() in ("production", "prod"):
            raise RuntimeError("Production MongoDB persistence unavailable for export jobs.")
        return col

    def _persist_record(self, rec: ExportJobRecord) -> None:
        """Upserts export job metadata into MongoDB when available while preserving local state."""
        payload = asdict(rec)
        with self._lock:
            self._jobs[rec.job_id] = rec
        col = self._active_col()
        if col is not None:
            col.update_one({"job_id": rec.job_id}, {"$set": payload}, upsert=True)

    def _load_record(self, job_id: str) -> ExportJobRecord | None:
        """Loads export job record from durable MongoDB collection first, then memory fallback."""
        col = self._active_col()
        if col is not None:
            doc = col.find_one({"job_id": job_id})
            if isinstance(doc, dict):
                return _doc_to_export_record(doc)
        with self._lock:
            return self._jobs.get(job_id)

    def purge_expired_exports(self, now_utc: datetime | None = None) -> int:
        """Removes expired export files from disk and marks expired job records."""
        ref = now_utc or datetime.now(timezone.utc)
        purged = 0
        col = self._active_col()
        candidates: dict[str, ExportJobRecord] = {}
        if col is not None:
            for doc in col.find({"status": {"$ne": "expired"}}):
                if isinstance(doc, dict) and doc.get("job_id"):
                    r = _doc_to_export_record(doc)
                    candidates[r.job_id] = r
        with self._lock:
            for jid, rec in self._jobs.items():
                candidates.setdefault(jid, rec)
        for job in candidates.values():
            try:
                exp = datetime.fromisoformat(job.expires_at)
            except ValueError:
                continue
            if ref >= exp and job.status != "expired":
                if job.file_path:
                    Path(job.file_path).unlink(missing_ok=True)
                job.status = "expired"
                self._persist_record(job)
                purged += 1
        return purged

    def create_job(
        self,
        *,
        user_id: str,
        role: str,
        company_id: str | None,
        client_id: str | None,
        report_type: ReportKind,
        fmt: ReportFormat,
        period: str | None = None,
        plan: str | None = None,
        department: str | None = None,
        retention_hours: int = DEFAULT_RETENTION_HOURS,
    ) -> ExportJobRecord:
        """Authorizes caller upfront, registers export job, and prepares target output path."""
        preflight_report_access(report_type, role=role, client_id=client_id, company_id=company_id)

        now = datetime.now(timezone.utc)
        job_id = f"exp_{uuid.uuid4().hex[:14]}"
        rec = ExportJobRecord(
            job_id=job_id,
            owner_user_id=user_id,
            role=role,
            company_id=company_id,
            report_type=report_type,
            fmt=fmt,
            created_at=now.isoformat(),
            expires_at=(now + timedelta(hours=max(1, retention_hours))).isoformat(),
            client_id=client_id,
            period=period,
            plan=plan,
            department=department,
        )
        self._persist_record(rec)
        return rec

    def execute_job(
        self,
        job_id: str,
        *,
        client_id: str | None = None,
        period: str | None = None,
        plan: str | None = None,
        department: str | None = None,
        db: Database[dict[str, Any]] | None = None,
    ) -> ExportJobRecord:
        """Runs export generation, streaming large CSV output directly to disk in tenant storage."""
        rec = self._load_record(job_id)
        if rec is None:
            raise KeyError(f"Unknown export job: {job_id}")
        eff_client = client_id if client_id is not None else rec.client_id
        eff_period = period if period is not None else rec.period
        eff_plan = plan if plan is not None else rec.plan
        eff_dept = department if department is not None else rec.department
        rec.status = "running"
        self._persist_record(rec)
        try:
            tenant_dir = _resolve_export_dir() / (rec.company_id or "default")
            tenant_dir.mkdir(parents=True, exist_ok=True)
            if rec.fmt.strip().lower() == "csv":
                fname = f"{rec.report_type}.csv"
                mime = "text/csv; charset=utf-8"
                out_path = tenant_dir / f"{rec.job_id}_{fname}"
                row_count = 0
                with out_path.open("wb") as fh:
                    first = True
                    for chunk in iter_filtered_report_csv_chunks(
                        rec.report_type,  # type: ignore[arg-type]
                        role=rec.role,
                        client_id=eff_client,
                        company_id=rec.company_id,
                        period=eff_period,
                        plan=eff_plan,
                        department=eff_dept,
                        max_records=50000,
                        db=db,
                    ):
                        fh.write(chunk)
                        lines_cnt = chunk.decode("utf-8", "replace").count("\n")
                        if first:
                            lines_cnt = max(0, lines_cnt - 1)
                            first = False
                        row_count += lines_cnt
                rec.row_count = row_count
            else:
                data, mime, fname, count = generate_filtered_report(
                    rec.report_type,  # type: ignore[arg-type]
                    role=rec.role,
                    fmt=rec.fmt,
                    client_id=eff_client,
                    company_id=rec.company_id,
                    period=eff_period,
                    plan=eff_plan,
                    department=eff_dept,
                    max_records=50000,
                    db=db,
                )
                out_path = tenant_dir / f"{rec.job_id}_{fname}"
                out_path.write_bytes(data)
                rec.row_count = count
            rec.filename = fname
            rec.media_type = mime
            rec.file_path = str(out_path)
            rec.status = "completed"
        except Exception as exc:
            rec.status = "failed"
            rec.error = type(exc).__name__
        self._persist_record(rec)
        return rec

    def get_authorized_job(self, job_id: str, *, user_id: str, company_id: str | None) -> ExportJobRecord | None:
        """Fetches job record strictly verifying matching owner user_id and company_id."""
        if getattr(settings, "require_tenant_isolation", False) and not company_id:
            raise PermissionError("Verified company_id claim is required for export job access.")
        rec = self._load_record(job_id)
        if rec is None:
            return None
        if rec.owner_user_id != user_id or rec.company_id != company_id:
            raise PermissionError("Forbidden: export job belongs to another user or company.")
        return rec


export_jobs = ExportJobManager()
