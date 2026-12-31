"""Historical time-series trend analytics across invoices, KPI records, score snapshots, and subscriptions."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any  # Dynamic BSON documents

from pymongo.database import Database

from app.config import settings
from app.rag.analytics_engine import (
    AnalyticsResult,
    _as_utc_dt,
    _can_read,
    _deduplicate_by_id,
    _fetch_scoped,
    _is_credit_note_or_adjustment,
)
from app.rag.entity_lookup import _get_read_db
from app.rag.fiscal_calendar import normalize_currency_amount, parse_fiscal_date_range, quantize_inr, to_decimal

_ZERO = Decimal("0.00")


def _month_key(dt: datetime) -> str:
    """Formats a UTC datetime into canonical YYYY-MM month key in IST (+05:30)."""
    from app.rag.fiscal_calendar import IST  # noqa: PLC0415

    return dt.astimezone(IST).strftime("%Y-%m")


def _compute_trend_direction(series: list[Decimal]) -> tuple[str, str]:
    """Determines trend direction and overall percentage delta from chronological values."""
    if len(series) < 2:
        return "insufficient_data", "0.00"
    first, last = series[0], series[-1]
    if first == _ZERO:
        return ("improving" if last > _ZERO else "stable"), "0.00"
    pct = quantize_inr(((last - first) / first) * Decimal("100"))
    if pct > Decimal("2.00"):
        return "improving", str(pct)
    if pct < Decimal("-2.00"):
        return "declining", str(pct)
    return "stable", str(pct)


def compute_historical_trend(
    db: Database[dict[str, Any]] | None = None,
    *,
    role: str,
    metric_domain: str = "kpi",
    client_id: str | None = None,
    company_id: str | None = None,
    period: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> AnalyticsResult:
    """Computes chronological monthly trend series for revenue or KPI performance."""
    active_db = db if db is not None else _get_read_db()
    if active_db is None:
        return AnalyticsResult(metric_family="historical_trend", completeness_status="unavailable")
    if getattr(settings, "require_tenant_isolation", False) and not company_id:
        return AnalyticsResult(metric_family="historical_trend", authorized=False, warnings=["Missing required company_id."])

    fp = parse_fiscal_date_range(period, start_date, end_date)
    domain = metric_domain.strip().lower()
    if domain in ("revenue", "invoices", "finance"):
        return _revenue_trend(active_db, role=role, client_id=client_id, company_id=company_id, fp=fp)
    return _kpi_trend(active_db, role=role, client_id=client_id, company_id=company_id, fp=fp)


def _revenue_trend(
    db: Database[dict[str, Any]],
    *,
    role: str,
    client_id: str | None,
    company_id: str | None,
    fp: Any,
) -> AnalyticsResult:
    """Aggregates monthly Paid invoice INR totals and Period-over-Period deltas."""
    if not _can_read("invoices", role):
        return AnalyticsResult(metric_family="historical_revenue_trend", authorized=False, source_collections=["invoices"], warnings=["Role lacks invoices permission."], completeness_status="denied")
    raw_invs, truncated = _fetch_scoped(db, "invoices", {}, role, client_id, company_id)
    invs, dup_id_cnt = _deduplicate_by_id(raw_invs)
    buckets: dict[str, Decimal] = {}
    counts: dict[str, int] = {}
    seen_nums: dict[str, str] = {}
    dup_nums: set[str] = set()
    neg_cnt = 0
    for inv in invs:
        dt = _as_utc_dt(inv.get("date")) or _as_utc_dt(inv.get("createdAt"))
        if dt is None or (fp is not None and not (fp.start_utc <= dt <= fp.end_utc)):
            continue
        inv_num = str(inv.get("invoiceNumber") or "").strip()
        inv_oid = str(inv.get("_id") or "")
        if inv_num:
            prev = seen_nums.get(inv_num.upper())
            if prev is not None and prev != inv_oid:
                dup_nums.add(inv_num)
            seen_nums[inv_num.upper()] = inv_oid

        amt = normalize_currency_amount(inv.get("amount", 0), "amount").inr_amount
        is_credit = _is_credit_note_or_adjustment(inv)
        if str(inv.get("status") or "").lower() != "paid" and not is_credit:
            continue
        if amt < _ZERO and not is_credit:
            neg_cnt += 1
            continue
        mk = _month_key(dt)
        delta = (-abs(amt) if amt > _ZERO else amt) if is_credit else amt
        buckets[mk] = buckets.get(mk, _ZERO) + delta
        counts[mk] = counts.get(mk, 0) + 1

    ordered = sorted(buckets.keys())
    series_map = {m: quantize_inr(buckets[m]) for m in ordered}
    series = [series_map[m] for m in ordered]
    direction, overall_pct = _compute_trend_direction(series)
    rows: list[dict[str, Any]] = []
    for idx, m in enumerate(ordered):
        prev = series[idx - 1] if idx > 0 else None
        mom = quantize_inr(((series[idx] - prev) / prev) * Decimal("100")) if (prev and prev > _ZERO) else None
        prior_yr_m = f"{int(m[:4]) - 1}{m[4:]}" if len(m) == 7 and m[:4].isdigit() else ""
        prior_yr_v = series_map.get(prior_yr_m)
        yoy = quantize_inr(((series[idx] - prior_yr_v) / prior_yr_v) * Decimal("100")) if (prior_yr_v and prior_yr_v > _ZERO) else None
        rows.append({
            "month": m,
            "revenue_inr": str(series[idx]),
            "invoice_count": counts[m],
            "mom_change_percent": str(mom) if mom is not None else "N/A",
            "yoy_change_percent": str(yoy) if yoy is not None else "N/A",
        })

    warnings: list[str] = []
    if truncated:
        warnings.append("Dataset hit scan limit.")
    if dup_id_cnt:
        warnings.append(f"Deduplicated {dup_id_cnt} duplicate invoice _id record(s).")
    if dup_nums:
        warnings.append(f"Duplicate invoiceNumber detected: {', '.join(sorted(dup_nums))}.")
    if neg_cnt:
        warnings.append(f"Excluded {neg_cnt} negative non-credit-note invoice(s) from trend.")
    if not rows:
        warnings.append("No historical paid invoices found for window.")

    dr_meta = (
        {"label": fp.label, "start_utc": fp.start_utc.isoformat(), "end_utc": fp.end_utc.isoformat(), "fiscal_year": fp.fiscal_year}
        if fp
        else {"label": "All Historical Months"}
    )
    return AnalyticsResult(
        metric_family="historical_revenue_trend",
        currency="INR",
        unit="INR",
        calculation_basis="Monthly _id-deduplicated Paid invoice Decimal sums bucketed in IST with MoM and YoY percentage changes.",
        date_range=dr_meta,
        source_collections=["invoices"],
        summary={"months_covered": len(rows), "trend_direction": direction, "overall_change_percent": overall_pct, "latest_revenue_inr": str(series[-1]) if series else "0.00"},
        breakdowns={"monthly_series": rows},
        warnings=warnings,
    )


def _kpi_trend(
    db: Database[dict[str, Any]],
    *,
    role: str,
    client_id: str | None,
    company_id: str | None,
    fp: Any,
) -> AnalyticsResult:
    """Aggregates monthly KPI achievement and score snapshot averages chronologically."""
    col = "scoresnapshots" if _can_read("scoresnapshots", role) else "kpiperformancerecords"
    if not _can_read(col, role):
        return AnalyticsResult(metric_family="historical_kpi_trend", authorized=False, source_collections=[col], warnings=["Role lacks KPI historical access."], completeness_status="denied")
    docs, truncated = _fetch_scoped(db, col, {}, role, client_id, company_id)
    buckets: dict[str, list[Decimal]] = {}
    val_field = "finalScore" if col == "scoresnapshots" else "achievementPercent"
    for doc in docs:
        dt = _as_utc_dt(doc.get("periodStart")) or _as_utc_dt(doc.get("createdAt"))
        raw_v = doc.get(val_field)
        if dt is None or raw_v is None:
            continue
        if fp is not None and not (fp.start_utc <= dt <= fp.end_utc):
            continue
        buckets.setdefault(_month_key(dt), []).append(to_decimal(raw_v))

    ordered = sorted(buckets.keys())
    series = [quantize_inr(sum(buckets[m], _ZERO) / Decimal(len(buckets[m]))) for m in ordered]
    direction, overall_pct = _compute_trend_direction(series)
    rows = [
        {"month": m, "average_score": str(series[i]), "sample_size": len(buckets[m])}
        for i, m in enumerate(ordered)
    ]
    return AnalyticsResult(
        metric_family="historical_kpi_trend",
        currency="N/A",
        unit="Percent / Score",
        calculation_basis=f"Monthly Decimal mean of {val_field} from {col} ordered chronologically in IST.",
        date_range={"label": fp.label} if fp else {"label": "All Historical Periods"},
        source_collections=[col],
        summary={"months_covered": len(rows), "trend_direction": direction, "overall_change_percent": overall_pct, "latest_score": str(series[-1]) if series else "0.00"},
        breakdowns={"monthly_series": rows},
        warnings=["Dataset hit scan limit."] if truncated else [],
    )
