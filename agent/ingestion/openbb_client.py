"""OpenBB-backed SEC data access for the ingestion pipeline.

Wraps the OpenBB Platform (openbb-sec provider) for:
- ticker -> CIK resolution (replaces hardcoded ticker maps)
- filings listing with direct document URLs (replaces manual submissions parsing)
- filing document fetch (replaces manual Archives URL construction)

OpenBB's API is synchronous, so async wrappers run calls in a worker thread.
"""

import asyncio
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

import certifi

# OpenBB uses aiohttp, which relies on the default SSL context. On macOS
# framework Python that context has no CA bundle, so point it at certifi's.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

_obb = None


def _fix_openbb_session_leak() -> None:
    """Stop openbb-core leaking one aiohttp session per SEC request.

    ``amake_request``/``amake_requests`` obtain their session via
    ``kwargs.pop("session", await get_async_requests_session(**kwargs))`` —
    and Python evaluates that pop default eagerly, so a fresh session is
    created even when the caller passed one in. ``get_async_requests_session``
    does guard against this ("if a session is already provided, return it"),
    but its isinstance check is against openbb-core's own ClientSession
    subclass, while the SEC provider passes aiohttp_client_cache.CachedSession
    — the check misses, and the freshly created session is orphaned unclosed,
    spewing atexit/__del__ tracebacks at interpreter shutdown. Present through
    openbb-core 1.6.13 and upstream develop as of 2026-07.

    Widen the guard: honor any aiohttp.ClientSession. Delete this shim once
    upstream fixes the eager-default or the isinstance check.
    """
    import aiohttp
    from openbb_core.provider.utils import helpers as _obb_helpers

    _orig = _obb_helpers.get_async_requests_session

    async def _reuse_any_aiohttp_session(**kwargs):
        session = kwargs.get("session")
        if isinstance(session, aiohttp.ClientSession):
            return session
        return await _orig(**kwargs)

    _obb_helpers.get_async_requests_session = _reuse_any_aiohttp_session


def _get_obb() -> Any:
    """Lazily import the OpenBB interface (first import is slow).

    Typed ``Any`` because OpenBB attaches its routers (``regulators``,
    ``equity``, ...) dynamically at runtime, invisible to static analysis.
    """
    global _obb
    if _obb is None:
        from openbb import obb

        _obb = obb
        # Install once, before any OpenBB HTTP session can be created.
        _fix_openbb_session_leak()
    return _obb


@dataclass
class FilingRef:
    """Normalized filing metadata from OpenBB."""

    accession_number: str
    form_type: str
    filing_date: str
    report_date: str
    report_url: str
    primary_doc: str


@dataclass
class FinancialFact:
    """A single line item from a financial statement, flattened for storage."""

    statement: str  # "income" | "balance" | "cash"
    concept: str  # OpenBB field name, e.g. "total_revenue"
    value: str
    unit: str  # reported currency, e.g. "USD"
    fiscal_period: str  # e.g. "FY2025"


@dataclass
class MDASection:
    """Management's Discussion & Analysis text for a single filing."""

    accession_number: str
    form_type: str
    period_ending: str
    url: str
    content: str


# Non-numeric identity fields present on statement rows — everything else is a
# line item we want to store as a fact.
_STATEMENT_META_KEYS = {
    "symbol",
    "cik",
    "period_ending",
    "fiscal_period",
    "fiscal_year",
    "reported_currency",
    "period",
    "calendar_year",
    "calendar_period",
}


def _accession_from_url(url: str) -> Optional[str]:
    """Derive a dashed accession number from an EDGAR Archives URL.

    e.g. ``.../data/320193/000032019326000013/aapl-...htm`` -> ``0000320193-26-000013``.
    """
    match = re.search(r"/(\d{18})/", url)
    if not match:
        return None
    acc = match.group(1)
    return f"{acc[:10]}-{acc[10:12]}-{acc[12:]}"


async def get_cik(ticker: str) -> str:
    """Resolve a ticker symbol to its zero-padded 10-digit CIK."""

    def _call() -> str:
        result = _get_obb().regulators.sec.cik_map(symbol=ticker)
        cik = getattr(result.results, "cik", None)
        if not cik:
            raise ValueError(f"No CIK found for ticker {ticker!r}")
        return str(cik).zfill(10)

    return await asyncio.to_thread(_call)


async def list_filings(
    ticker: str,
    forms: list[str],
    limit: Optional[int] = None,
) -> list[FilingRef]:
    """List filings for a ticker, most recent first, filtered to the given forms."""

    def _call() -> list[FilingRef]:
        refs: list[FilingRef] = []
        for form_type in forms:
            result = _get_obb().equity.fundamental.filings(
                symbol=ticker,
                form_type=form_type,
                provider="sec",
                limit=limit or 100,
            )
            for item in result.results:
                data = item.model_dump()
                refs.append(
                    FilingRef(
                        accession_number=data["accession_number"],
                        form_type=data.get("report_type") or form_type,
                        filing_date=str(data.get("filing_date") or ""),
                        report_date=str(data.get("report_date") or ""),
                        report_url=data["report_url"],
                        primary_doc=data.get("primary_doc") or "",
                    )
                )
        refs.sort(key=lambda r: r.filing_date, reverse=True)
        if limit:
            refs = refs[:limit]
        return refs

    return await asyncio.to_thread(_call)


async def get_filing_document(url: str) -> str:
    """Fetch a filing document (iXBRL HTML) by its direct URL."""

    def _call() -> str:
        result = _get_obb().regulators.sec.htm_file(url=url)
        data = result.results
        content = getattr(data, "content", None)
        if content is None and hasattr(data, "model_dump"):
            content = data.model_dump().get("content")
        if not content:
            raise ValueError(f"Empty document returned for {url}")
        return content

    return await asyncio.to_thread(_call)


async def get_financial_facts(ticker: str, limit: int = 5) -> list[FinancialFact]:
    """Pull income, balance, and cash-flow statements and flatten to facts.

    Replaces the raw SEC ``companyfacts`` dump: OpenBB returns a compact set of
    normalized, named line items per period instead of thousands of raw us-gaap
    tags. Concepts shared across statements (e.g. ``net_income`` appears on both
    the income and cash-flow statements) are de-duplicated per period.
    """

    def _call() -> list[FinancialFact]:
        obb = _get_obb()
        statements = {
            "income": obb.equity.fundamental.income,
            "balance": obb.equity.fundamental.balance,
            "cash": obb.equity.fundamental.cash,
        }

        facts: list[FinancialFact] = []
        seen: set[tuple[str, str]] = set()  # (concept, fiscal_period)

        for statement_name, fn in statements.items():
            result = fn(symbol=ticker, provider="sec", limit=limit)
            for item in result.results:
                data = item.model_dump()
                year = data.get("fiscal_year") or ""
                period = f"{data.get('fiscal_period') or 'FY'}{year}"
                unit = data.get("reported_currency") or "USD"

                for key, value in data.items():
                    if key in _STATEMENT_META_KEYS or value is None:
                        continue
                    if not isinstance(value, (int, float)):
                        continue
                    dedup_key = (key, period)
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    facts.append(
                        FinancialFact(
                            statement=statement_name,
                            concept=key,
                            value=str(value),
                            unit=unit,
                            fiscal_period=period,
                        )
                    )

        return facts

    return await asyncio.to_thread(_call)


async def get_mda(ticker: str) -> Optional[MDASection]:
    """Fetch the latest Management's Discussion & Analysis text for a ticker.

    The SEC provider only serves the most recent filing's MD&A (symbol-keyed),
    so this returns a single section or ``None`` if unavailable.
    """

    def _call() -> Optional[MDASection]:
        result = _get_obb().equity.fundamental.management_discussion_analysis(
            symbol=ticker, provider="sec"
        )
        rows = result.results if isinstance(result.results, list) else [result.results]
        if not rows or rows[0] is None:
            return None

        data = rows[0].model_dump()
        content = data.get("content") or ""
        url = data.get("url") or ""
        accession = _accession_from_url(url)
        if not content or not accession:
            return None

        return MDASection(
            accession_number=accession,
            form_type=data.get("report_type") or "",
            period_ending=str(data.get("period_ending") or ""),
            url=url,
            content=content,
        )

    return await asyncio.to_thread(_call)
