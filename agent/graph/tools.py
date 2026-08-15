"""Tool implementations for the agent."""

import re
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.compute.calculator import calculate_growth_rate, calculate_ratio
from agent.db.models import Company
from agent.memory.financial_facts import FinancialFactsStore
from agent.memory.verified_facts import VerifiedFactsStore
from agent.retrieval.hybrid_search import hybrid_search


def _fiscal_period_to_year(fiscal_period: Optional[str]) -> Optional[str]:
    """Map a fiscal-period hint ("FY2025", "2025", "Q1 2025") to a 4-digit year.

    Chunks carry only ``filing_date``, not a fiscal period, so retrieval filters
    on the year the filing was *submitted*. That is a good approximation for
    annual reports (a FY2025 10-K is filed in 2025) but not exact for every
    quarterly filing. Returns ``None`` when no year can be parsed.
    """
    if not fiscal_period:
        return None
    match = re.search(r"(?:19|20)\d{2}", fiscal_period)
    return match.group(0) if match else None


async def retrieve_tool(
    session: AsyncSession,
    query: str,
    company_cik: Optional[str] = None,
    section_filter: Optional[str] = None,
    fiscal_period: Optional[str] = None,
    top_k: int = 5,
) -> dict:
    """Retrieve relevant filing chunks via hybrid search.

    Args:
        session: Database session
        query: Search query
        company_cik: Optional company CIK to filter by
        section_filter: Optional section to filter by (e.g., "Item 7")
        fiscal_period: Optional period hint (e.g. "FY2025"); filters chunks to
            the calendar year of that period via filing_date
        top_k: Number of results

    Returns:
        Dict with retrieved chunks and metadata
    """
    filing_year = _fiscal_period_to_year(fiscal_period)
    try:
        results = await hybrid_search(
            session=session,
            query=query,
            top_k=top_k,
            section_filter=section_filter,
            cik=company_cik,
            filing_year=filing_year,
        )

        # Tag each chunk with its company ticker so synthesis can attribute
        # text to the right company (results may span companies when no CIK
        # filter applies).
        ciks = {c.get("cik") for c in results if c.get("cik")}
        if ciks:
            rows = (
                await session.execute(
                    select(Company.cik, Company.ticker).where(Company.cik.in_(ciks))
                )
            ).all()
            tickers = {row.cik: row.ticker for row in rows}
            for c in results:
                c["ticker"] = tickers.get(c.get("cik"), "")

        return {
            "status": "success",
            "query": query,
            "company_cik": company_cik,
            "filing_year": filing_year,
            "chunk_count": len(results),
            "chunks": results,
        }
    except Exception as e:
        return {
            "status": "error",
            "query": query,
            "error": str(e),
        }


async def extract_tool(
    session: AsyncSession,
    metric: str,
    context: str,
    llm_provider,
    fiscal_period: Optional[str] = None,
) -> dict:
    """Extract a financial metric from context using the LLM.

    Args:
        session: Database session
        metric: Metric to extract (e.g., "Revenue", "Operating Income")
        context: Context text from filing
        llm_provider: LLM provider instance
        fiscal_period: Optional fiscal period hint

    Returns:
        Dict with extraction results
    """
    try:
        from agent.schemas.extraction import RevenueExtraction

        messages = [
            {
                "role": "user",
                "content": f"""Extract the {metric} figure from the following filing text.
If the fiscal period is not clear, infer it from context.
Respond with a JSON object matching the schema.

Filing excerpt:
{context[:2000]}

Metric to extract: {metric}
""",
            }
        ]

        extracted = await llm_provider.complete_structured(
            messages=messages,
            schema=RevenueExtraction,
            temperature=0.2,
        )

        return {
            "status": "success",
            "metric": metric,
            "value": extracted.value,
            "unit": extracted.unit,
            "fiscal_period": extracted.fiscal_period,
            "source_section": extracted.source_section,
            "confidence": extracted.confidence,
        }
    except Exception as e:
        return {
            "status": "error",
            "metric": metric,
            "error": str(e),
        }


async def memory_lookup_tool(
    session: AsyncSession,
    cik: str,
    metric: str,
    fiscal_period: Optional[str] = None,
) -> dict:
    """Look up exact figures from the structured financial-facts store.

    Backed by xbrl_facts (OpenBB income/balance/cash statements), so it returns
    precise, already-reported numbers by concept name (e.g. "revenue" ->
    total_revenue) rather than having the LLM infer them from prose.

    Args:
        session: Database session
        cik: Company CIK (zero-padded)
        metric: Metric to look up (natural phrasing is fine)
        fiscal_period: Optional period to filter by (e.g. "FY2024")

    Returns:
        Dict with fact lookup results
    """
    if not cik:
        return {
            "status": "error",
            "metric": metric,
            "error": "No company CIK resolved for fact lookup",
        }

    try:
        results = await FinancialFactsStore.lookup(
            session=session,
            cik=cik,
            metric=metric,
            fiscal_period=fiscal_period,
            top_k=5,
        )

        return {
            "status": "success",
            "metric": metric,
            "result_count": len(results),
            "results": results,
        }
    except Exception as e:
        return {
            "status": "error",
            "metric": metric,
            "error": str(e),
        }


async def verified_lookup_tool(
    session: AsyncSession,
    cik: str,
    metric: str,
    fiscal_period: Optional[str] = None,
) -> dict:
    """Look up human-verified figures from the verified-facts memory.

    These are extractions a human approved through the review queue, so they are
    the most trusted source — the agent prefers them over raw xbrl_facts. Results
    are reshaped to the same fact-dict shape (``concept``/``value``/``unit``/
    ``fiscal_period``) the synthesis step renders, with the concept marked
    "(human-verified)" so provenance is visible in the answer context.

    Args:
        session: Database session
        cik: Company CIK (zero-padded)
        metric: Metric to look up (natural phrasing is fine)
        fiscal_period: Optional period to filter by (e.g. "FY2024")

    Returns:
        Dict with verified fact lookup results (source="verified").
    """
    if not cik:
        return {"status": "error", "metric": metric, "source": "verified",
                "error": "No company CIK resolved for verified lookup"}

    try:
        facts = await VerifiedFactsStore.lookup(
            session=session, cik=cik, metric=metric, fiscal_period=fiscal_period, top_k=5,
        )
        results = [
            {
                "concept": f"{fact.get('metric')} (human-verified)",
                "value": fact.get("value"),
                "unit": fact.get("unit"),
                "fiscal_period": fact.get("fiscal_period"),
            }
            for fact in facts
        ]
        return {
            "status": "success",
            "metric": metric,
            "source": "verified",
            "result_count": len(results),
            "results": results,
        }
    except Exception as e:
        return {"status": "error", "metric": metric, "source": "verified", "error": str(e)}


async def compute_tool(
    operation: str,
    values: list[float | int | str],
) -> dict:
    """Compute derived metrics deterministically.

    Args:
        operation: Type of computation ("growth_rate", "ratio", etc.)
        values: Values to compute over

    Returns:
        Dict with computation results
    """
    try:
        result = None

        if operation == "growth_rate" and len(values) == 2:
            result = calculate_growth_rate(values[0], values[1])
        elif operation == "ratio" and len(values) == 2:
            result = calculate_ratio(values[0], values[1])

        if result is None:
            return {
                "status": "error",
                "operation": operation,
                "error": "Computation returned None (possible division by zero or invalid input)",
            }

        return {
            "status": "success",
            "operation": operation,
            "values": values,
            "result": result,
        }
    except Exception as e:
        return {
            "status": "error",
            "operation": operation,
            "error": str(e),
        }
