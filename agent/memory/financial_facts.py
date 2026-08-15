"""Structured financial-facts lookup over the xbrl_facts table.

These facts come from OpenBB's normalized income/balance/cash statements, so
concepts use snake_case names like ``total_revenue`` and ``net_income`` and
periods look like ``FY2025``. This store maps a user's natural metric phrasing
("net income", "total revenue") onto those concept names for exact lookups.
"""

from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.db.models import XBRLFact


def _concept_pattern(metric: str) -> str:
    """Turn a natural metric phrase into an ILIKE pattern over concept names.

    "net income" -> "%net%income%" (matches the ``net_income`` concept), so
    whitespace/underscore/casing differences don't defeat the match.
    """
    tokens = [t for t in metric.strip().lower().split() if t]
    if not tokens:
        return "%"
    return "%" + "%".join(tokens) + "%"


class FinancialFactsStore:
    """Repository for structured financial facts (OpenBB statements)."""

    @staticmethod
    async def lookup(
        session: AsyncSession,
        cik: str,
        metric: str,
        fiscal_period: Optional[str] = None,
        top_k: int = 5,
    ) -> list[dict]:
        """Look up exact figures by company, metric, and optionally period.

        Args:
            session: Database session
            cik: Company CIK (zero-padded)
            metric: Natural metric name, e.g. "revenue" or "net income"
            fiscal_period: Optional period filter, e.g. "FY2024"
            top_k: Max rows to return

        Returns:
            List of fact dicts (concept, value, unit, fiscal_period), most
            recent period first.
        """
        stmt = (
            select(XBRLFact)
            .where(
                XBRLFact.cik == cik,
                XBRLFact.concept.ilike(_concept_pattern(metric)),
            )
        )

        if fiscal_period:
            stmt = stmt.where(XBRLFact.fiscal_period == fiscal_period)

        # Most recent fiscal period first; concept as a stable tiebreaker.
        stmt = stmt.order_by(XBRLFact.fiscal_period.desc(), XBRLFact.concept).limit(top_k)

        rows = (await session.execute(stmt)).scalars().all()
        return [
            {
                "concept": row.concept,
                "value": row.value,
                "unit": row.unit,
                "fiscal_period": row.fiscal_period,
            }
            for row in rows
        ]
