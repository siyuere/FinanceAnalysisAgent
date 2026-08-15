"""Verified facts semantic memory store."""

from datetime import datetime
from typing import Optional

from sqlalchemy import select, and_
from sqlalchemy.ext.asyncio import AsyncSession

from agent.db.models import VerifiedFact
from agent.retrieval.embeddings import embed_text


class VerifiedFactsStore:
    """Repository for human-verified financial facts."""

    @staticmethod
    async def lookup(
        session: AsyncSession,
        cik: str,
        metric: str,
        fiscal_period: Optional[str] = None,
        top_k: int = 3,
    ) -> list[dict]:
        """Look up verified facts by company, metric, and optionally period.

        Uses SQL filtering for exact company/period matches, with optional
        vector similarity for metric name matching.

        Args:
            session: Database session
            cik: Company CIK
            metric: Metric name to search for
            fiscal_period: Optional fiscal period filter
            top_k: Number of results to return

        Returns:
            List of verified facts sorted by relevance
        """
        # Build the base query
        stmt = select(VerifiedFact).where(
            and_(
                VerifiedFact.cik == cik,
                VerifiedFact.verification_status == "approved",
            )
        )

        # Add period filter if provided
        if fiscal_period:
            stmt = stmt.where(VerifiedFact.fiscal_period == fiscal_period)

        results = await session.execute(stmt)
        facts = results.scalars().all()

        # Convert to dicts with metric similarity scores
        fact_dicts = []
        for fact in facts:
            # Simple exact match scoring for now (could add vector similarity here later)
            is_exact_match = metric.lower() in fact.metric.lower()
            score = 1.0 if is_exact_match else 0.5
            fact_dicts.append({
                "metric": fact.metric,
                "value": fact.value,
                "unit": fact.unit,
                "fiscal_period": fact.fiscal_period,
                "source_section": fact.source_section,
                "verified_at": fact.verified_at,
                "score": score,
            })

        # Sort by score and return top-k
        fact_dicts.sort(key=lambda x: x["score"], reverse=True)
        return fact_dicts[:top_k]

    @staticmethod
    async def store(
        session: AsyncSession,
        cik: str,
        company_id: int,
        metric: str,
        value: str,
        unit: str,
        fiscal_period: str,
        source_section: str,
        filing_id: Optional[int] = None,
        verified_by: str = "system",
    ) -> VerifiedFact:
        """Store a verified fact to memory.

        Args:
            session: Database session
            cik: Company CIK
            company_id: Database company ID
            metric: Metric name
            value: Extracted value
            unit: Unit of measurement
            fiscal_period: Fiscal period
            source_section: Source section from filing
            filing_id: Database filing ID
            verified_by: Who verified this fact (user or system)

        Returns:
            Created VerifiedFact record
        """
        # Embed the metric for vector similarity
        metric_embedding = await embed_text(metric)

        fact = VerifiedFact(
            company_id=company_id,
            cik=cik,
            metric=metric,
            value=value,
            unit=unit,
            fiscal_period=fiscal_period,
            source_section=source_section,
            filing_id=filing_id,
            metric_embedding=metric_embedding,
            verification_status="approved",
            verified_by=verified_by,
            verified_at=datetime.utcnow(),
        )

        session.add(fact)
        await session.flush()
        return fact
