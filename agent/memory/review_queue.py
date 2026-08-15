"""Review-queue store: the human-in-the-loop triage of low-confidence facts.

Low-confidence LLM extractions and eval mismatches are enqueued here as
``pending`` ``ReviewQueueItem`` rows. A human triages them (via the CLI): an
approval promotes the value into ``verified_facts`` (the trusted memory the
agent prefers), a rejection simply closes the item.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.db.models import Filing, ReviewQueueItem
from agent.memory.verified_facts import VerifiedFactsStore


class ReviewQueueStore:
    """Repository for the human-in-the-loop review queue."""

    @staticmethod
    async def enqueue(
        session: AsyncSession,
        filing_id: Optional[int],
        metric: str,
        extracted_value: str,
        failure_reason: str,
        confidence_score: Optional[float] = None,
        extraction_context: str = "",
    ) -> ReviewQueueItem:
        """Add a flagged extraction to the review queue.

        Args:
            session: Database session
            filing_id: Source filing (may be None for eval-only cases)
            metric: Metric name (e.g. "revenue")
            extracted_value: The value the agent produced
            failure_reason: Why it was flagged (e.g. "low_confidence",
                "eval_mismatch")
            confidence_score: Extraction confidence, if any
            extraction_context: Snippet the value was extracted from

        Returns:
            The created ReviewQueueItem (status "pending").
        """
        item = ReviewQueueItem(
            filing_id=filing_id,
            metric=metric,
            extracted_value=extracted_value,
            confidence_score=confidence_score,
            failure_reason=failure_reason,
            extraction_context=extraction_context,
            status="pending",
        )
        session.add(item)
        await session.flush()
        return item

    @staticmethod
    async def list_pending(
        session: AsyncSession,
        status: str = "pending",
        limit: int = 50,
    ) -> list[ReviewQueueItem]:
        """List review-queue items by status, oldest first."""
        stmt = (
            select(ReviewQueueItem)
            .where(ReviewQueueItem.status == status)
            .order_by(ReviewQueueItem.created_at)
            .limit(limit)
        )
        return list((await session.execute(stmt)).scalars().all())

    @staticmethod
    async def get(session: AsyncSession, item_id: int) -> Optional[ReviewQueueItem]:
        """Fetch a single review-queue item by id."""
        return await session.get(ReviewQueueItem, item_id)

    @staticmethod
    async def approve(
        session: AsyncSession,
        item_id: int,
        reviewed_by: str,
        approved_value: Optional[str] = None,
        comment: Optional[str] = None,
        fiscal_period: str = "",
        unit: Optional[str] = None,
    ):
        """Approve a queued item and promote it into verified_facts.

        The bridge from queue -> trusted memory. Uses ``approved_value`` when the
        reviewer corrected the number, otherwise the originally extracted value.

        Args:
            session: Database session
            item_id: Review-queue item id
            reviewed_by: Who approved it
            approved_value: Corrected value; falls back to the extracted value
            comment: Optional reviewer note
            fiscal_period: Period to record on the verified fact
            unit: Unit to record on the verified fact

        Returns:
            (updated ReviewQueueItem, created VerifiedFact), or (None, None) if
            the item does not exist.
        """
        item = await session.get(ReviewQueueItem, item_id)
        if item is None:
            return None, None

        value = approved_value if approved_value is not None else item.extracted_value

        item.status = "approved"
        item.reviewed_by = reviewed_by
        item.review_comment = comment
        item.approved_value = value
        item.reviewed_at = datetime.utcnow()

        # Resolve the company via the source filing so the verified fact is
        # keyed the same way the agent looks it up (cik + company_id).
        cik = ""
        company_id = 0
        if item.filing_id is not None:
            filing = await session.get(Filing, item.filing_id)
            if filing is not None:
                cik = filing.cik
                company_id = filing.company_id
                if not fiscal_period and filing.period_end_date:
                    fiscal_period = filing.period_end_date

        verified = await VerifiedFactsStore.store(
            session=session,
            cik=cik,
            company_id=company_id,
            metric=item.metric,
            value=value,
            unit=unit or "",
            fiscal_period=fiscal_period,
            source_section="review_queue",
            filing_id=item.filing_id,
            verified_by=reviewed_by,
        )

        await session.flush()
        return item, verified

    @staticmethod
    async def reject(
        session: AsyncSession,
        item_id: int,
        reviewed_by: str,
        comment: Optional[str] = None,
    ) -> Optional[ReviewQueueItem]:
        """Reject a queued item (closes it without creating a verified fact)."""
        item = await session.get(ReviewQueueItem, item_id)
        if item is None:
            return None

        item.status = "rejected"
        item.reviewed_by = reviewed_by
        item.review_comment = comment
        item.reviewed_at = datetime.utcnow()
        await session.flush()
        return item
