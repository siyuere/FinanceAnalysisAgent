"""Tests for the human-in-the-loop review queue store."""

import pytest
from sqlalchemy import select

from agent.db.models import Company, Filing, VerifiedFact
from agent.memory.review_queue import ReviewQueueStore
from agent.memory.verified_facts import VerifiedFactsStore


@pytest.fixture(autouse=True)
def _stub_embedding(monkeypatch):
    """Avoid loading SentenceTransformer: VerifiedFactsStore.store embeds the metric."""
    async def _fake_embed(_text):
        return None

    monkeypatch.setattr("agent.memory.verified_facts.embed_text", _fake_embed)


async def _seed_filing(session) -> Filing:
    company = Company(cik="0000320193", ticker="AAPL", name="Apple Inc.")
    session.add(company)
    await session.flush()
    filing = Filing(
        company_id=company.id,
        cik="0000320193",
        accession_number="0000320193-24-000001",
        form_type="10-K",
        filing_date="2024-11-01",
        period_end_date="FY2024",
        raw_text="",
    )
    session.add(filing)
    await session.flush()
    return filing


async def test_enqueue_and_list_pending(test_db_session):
    filing = await _seed_filing(test_db_session)
    await ReviewQueueStore.enqueue(
        test_db_session,
        filing_id=filing.id,
        metric="revenue",
        extracted_value="380000",
        failure_reason="low_confidence",
        confidence_score=0.55,
        extraction_context="...revenue was 380,000...",
    )

    pending = await ReviewQueueStore.list_pending(test_db_session)
    assert len(pending) == 1
    assert pending[0].metric == "revenue"
    assert pending[0].status == "pending"


async def test_approve_promotes_to_verified_fact(test_db_session):
    filing = await _seed_filing(test_db_session)
    item = await ReviewQueueStore.enqueue(
        test_db_session,
        filing_id=filing.id,
        metric="revenue",
        extracted_value="380000",
        failure_reason="low_confidence",
        confidence_score=0.55,
    )

    updated, verified = await ReviewQueueStore.approve(
        test_db_session,
        item_id=item.id,
        reviewed_by="tester",
        approved_value="391035",
        fiscal_period="FY2024",
        unit="USD",
    )

    assert updated is not None and updated.status == "approved"
    assert updated.reviewed_at is not None
    assert updated.approved_value == "391035"

    # A verified fact must now exist, carrying the corrected value and cik.
    assert verified is not None
    assert verified.value == "391035"
    assert verified.cik == "0000320193"
    assert verified.verified_by == "tester"
    assert verified.verified_at is not None  # the bug we fixed

    # And it should be queryable via the verified store.
    found = await VerifiedFactsStore.lookup(
        test_db_session, cik="0000320193", metric="revenue"
    )
    assert any(f["value"] == "391035" for f in found)


async def test_reject_closes_without_verified_fact(test_db_session):
    filing = await _seed_filing(test_db_session)
    item = await ReviewQueueStore.enqueue(
        test_db_session,
        filing_id=filing.id,
        metric="revenue",
        extracted_value="380000",
        failure_reason="eval_mismatch",
    )

    updated = await ReviewQueueStore.reject(
        test_db_session, item_id=item.id, reviewed_by="tester", comment="wrong period"
    )
    assert updated is not None
    assert updated.status == "rejected"
    assert updated.reviewed_at is not None
    assert updated.review_comment == "wrong period"

    # No verified facts were created.
    verified = (await test_db_session.execute(select(VerifiedFact))).scalars().all()
    assert list(verified) == []


async def test_approve_missing_item_returns_none(test_db_session):
    item, verified = await ReviewQueueStore.approve(
        test_db_session, item_id=9999, reviewed_by="tester"
    )
    assert item is None and verified is None
