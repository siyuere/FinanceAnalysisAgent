"""A transient embedding failure must not permanently persist a filing.

Before the fix, `ingest_filing` swallowed an `embed_texts` exception and
substituted `[None] * n` for the embeddings. It then committed the filing with
chunks that had NULL vectors: such a filing passes the accession-number skip
check but is absent from Milvus, so search can never surface it and ingestion
never retries it. The fix returns None on embed failure, letting the caller roll
the filing back so the next run re-fetches it cleanly.
"""

from unittest.mock import AsyncMock, patch

from sqlalchemy import select

from agent.db.models import Chunk, Company, Filing
from agent.ingestion.openbb_client import FilingRef
from agent.ingestion.parser import FilingChunk
from agent.ingestion import pipeline


def _filing_ref() -> FilingRef:
    return FilingRef(
        accession_number="0000320193-24-000001",
        form_type="10-K",
        filing_date="2024-11-01",
        report_date="2024-09-28",
        report_url="https://example.com/aapl-10k.htm",
        primary_doc="aapl-10k.htm",
    )


async def _company(session) -> Company:
    company = Company(cik="0000320193", ticker="AAPL", name="Apple Inc.")
    session.add(company)
    await session.flush()
    return company


_CHUNKS = [
    FilingChunk(section="Item 1A", section_title="Risk Factors", text="risk one", token_count=2),
    FilingChunk(section="Item 7", section_title="MD&A", text="discussion two", token_count=2),
]


async def test_embed_failure_returns_none_and_writes_no_chunks(test_db_session):
    company = await _company(test_db_session)

    with patch.object(
        pipeline.openbb_client, "get_filing_document",
        AsyncMock(return_value="<html>filing</html>"),
    ), patch.object(
        pipeline, "parse_filing", return_value=_CHUNKS,
    ), patch.object(
        pipeline, "embed_texts",
        AsyncMock(side_effect=RuntimeError("Vertex quota exceeded")),
    ):
        filing, created = await pipeline.ingest_filing(test_db_session, company, _filing_ref())

    # The failure is reported to the caller, not swallowed.
    assert filing is None
    assert created is False

    # The core regression guard: no chunks were written at all, so the database
    # can never end up with NULL-embedding (unsearchable) chunks.
    chunks = (await test_db_session.execute(select(Chunk))).scalars().all()
    assert chunks == []

    # The caller (`ingest_company_filings`) rolls back on a None result; doing so
    # must leave no filing behind, so the accession number is free to retry.
    await test_db_session.rollback()
    filings = (await test_db_session.execute(select(Filing))).scalars().all()
    assert filings == []


async def test_embed_success_persists_filing_and_chunks(test_db_session):
    """Positive control: when embedding succeeds, the filing and its chunks persist."""
    company = await _company(test_db_session)
    embeddings = [[0.1] * 384, [0.2] * 384]

    with patch.object(
        pipeline.openbb_client, "get_filing_document",
        AsyncMock(return_value="<html>filing</html>"),
    ), patch.object(
        pipeline, "parse_filing", return_value=_CHUNKS,
    ), patch.object(
        pipeline, "embed_texts", AsyncMock(return_value=embeddings),
    ), patch.object(
        pipeline, "_index_chunks_in_milvus", AsyncMock(),
    ):
        filing, created = await pipeline.ingest_filing(test_db_session, company, _filing_ref())

    assert filing is not None
    assert created is True
    chunks = (await test_db_session.execute(select(Chunk))).scalars().all()
    assert len(chunks) == 2
    assert all(chunk.embedding is not None for chunk in chunks)


async def test_already_ingested_filing_reports_not_created(test_db_session):
    """An already-present filing returns created=False so run stats don't double-count it."""
    company = await _company(test_db_session)
    embeddings = [[0.1] * 384, [0.2] * 384]

    with patch.object(
        pipeline.openbb_client, "get_filing_document",
        AsyncMock(return_value="<html>filing</html>"),
    ), patch.object(
        pipeline, "parse_filing", return_value=_CHUNKS,
    ), patch.object(
        pipeline, "embed_texts", AsyncMock(return_value=embeddings),
    ), patch.object(
        pipeline, "_index_chunks_in_milvus", AsyncMock(),
    ):
        # First ingest creates it; second sees the accession number and skips.
        _, first_created = await pipeline.ingest_filing(test_db_session, company, _filing_ref())
        filing, second_created = await pipeline.ingest_filing(test_db_session, company, _filing_ref())

    assert first_created is True
    assert filing is not None
    assert second_created is False
    # The skip wrote nothing extra — still exactly one filing, two chunks.
    filings = (await test_db_session.execute(select(Filing))).scalars().all()
    chunks = (await test_db_session.execute(select(Chunk))).scalars().all()
    assert len(filings) == 1
    assert len(chunks) == 2
