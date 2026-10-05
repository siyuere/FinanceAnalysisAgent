"""Ingestion pipeline: fetch (via OpenBB), parse, chunk, embed, persist."""

from typing import Optional

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.config import settings
from agent.db.models import Company, Filing, Chunk, XBRLFact
from agent.db.session import async_session_factory
from agent.ingestion import openbb_client
from agent.ingestion.openbb_client import FilingRef
from agent.ingestion.parser import chunk_section_text, parse_filing
from agent.retrieval.embeddings import embed_texts
from agent.retrieval.milvus_store import get_milvus_store


async def _index_chunks_in_milvus(chunk_rows: list[Chunk], filing: Filing) -> None:
    """Mirror a filing's persisted chunks into the Milvus vector index.

    Milvus is a rebuildable secondary index over the Postgres `chunks`/`filings`
    tables, so a failure here is logged and swallowed rather than failing
    ingestion — run a reindex to reconcile. Chunks whose embedding is None (the
    embedding step failed) are skipped, since Milvus's vector field is required.

    Called after `session.flush()` so each `chunk_rows[i].id` is populated; that
    id is Milvus's `chunk_id`. The caller commits Postgres immediately after, so
    a crash between this upsert and that commit leaves at most a few orphan
    vectors, which a reindex removes.
    """
    if settings.vector_backend != "milvus":
        return
    rows = [
        {
            "dense_embedding": chunk.embedding,
            "text": chunk.text,
            "chunk_id": chunk.id,
            "filing_id": filing.id,
            "cik": filing.cik,
            "section": chunk.section,
            "section_title": chunk.section_title,
            "accession_number": filing.accession_number,
            "filing_date": filing.filing_date,
            "token_count": chunk.token_count,
        }
        for chunk in chunk_rows
        if chunk.embedding is not None
    ]
    if not rows:
        return
    try:
        await get_milvus_store().upsert_chunks(rows)
    except Exception as e:
        print(f"Failed to index chunks in Milvus for {filing.accession_number}: {e}")


async def reindex_milvus(batch_size: int = 256) -> int:
    """Rebuild the Milvus index from the Postgres `chunks` table.

    Backfills chunks that predate the Milvus integration and reconciles any
    orphan/missing vectors. Streams chunks joined to their filing (skipping any
    without an embedding, since Milvus's vector field is required) and upserts in
    batches. Idempotent: `upsert_chunks` deletes existing rows per `chunk_id`
    first, so re-running refreshes rather than duplicates. Returns count indexed.
    """
    store = get_milvus_store()
    await store.init_collection()

    indexed = 0
    batch: list[dict] = []
    async with async_session_factory() as session:
        stmt = (
            select(
                Chunk.id,
                Chunk.text,
                Chunk.section,
                Chunk.section_title,
                Chunk.token_count,
                Chunk.embedding,
                Chunk.filing_id,
                Filing.cik,
                Filing.accession_number,
                Filing.filing_date,
            )
            .join(Filing, Chunk.filing_id == Filing.id)
            .where(Chunk.embedding.is_not(None))
            .order_by(Chunk.id)
        )
        result = await session.stream(stmt)
        async for row in result:
            embedding = row.embedding
            # pgvector returns a numpy array; Milvus wants a plain float list.
            if hasattr(embedding, "tolist"):
                embedding = embedding.tolist()
            batch.append(
                {
                    "dense_embedding": embedding,
                    "text": row.text,
                    "chunk_id": row.id,
                    "filing_id": row.filing_id,
                    "cik": row.cik,
                    "section": row.section,
                    "section_title": row.section_title,
                    "accession_number": row.accession_number,
                    "filing_date": row.filing_date,
                    "token_count": row.token_count,
                }
            )
            if len(batch) >= batch_size:
                indexed += await store.upsert_chunks(batch)
                batch = []

    if batch:
        indexed += await store.upsert_chunks(batch)

    return indexed


async def repair_incomplete_filings(apply: bool = False) -> list[dict]:
    """Find (and optionally delete) filings whose chunks have NULL embeddings.

    Before the embed-failure fix in `ingest_filing`, a transient embedding
    failure committed the filing with chunks that have no vectors. Such filings
    pass the accession-number skip check but are absent from Milvus, so search
    can never surface them and ingestion never retries them. Deleting them
    (chunks, filing row, and any orphan Milvus vectors) lets the next ingest
    run re-fetch them cleanly.

    With apply=False (the default) this only reports the damage. Returns one
    dict per affected filing: ticker, accession_number, form_type, filing_date.
    """
    async with async_session_factory() as session:
        stmt = (
            select(
                Filing.id,
                Filing.accession_number,
                Filing.form_type,
                Filing.filing_date,
                Company.ticker,
            )
            .join(Company, Filing.company_id == Company.id)
            .where(
                Filing.id.in_(
                    select(Chunk.filing_id).where(Chunk.embedding.is_(None))
                )
            )
            .order_by(Filing.id)
        )
        rows = (await session.execute(stmt)).all()

        damaged = [
            {
                "ticker": row.ticker,
                "accession_number": row.accession_number,
                "form_type": row.form_type,
                "filing_date": row.filing_date,
            }
            for row in rows
        ]

        if apply and rows:
            filing_ids = [row.id for row in rows]
            # Chunk/Filing have no FK cascade, so delete children explicitly.
            # Milvus first: if Postgres deletion then fails, orphan vectors
            # are worse than re-deletable ones.
            if settings.vector_backend == "milvus":
                for filing_id in filing_ids:
                    await get_milvus_store().delete_by_filing(filing_id)
            await session.execute(delete(Chunk).where(Chunk.filing_id.in_(filing_ids)))
            await session.execute(delete(Filing).where(Filing.id.in_(filing_ids)))
            await session.commit()

    return damaged


async def get_or_create_company(session: AsyncSession, cik: str, ticker: str, name: str) -> Company:
    """Get or create a company record."""
    stmt = select(Company).where(Company.cik == cik)
    result = await session.execute(stmt)
    company = result.scalars().first()

    if company:
        return company

    company = Company(cik=cik, ticker=ticker, name=name)
    session.add(company)
    await session.flush()
    return company


async def ingest_filing(
    session: AsyncSession,
    company: Company,
    filing_ref: FilingRef,
) -> tuple[Optional[Filing], bool]:
    """Ingest a single filing: fetch, parse, chunk, embed, persist.

    Returns ``(filing, created)``:
      * ``(filing, True)``  — newly fetched, parsed, embedded and persisted.
      * ``(filing, False)`` — already ingested (matched by accession number);
        nothing was written, so re-running ingestion is idempotent.
      * ``(None, False)``   — a transient failure (fetch/parse/embed); the
        caller should roll back so the filing is retried on the next run.
    """
    stmt = select(Filing).where(Filing.accession_number == filing_ref.accession_number)
    existing = (await session.execute(stmt)).scalars().first()
    if existing:
        print(f"Skipping {filing_ref.accession_number}: already ingested")
        return existing, False

    try:
        raw_text = await openbb_client.get_filing_document(filing_ref.report_url)
    except Exception as e:
        print(f"Failed to fetch filing {filing_ref.accession_number}: {e}")
        return None, False

    filing = Filing(
        company_id=company.id,
        cik=company.cik,
        accession_number=filing_ref.accession_number,
        form_type=filing_ref.form_type,
        filing_date=filing_ref.filing_date,
        period_end_date=filing_ref.report_date,
        raw_text=raw_text,
    )
    session.add(filing)
    await session.flush()

    try:
        chunks = parse_filing(raw_text, max_chunk_tokens=512)
    except Exception as e:
        print(f"Failed to parse filing {filing_ref.accession_number}: {e}")
        return None, False

    # Embed all chunks in one batched call — per-chunk encoding is an order of
    # magnitude slower and holds the DB transaction open for the duration.
    try:
        embeddings = await embed_texts([chunk.text for chunk in chunks])
    except Exception as e:
        print(f"Failed to embed chunks from {filing_ref.accession_number}: {e}")
        return None, False

    chunk_rows = [
        Chunk(
            filing_id=filing.id,
            section=chunk.section,
            section_title=chunk.section_title,
            text=chunk.text,
            embedding=embedding,
            token_count=chunk.token_count,
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]
    session.add_all(chunk_rows)
    await session.flush()  # assigns chunk_rows[*].id, used as Milvus chunk_id

    await _index_chunks_in_milvus(chunk_rows, filing)
    return filing, True


async def ingest_company_facts(
    session: AsyncSession,
    company: Company,
) -> int:
    """Ingest financial-statement facts for a company. Returns count stored.

    Pulls OpenBB's normalized income/balance/cash statements (replacing the raw
    SEC companyfacts dump). Skips (returns 0) if facts already exist for the
    company, so re-running ingestion doesn't duplicate the set.
    """
    stmt = select(XBRLFact.id).where(XBRLFact.company_id == company.id).limit(1)
    if (await session.execute(stmt)).first():
        print(f"Skipping financial facts for {company.cik}: already ingested")
        return 0

    try:
        facts = await openbb_client.get_financial_facts(company.ticker)
    except Exception as e:
        print(f"Failed to fetch financial facts for {company.ticker}: {e}")
        return 0

    for fact in facts:
        session.add(
            XBRLFact(
                company_id=company.id,
                cik=company.cik,
                concept=fact.concept,
                value=fact.value,
                unit=fact.unit,
                fiscal_period=fact.fiscal_period,
            )
        )

    await session.flush()
    return len(facts)


async def ingest_mda(
    session: AsyncSession,
    company: Company,
) -> Optional[Filing]:
    """Ingest the latest MD&A text as embedded chunks.

    The SEC provider only serves the most recent filing's MD&A, keyed by
    symbol. We derive its accession from the URL and get-or-create a Filing row
    for it, then chunk + embed the text under the MD&A section. Idempotent: if
    that filing already has MD&A chunks, we skip.
    """
    mda = await openbb_client.get_mda(company.ticker)
    if mda is None:
        print(f"No MD&A available for {company.ticker}")
        return None

    # 10-K MD&A is Item 7; 10-Q MD&A is Item 2.
    section = "Item 2" if "10-Q" in mda.form_type.upper() else "Item 7"
    section_title = "Management's Discussion & Analysis"

    stmt = select(Filing).where(Filing.accession_number == mda.accession_number)
    filing = (await session.execute(stmt)).scalars().first()

    if filing is None:
        filing = Filing(
            company_id=company.id,
            cik=company.cik,
            accession_number=mda.accession_number,
            form_type=mda.form_type,
            filing_date=mda.period_ending,
            period_end_date=mda.period_ending,
            raw_text=mda.content,
        )
        session.add(filing)
        await session.flush()
    else:
        existing_chunk = (
            await session.execute(
                select(Chunk.id)
                .where(Chunk.filing_id == filing.id, Chunk.section == section)
                .limit(1)
            )
        ).first()
        if existing_chunk:
            print(f"Skipping MD&A for {mda.accession_number}: already ingested")
            return filing

    chunks = chunk_section_text(mda.content, section, section_title)
    # Let an embed failure propagate: the caller rolls back, discarding this
    # filing so it retries next run. Storing NULL-embedding chunks would make
    # the MD&A invisible to search yet permanently skipped (see ingest_filing).
    embeddings = await embed_texts([chunk.text for chunk in chunks])

    chunk_rows = [
        Chunk(
            filing_id=filing.id,
            section=chunk.section,
            section_title=chunk.section_title,
            text=chunk.text,
            embedding=embedding,
            token_count=chunk.token_count,
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]
    session.add_all(chunk_rows)
    await session.flush()  # assigns chunk_rows[*].id, used as Milvus chunk_id

    await _index_chunks_in_milvus(chunk_rows, filing)
    return filing


async def ingest_company_filings(
    ticker: str,
    company_name: str | None = None,
    forms: list[str] | None = None,
    limit: int | None = None,
    cik: str | None = None,
) -> dict:
    """Ingest filings for a company, resolving the CIK via OpenBB.

    Args:
        ticker: Stock ticker (CIK is resolved automatically unless given)
        company_name: Company name (defaults to ticker)
        forms: List of form types to ingest (e.g., ["10-K", "10-Q"])
        limit: Maximum number of filings to ingest
        cik: Optional explicit CIK, skips resolution

    Returns:
        Dictionary with ingestion stats
    """
    if forms is None:
        forms = ["10-K", "10-Q"]

    if cik is None:
        cik = await openbb_client.get_cik(ticker)

    # Ensure the Milvus collection exists before any chunk upsert.
    if settings.vector_backend == "milvus":
        await get_milvus_store().init_collection()

    filing_refs = await openbb_client.list_filings(ticker, forms, limit)

    async with async_session_factory() as session:
        company = await get_or_create_company(
            session, cik, ticker, company_name or ticker
        )
        # Commit the company row so a later per-filing rollback can't undo it.
        await session.commit()

        new_filings = 0
        skipped_filings = 0
        failed_filings = 0

        for filing_ref in filing_refs:
            try:
                filing, created = await ingest_filing(session, company, filing_ref)
            except Exception as e:
                print(f"Unexpected error ingesting {filing_ref.accession_number}: {e}")
                filing, created = None, False

            if filing is None:
                failed_filings += 1
                # Discard the half-written filing so its accession number is
                # retried next run. rollback() expires every ORM object in the
                # session (including `company`, regardless of expire_on_commit),
                # so reload it before the next iteration reads company.id/.cik.
                await session.rollback()
                await session.refresh(company)
            elif created:
                new_filings += 1
                await session.commit()  # expire_on_commit=False keeps `company` live
            else:
                # Already ingested: nothing was written. Commit the empty read
                # transaction (no expiry) rather than rollback (which would
                # expire `company`).
                skipped_filings += 1
                await session.commit()

        # `company` is live here (loop ends on a commit or a post-rollback
        # refresh). The facts/MD&A steps below each reload it defensively, since
        # a failure in one rolls back and expires it before the next runs.

        # Ingest financial-statement facts (OpenBB income/balance/cash).
        try:
            await session.refresh(company)
            await ingest_company_facts(session, company)
            await session.commit()
        except Exception as e:
            print(f"Failed to ingest facts for {ticker}: {e}")
            await session.rollback()

        # Ingest the latest MD&A narrative as embedded chunks.
        try:
            await session.refresh(company)
            await ingest_mda(session, company)
            await session.commit()
        except Exception as e:
            print(f"Failed to ingest MD&A for {ticker}: {e}")
            await session.rollback()

        return {
            "company": ticker,
            "filings_ingested": new_filings,
            "filings_skipped": skipped_filings,
            "filings_failed": failed_filings,
            "cik": cik,
        }
