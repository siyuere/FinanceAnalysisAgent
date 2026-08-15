"""Hybrid retrieval: Milvus dense (semantic) + BM25 (lexical) search.

Vector search runs in Milvus (see `milvus_store`), which stores each chunk's
dense + sparse vectors plus provenance and fuses the two with RRF. Postgres
remains the source of truth for chunk text; `search_by_section` still reads it
directly for non-vector, metadata-only lookups.
"""

from typing import Optional

from sqlalchemy import select, and_
from sqlalchemy.ext.asyncio import AsyncSession

from agent.db.models import Chunk, Filing
from agent.retrieval.embeddings import embed_text
from agent.retrieval.milvus_store import get_milvus_store


async def hybrid_search(
    session: AsyncSession,
    query: str,
    top_k: int = 5,
    section_filter: Optional[str] = None,
    cik: Optional[str] = None,
    filing_year: Optional[str] = None,
) -> list[dict]:
    """Hybrid search: dense semantic + BM25 lexical, fused with RRF in Milvus.

    Args:
        session: Unused (kept for call-site compatibility); Milvus needs no DB
            session. Postgres stays the source of truth for chunk text.
        query: Search query
        top_k: Number of results to return
        section_filter: Optional section to filter by (e.g., "Item 7")
        cik: Optional company CIK to restrict results to
        filing_year: Optional 4-digit year to restrict results to by filing_date

    Returns:
        List of retrieved chunks with metadata, sorted by relevance
    """
    query_embedding = await embed_text(query)

    # Over-fetch so text-level dedup below can still return up to top_k.
    hits = await get_milvus_store().hybrid_retrieve(
        dense_embedding=query_embedding,
        query=query,
        top_k=top_k * 2,
        cik=cik,
        section=section_filter,
        filing_year=filing_year,
    )

    # Deduplicate by text, take top-k, and shape to the legacy chunk dict.
    seen: set[str] = set()
    unique_chunks: list[dict] = []
    for hit in hits:
        text = hit.get("text", "")
        if text in seen:
            continue
        seen.add(text)
        unique_chunks.append(
            {
                "id": hit.get("chunk_id"),
                "filing_id": hit.get("filing_id"),
                "cik": hit.get("cik", ""),
                "section": hit.get("section", ""),
                "section_title": hit.get("section_title", ""),
                "text": text,
                "accession_number": hit.get("accession_number", ""),
                "filing_date": hit.get("filing_date", ""),
                "score": float(hit.get("score", 0.0)),
            }
        )
        if len(unique_chunks) >= top_k:
            break

    return unique_chunks


async def search_by_section(
    session: AsyncSession,
    cik: str,
    section: str,
) -> list[dict]:
    """Get all chunks for a specific section of a company's filings."""
    from agent.db.models import Company

    # Get company
    company_stmt = select(Company).where(Company.cik == cik)
    company_result = await session.execute(company_stmt)
    company = company_result.scalars().first()

    if not company:
        return []

    # Get all chunks for this section
    stmt = select(
        Chunk.id,
        Chunk.filing_id,
        Chunk.section,
        Chunk.section_title,
        Chunk.text,
        Filing.accession_number,
        Filing.filing_date,
    ).join(Filing, Chunk.filing_id == Filing.id).where(
        and_(
            Filing.company_id == company.id,
            Chunk.section.icontains(section),
        )
    )

    results = await session.execute(stmt)
    rows = results.fetchall()

    return [
        {
            "id": row.id,
            "filing_id": row.filing_id,
            "section": row.section,
            "section_title": row.section_title,
            "text": row.text,
            "accession_number": row.accession_number,
            "filing_date": row.filing_date,
        }
        for row in rows
    ]
