"""Hybrid retrieval: dense (semantic) + lexical search, fused with RRF.

Two interchangeable backends, chosen by ``settings.vector_backend``:

- ``pgvector`` (default): dense cosine search on ``chunks.embedding`` (HNSW
  index) plus Postgres full-text search (``ts_rank_cd`` over a GIN index), fused
  here with Reciprocal Rank Fusion. Needs nothing beyond Postgres, which is what
  makes the Docker Compose and Kubernetes deployments one database, not two.
- ``milvus``: dense + BM25 in Milvus (see `milvus_store`), fused by Milvus's
  RRF ranker. Postgres stays the source of truth either way.

`search_by_section` reads Postgres directly for metadata-only lookups.
"""

from typing import Any, Optional

from sqlalchemy import select, and_, func, literal_column
from sqlalchemy.ext.asyncio import AsyncSession

from agent.config import settings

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
    if settings.vector_backend == "milvus":
        hits = await get_milvus_store().hybrid_retrieve(
            dense_embedding=query_embedding,
            query=query,
            top_k=top_k * 2,
            cik=cik,
            section=section_filter,
            filing_year=filing_year,
        )
    else:
        hits = await _pgvector_hybrid_retrieve(
            session,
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


# Must match the expression of the GIN index created in `init_db` exactly, or
# Postgres won't use the index.
_TS_CONFIG = literal_column("'english'::regconfig")


def rrf_fuse(ranked_lists: list[list[Any]], k: int = 60) -> list[tuple[Any, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank(d)).

    Ranks are 1-based. Rewards documents that rank well in several lists without
    needing the lists' raw scores (cosine distance vs ts_rank) to be comparable.
    Returns (id, score) pairs, best first; ties keep first-seen order.
    """
    scores: dict[Any, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


async def _pgvector_hybrid_retrieve(
    session: AsyncSession,
    dense_embedding: list[float],
    query: str,
    top_k: int = 5,
    rrf_k: int = 60,
    cik: Optional[str] = None,
    section: Optional[str] = None,
    filing_year: Optional[str] = None,
) -> list[dict]:
    """Dense (pgvector cosine) + lexical (Postgres full-text) search, RRF-fused.

    Mirrors `MilvusStore.hybrid_retrieve`: same filters, same hit dict shape.
    Each leg fetches ``top_k * 2`` candidates before fusion.
    """
    columns = (
        Chunk.id.label("chunk_id"),
        Chunk.filing_id,
        Chunk.section,
        Chunk.section_title,
        Chunk.text,
        Filing.cik,
        Filing.accession_number,
        Filing.filing_date,
    )
    filters = []
    if cik:
        filters.append(Filing.cik == cik)
    if section:
        filters.append(Chunk.section.icontains(section))
    if filing_year:
        filters.append(Filing.filing_date.startswith(filing_year))

    def _base():
        return select(*columns).join(Filing, Chunk.filing_id == Filing.id).where(*filters)

    dense_stmt = (
        _base()
        .where(Chunk.embedding.is_not(None))
        .order_by(Chunk.embedding.cosine_distance(dense_embedding))
        .limit(top_k * 2)
    )
    tsv = func.to_tsvector(_TS_CONFIG, Chunk.text)
    tsq = func.plainto_tsquery(_TS_CONFIG, query)
    lexical_stmt = (
        _base()
        .where(tsv.op("@@")(tsq))
        .order_by(func.ts_rank_cd(tsv, tsq).desc())
        .limit(top_k * 2)
    )

    dense_rows = (await session.execute(dense_stmt)).all()
    lexical_rows = (await session.execute(lexical_stmt)).all()

    by_id = {row.chunk_id: row for row in [*dense_rows, *lexical_rows]}
    fused = rrf_fuse(
        [[row.chunk_id for row in dense_rows], [row.chunk_id for row in lexical_rows]],
        k=rrf_k,
    )
    return [
        {**by_id[chunk_id]._asdict(), "score": score}
        for chunk_id, score in fused[:top_k]
    ]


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
