"""Milvus vector store for filing chunks.

Async wrapper over pymilvus (whose client is synchronous — every public method
runs the blocking call in a worker thread, mirroring how ``openbb_client`` wraps
OpenBB's sync API).

Design:
- The store holds NO long-lived connection. Each operation opens a short-lived
  ``MilvusClient`` and closes it, so a stale gRPC channel can never wedge the
  process (``milvus_client_session``).
- The ``filing_chunks`` collection carries both a dense vector (semantic, HNSW +
  COSINE) and a BM25 sparse vector (lexical), fused at query time with an RRF
  ranker — real hybrid search, not vector-only.
- Postgres (`chunks`/`filings`) stays the source of truth. Milvus is a
  rebuildable index: it stores the vectors plus enough scalar metadata
  (`chunk_id`, provenance) to return complete hits without a Postgres round-trip,
  and can be re-seeded from Postgres at any time.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Callable, Iterator, Optional, TypeVar

from pymilvus import (
    AnnSearchRequest,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
    RRFRanker,
)

from agent.config import settings

T = TypeVar("T")

# Milvus caps a single query/search page at this many rows.
QUERY_MAX_LIMIT = 16384

# Scalar fields returned alongside each hit. `text` is stored in Milvus because
# BM25 indexes it; the rest give provenance without a Postgres lookup.
_OUTPUT_FIELDS = [
    "text",
    "chunk_id",
    "filing_id",
    "cik",
    "section",
    "section_title",
    "accession_number",
    "filing_date",
    "token_count",
]


@contextmanager
def milvus_client_session() -> Iterator[MilvusClient]:
    """One RPC session: open a connection, use it, close it. No channel caching."""
    client = MilvusClient(
        uri=settings.milvus_uri,
        token=settings.milvus_token or "",
        timeout=settings.milvus_timeout,
    )
    try:
        yield client
    finally:
        client.close()


def _normalize_filter(filter_expr: str) -> str:
    """Milvus rejects an empty filter on some paths; fall back to a match-all."""
    expr = (filter_expr or "").strip()
    return expr if expr else "chunk_id >= 0"


def _and(*exprs: Optional[str]) -> str:
    """Join non-empty boolean expressions with AND."""
    parts = [e for e in exprs if e]
    return " and ".join(parts)


class MilvusStore:
    """Read/write access to the ``filing_chunks`` collection.

    Holds no connection; every IO call goes through ``milvus_client_session``.
    Public methods are async and offload the blocking pymilvus call to a thread.
    """

    def __init__(self, collection_name: Optional[str] = None):
        self._collection = collection_name or settings.milvus_collection

    @property
    def collection_name(self) -> str:
        return self._collection

    async def _run(self, operation: Callable[[MilvusClient], T]) -> T:
        def _sync() -> T:
            with milvus_client_session() as client:
                return operation(client)

        return await asyncio.to_thread(_sync)

    # -- schema / lifecycle ------------------------------------------------

    def _ensure_collection(self, client: MilvusClient, dense_dim: int) -> None:
        if client.has_collection(self._collection):
            return

        schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field("dense_embedding", DataType.FLOAT_VECTOR, dim=dense_dim)
        schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)
        # BM25 needs the analyzer enabled on the source text field. The
        # `standard` analyzer (Unicode word segmentation + lowercase) suits
        # English SEC filings and, unlike `english`, is supported by both a full
        # Milvus server and Milvus Lite.
        schema.add_field(
            "text",
            DataType.VARCHAR,
            max_length=65535,
            enable_analyzer=True,
            analyzer_params={"type": "standard"},
            enable_match=True,
        )
        # `chunk_id` mirrors Postgres `chunks.id` — the hydration/dedup key.
        schema.add_field("chunk_id", DataType.INT64)
        schema.add_field("filing_id", DataType.INT64)
        schema.add_field("cik", DataType.VARCHAR, max_length=20)
        schema.add_field("section", DataType.VARCHAR, max_length=100)
        schema.add_field("section_title", DataType.VARCHAR, max_length=255)
        schema.add_field("accession_number", DataType.VARCHAR, max_length=50)
        schema.add_field("filing_date", DataType.VARCHAR, max_length=10)
        schema.add_field("token_count", DataType.INT64)

        # BM25 turns `text` into the sparse vector automatically at insert time.
        schema.add_function(
            Function(
                name="text_bm25",
                function_type=FunctionType.BM25,
                input_field_names=["text"],
                output_field_names=["sparse_embedding"],
            )
        )

        index_params = client.prepare_index_params()
        # AUTOINDEX lets Milvus pick the index; it's the only type Zilliz Cloud
        # serverless accepts (custom HNSW params are rejected there) and maps to
        # a sensible default on self-hosted Milvus / Lite. COSINE (not IP)
        # because our SentenceTransformer embeddings aren't L2-normalized.
        index_params.add_index(
            field_name="dense_embedding",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        index_params.add_index(
            field_name="sparse_embedding",
            index_type="AUTOINDEX",
            metric_type="BM25",
        )
        client.create_collection(
            collection_name=self._collection,
            schema=schema,
            index_params=index_params,
        )

    async def init_collection(self, dense_dim: Optional[int] = None) -> None:
        """Create the collection + indexes if absent. Idempotent."""
        dim = dense_dim or settings.embedding_dim
        await self._run(lambda client: self._ensure_collection(client, dim))

    async def has_collection(self) -> bool:
        return bool(await self._run(lambda client: client.has_collection(self._collection)))

    async def drop_collection(self) -> None:
        def _drop(client: MilvusClient) -> None:
            if client.has_collection(self._collection):
                client.drop_collection(self._collection)

        await self._run(_drop)

    # -- writes ------------------------------------------------------------

    async def upsert_chunks(self, rows: list[dict]) -> int:
        """Insert chunk rows. Each dict needs `dense_embedding`, `text`,
        `chunk_id`, and the provenance scalars. Returns the number written.

        Deletes any existing rows for the same `chunk_id`s first, so re-ingesting
        a filing replaces rather than duplicates its vectors (`id` is auto, so we
        key idempotency on our own `chunk_id`).
        """
        if not rows:
            return 0

        chunk_ids = [r["chunk_id"] for r in rows if r.get("chunk_id") is not None]

        def _write(client: MilvusClient) -> int:
            if chunk_ids:
                id_list = ", ".join(str(c) for c in chunk_ids)
                client.delete(self._collection, filter=f"chunk_id in [{id_list}]")
            client.insert(self._collection, rows)
            return len(rows)

        return await self._run(_write)

    async def delete_by_filing(self, filing_id: int) -> None:
        """Remove all vectors for a filing (used when re-ingesting)."""
        await self._run(
            lambda client: client.delete(
                self._collection, filter=f"filing_id == {filing_id}"
            )
        )

    # -- reads -------------------------------------------------------------

    async def hybrid_retrieve(
        self,
        dense_embedding: list[float],
        query: str,
        top_k: int = 5,
        rrf_k: int = 60,
        cik: Optional[str] = None,
        section: Optional[str] = None,
        filing_year: Optional[str] = None,
    ) -> list[dict]:
        """Dense (semantic) + BM25 (lexical) search fused with RRF.

        `cik`/`section`/`filing_year` are pushed down as Milvus scalar filters.
        `filing_year` is matched as a prefix of `filing_date` ("YYYY-MM-DD"), so
        it restricts to filings submitted in that calendar year. Returns hit
        dicts with text, provenance, and a fused `score`.
        """
        expr = _and(
            f'cik == "{cik}"' if cik else None,
            f'section like "%{section}%"' if section else None,
            f'filing_date like "{filing_year}%"' if filing_year else None,
        )

        dense_req = AnnSearchRequest(
            data=[dense_embedding],
            anns_field="dense_embedding",
            param={"metric_type": "COSINE", "params": {"ef": 64}},
            limit=top_k * 2,
            expr=expr or "",
        )
        sparse_req = AnnSearchRequest(
            data=[query],
            anns_field="sparse_embedding",
            param={"metric_type": "BM25", "params": {"drop_ratio_search": 0.2}},
            limit=top_k * 2,
            expr=expr or "",
        )

        def _search(client: MilvusClient):
            return client.hybrid_search(
                collection_name=self._collection,
                reqs=[dense_req, sparse_req],
                ranker=RRFRanker(k=rrf_k),
                limit=top_k,
                output_fields=_OUTPUT_FIELDS,
            )

        results = await self._run(_search)
        return self._format_hits(results)

    async def dense_retrieve(
        self,
        dense_embedding: list[float],
        top_k: int = 5,
        cik: Optional[str] = None,
        section: Optional[str] = None,
    ) -> list[dict]:
        """Semantic-only search (no BM25). Useful when the query isn't natural
        language or BM25 noise hurts."""
        expr = _and(
            f'cik == "{cik}"' if cik else None,
            f'section like "%{section}%"' if section else None,
        )

        def _search(client: MilvusClient):
            return client.search(
                collection_name=self._collection,
                data=[dense_embedding],
                anns_field="dense_embedding",
                search_params={"metric_type": "COSINE", "params": {"ef": 64}},
                limit=top_k,
                output_fields=_OUTPUT_FIELDS,
                filter=expr or "",
            )

        results = await self._run(_search)
        return self._format_hits(results)

    @staticmethod
    def _format_hits(results) -> list[dict]:
        """Flatten Milvus's nested per-request results into hit dicts.

        `search`/`hybrid_search` return one result set per query vector; we send
        a single vector, so there is exactly one set to iterate.
        """
        hits: list[dict] = []
        for group in results:
            for hit in group:
                entity = hit.get("entity", hit)
                hits.append(
                    {
                        "chunk_id": entity.get("chunk_id"),
                        "filing_id": entity.get("filing_id"),
                        "cik": entity.get("cik", ""),
                        "section": entity.get("section", ""),
                        "section_title": entity.get("section_title", ""),
                        "text": entity.get("text", ""),
                        "accession_number": entity.get("accession_number", ""),
                        "filing_date": entity.get("filing_date", ""),
                        "token_count": entity.get("token_count", 0),
                        "score": hit.get("distance", 0.0),
                    }
                )
        return hits


_store: Optional[MilvusStore] = None


def get_milvus_store() -> MilvusStore:
    """Process-wide singleton store."""
    global _store
    if _store is None:
        _store = MilvusStore()
    return _store


async def init_milvus() -> None:
    """Ensure the filing_chunks collection exists. Idempotent; call at startup."""
    await get_milvus_store().init_collection()
