"""Database session management."""

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

from agent.config import settings


engine = create_async_engine(
    settings.database_url,
    echo=False,
    pool_size=20,
    max_overflow=10,
    pool_pre_ping=True,
)

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Get an async database session."""
    async with async_session_factory() as session:
        yield session


async def init_db():
    """Initialize the database (create tables)."""
    from sqlalchemy import text

    from agent.db.models import Base

    async with engine.begin() as conn:
        # pgvector's VECTOR type requires the extension to exist before any
        # table that uses it is created.
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        # Indexes for the pgvector retrieval backend. Raw SQL with IF NOT EXISTS
        # (rather than model-level Index objects) so they are added to databases
        # whose tables predate them — create_all never alters existing tables.
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_chunk_embedding_hnsw "
            "ON chunks USING hnsw (embedding vector_cosine_ops)"
        ))
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_chunk_text_fts "
            "ON chunks USING gin (to_tsvector('english'::regconfig, text))"
        ))


async def close_db():
    """Close the database engine."""
    await engine.dispose()
