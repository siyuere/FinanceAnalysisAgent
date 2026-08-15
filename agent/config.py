"""Configuration management."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    # Database
    database_url: str = "postgresql+asyncpg://filing_agent:filing_agent@localhost:5432/filings"

    # SEC EDGAR
    edgar_user_agent: str = "Siyue Yu yusiyue2@gmail.com"
    edgar_rate_limit: float = 10.0  # requests per second

    # GCP Vertex AI
    gcp_project_id: str  # required — set in .env, no baked-in default
    gcp_location: str = "us-central1"
    gemini_extraction_model: str = "gemini-2.5-flash"
    gemini_synthesis_model: str = "gemini-2.5-flash"
    gemini_chat_model: str = "gemini-2.5-flash"  # outer conversational agent

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384  # dimension of `embedding_model` output

    # Milvus (vector store for filing chunks)
    # For local dev without a server, set milvus_uri to a file path (Milvus
    # Lite), e.g. "./milvus.db". For a server, use "http://host:19530".
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""  # user:password or API key; empty for local
    milvus_collection: str = "filing_chunks"
    milvus_timeout: float = 30.0

    # Scheduled ingestion
    # Comma-separated tickers the `scheduled-ingest` CLI command refreshes when
    # no --tickers option is given (e.g. "AAPL,MSFT,NVDA").
    scheduled_tickers: str = ""

    # LangGraph
    langraph_thread_id: str = "default-thread"

    # Human-in-the-loop review
    # Extractions with confidence below this threshold are routed to the
    # review_queue for human triage.
    review_confidence_threshold: float = 0.7

    # Evaluation harness
    # Relative tolerance for numeric extraction-vs-XBRL comparisons (0.01 = 1%).
    eval_tolerance: float = 0.01

    # Application
    log_level: str = "INFO"


def get_settings() -> Settings:
    """Get application settings."""
    # Fields without defaults (e.g. gcp_project_id) are populated from the
    # environment / .env by pydantic-settings, which pyright can't see.
    return Settings()  # type: ignore[call-arg]


settings = get_settings()
