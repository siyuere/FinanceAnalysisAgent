"""SQLAlchemy models for the filing analysis agent."""

from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, Text, Boolean, Index
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from pgvector.sqlalchemy import Vector


class Base(DeclarativeBase):
    """Base class for all models."""

    pass


class Company(Base):
    """Public company."""

    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    cik: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    ticker: Mapped[str] = mapped_column(String(10), index=True)
    name: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class Filing(Base):
    """SEC filing (10-K, 10-Q, etc.)."""

    __tablename__ = "filings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_id: Mapped[int] = mapped_column(Integer, index=True)
    cik: Mapped[str] = mapped_column(String(20), index=True)
    accession_number: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    form_type: Mapped[str] = mapped_column(String(20), index=True)
    filing_date: Mapped[str] = mapped_column(String(10), index=True)
    period_end_date: Mapped[str] = mapped_column(String(10), index=True)
    raw_text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Chunk(Base):
    """Section-aware chunk of a filing."""

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filing_id: Mapped[int] = mapped_column(Integer, index=True)
    section: Mapped[str] = mapped_column(String(100), index=True)
    section_title: Mapped[str] = mapped_column(String(255))
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list] = mapped_column(Vector(384), nullable=True)
    token_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_chunk_filing_section", "filing_id", "section"),
    )


class XBRLFact(Base):
    """Machine-readable XBRL fact from SEC."""

    __tablename__ = "xbrl_facts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_id: Mapped[int] = mapped_column(Integer, index=True)
    cik: Mapped[str] = mapped_column(String(20), index=True)
    concept: Mapped[str] = mapped_column(String(500), index=True)
    value: Mapped[str] = mapped_column(String(255))
    unit: Mapped[str] = mapped_column(String(50), nullable=True)
    fiscal_period: Mapped[str] = mapped_column(String(20), index=True)
    context_id: Mapped[str] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_xbrl_company_concept", "cik", "concept"),
        Index("idx_xbrl_company_period", "cik", "fiscal_period"),
    )


class VerifiedFact(Base):
    """Human-verified extraction with provenance."""

    __tablename__ = "verified_facts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_id: Mapped[int] = mapped_column(Integer, index=True)
    cik: Mapped[str] = mapped_column(String(20), index=True)
    metric: Mapped[str] = mapped_column(String(255))
    value: Mapped[str] = mapped_column(String(255))
    unit: Mapped[str] = mapped_column(String(50), nullable=True)
    fiscal_period: Mapped[str] = mapped_column(String(20), index=True)
    filing_id: Mapped[int] = mapped_column(Integer, nullable=True)
    source_section: Mapped[str] = mapped_column(String(100), nullable=True)
    metric_embedding: Mapped[list] = mapped_column(Vector(384), nullable=True)
    verification_status: Mapped[str] = mapped_column(String(20), default="approved")
    verified_by: Mapped[str] = mapped_column(String(255), nullable=True)
    verified_at: Mapped[datetime] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_verified_company_period", "cik", "fiscal_period"),
        Index("idx_verified_company_metric", "cik", "metric"),
    )


class ReviewQueueItem(Base):
    """Low-confidence extraction awaiting human review."""

    __tablename__ = "review_queue"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filing_id: Mapped[int] = mapped_column(Integer, index=True)
    metric: Mapped[str] = mapped_column(String(255))
    extracted_value: Mapped[str] = mapped_column(String(255))
    confidence_score: Mapped[float] = mapped_column(Float, nullable=True)
    failure_reason: Mapped[str] = mapped_column(String(100))
    extraction_context: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    reviewed_by: Mapped[str] = mapped_column(String(255), nullable=True)
    review_comment: Mapped[str] = mapped_column(Text, nullable=True)
    approved_value: Mapped[str] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime, nullable=True)
