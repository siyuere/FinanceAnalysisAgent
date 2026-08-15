"""Ingestion module."""

from agent.ingestion.parser import parse_filing, FilingChunk
from agent.ingestion.pipeline import ingest_company_filings

__all__ = ["parse_filing", "FilingChunk", "ingest_company_filings"]
