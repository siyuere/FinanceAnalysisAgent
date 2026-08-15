"""Pytest configuration and fixtures."""

import asyncio
from typing import Type

import pytest
import pytest_asyncio

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker

from agent.db.models import Base
from agent.llm.base import LLMProvider
from pydantic import BaseModel


@pytest_asyncio.fixture
async def test_db_session():
    """Create an in-memory SQLite database for testing."""
    # Use in-memory SQLite for faster tests
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async_session = async_sessionmaker(
        engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session() as session:
        yield session

    await engine.dispose()


class FakeLLMProvider:
    """Fake LLM provider for testing without API calls."""

    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Return a fake response."""
        return "This is a test response from the filing analysis agent."

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema: Type[BaseModel],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> BaseModel:
        """Return a fake structured response."""
        # Return a minimal valid instance of the schema
        try:
            # Try to create with minimal required fields
            if hasattr(schema, "__fields__"):
                fields = schema.__fields__
            else:
                fields = schema.model_fields

            kwargs = {}
            for field_name, field_info in fields.items():
                if field_info.is_required():
                    if field_name in ["value", "metric_name"]:
                        kwargs[field_name] = "test_value"
                    elif field_name == "fiscal_period":
                        kwargs[field_name] = "FY2023"
                    elif field_name == "source_section":
                        kwargs[field_name] = "Item 8"
                    elif field_name == "unit":
                        kwargs[field_name] = "USD"
                    elif field_name == "tools":
                        kwargs[field_name] = []
                    elif field_name == "reasoning":
                        kwargs[field_name] = "test"

            return schema(**kwargs)
        except Exception:
            # If we can't create it, return a minimal mock
            return schema()


@pytest.fixture
def fake_llm():
    """Provide a fake LLM provider."""
    return FakeLLMProvider()
