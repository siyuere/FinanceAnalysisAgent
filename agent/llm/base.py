"""LLM provider abstraction."""

from typing import Protocol, Type, TypeVar
from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMProvider(Protocol):
    """Protocol for LLM implementations."""

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Generate a text completion.

        Args:
            messages: List of messages in OpenAI format
            model: Optional model override (defaults to provider's configured model)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text
        """
        ...

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema: Type[SchemaT],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> SchemaT:
        """Generate a structured completion (JSON validated against schema).

        Args:
            messages: List of messages in OpenAI format
            schema: Pydantic model to validate/parse response against
            model: Optional model override (defaults to provider's configured model)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Parsed instance of schema
        """
        ...
