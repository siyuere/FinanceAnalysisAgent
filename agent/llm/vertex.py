"""GCP Vertex AI (Gemini) LLM provider."""

import json
from typing import Any, Type

from google.genai import types
from pydantic import ValidationError

from agent.config import settings
from agent.graph.debug import dbg
from agent.llm.base import SchemaT


def _to_gemini_contents(
    messages: list[dict[str, str]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert OpenAI-style messages to Gemini contents.

    Collects any ``system`` messages into a single system instruction and maps
    ``assistant`` -> ``model`` (Gemini uses ``user``/``model`` roles).
    """
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            system_parts.append(msg["content"])
            continue
        gemini_role = "model" if role == "assistant" else "user"
        contents.append({"role": gemini_role, "parts": [{"text": msg["content"]}]})
    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


class VertexProvider:
    """Vertex AI Gemini implementation."""

    def __init__(self):
        """Initialize Vertex provider with Application Default Credentials."""
        try:
            from google import genai
        except ImportError:
            raise ImportError("google-genai not installed. Install with: pip install google-genai")

        if not settings.gcp_project_id:
            raise ValueError("GCP_PROJECT_ID must be set in environment")

        self.project_id = settings.gcp_project_id
        self.location = settings.gcp_location
        self.client = genai.Client(
            vertexai=True,  # Route through Vertex AI using Application Default Credentials
            project=self.project_id,
            location=self.location,
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Generate a text completion."""
        model = model or settings.gemini_synthesis_model

        system_instruction, contents = _to_gemini_contents(messages)

        try:
            response = self.client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    system_instruction=system_instruction,
                    # gemini-2.5-flash spends "thinking" tokens against the output
                    # budget; disable it so synthesis text isn't starved/truncated. 
                    # can change the model later.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            candidate = response.candidates[0] if response.candidates else None
            dbg(
                "vertex.complete",
                model=model,
                finish_reason=str(getattr(candidate, "finish_reason", None)),
                usage=str(response.usage_metadata),
            )
            if response.text is None:
                raise RuntimeError("Vertex API returned no text (empty or blocked response)")
            return response.text
        except Exception as e:
            raise RuntimeError(f"Vertex API error: {e}")

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema: Type[SchemaT],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        max_retries: int = 3,
    ) -> SchemaT:
        """Generate a structured completion with retries on validation failure."""
        model = model or settings.gemini_extraction_model

        # Build system message with schema instructions
        schema_json = schema.model_json_schema()
        system_msg = f"""You must respond with a valid JSON object matching this schema:
{json.dumps(schema_json, indent=2)}

CRITICAL: Return ONLY the JSON object, no markdown, no explanation. The response must be valid JSON."""

        messages_with_schema = [
            {"role": "system", "content": system_msg},
            *messages,
        ]

        text = ""  # Initialize to handle cases where response fails
        for attempt in range(max_retries):
            try:
                system_instruction, contents = _to_gemini_contents(messages_with_schema)
                response = self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                        response_mime_type="application/json",
                        system_instruction=system_instruction,
                    ),
                )

                candidate = response.candidates[0] if response.candidates else None
                dbg(
                    "vertex.complete_structured",
                    model=model,
                    attempt=attempt,
                    finish_reason=str(getattr(candidate, "finish_reason", None)),
                    usage=str(response.usage_metadata),
                )
                if response.text is None:
                    raise RuntimeError("Vertex API returned no text (empty or blocked response)")
                text = response.text.strip()

                # Try to parse as JSON
                parsed = json.loads(text)
                validated = schema(**parsed)
                return validated

            except ValidationError as e:
                if attempt < max_retries - 1:
                    # Append error context for retry
                    messages_with_schema.append(
                        {
                            "role": "assistant",
                            "content": text,
                        }
                    )
                    messages_with_schema.append(
                        {
                            "role": "user",
                            "content": f"Invalid response. Validation error: {e}\n\nPlease fix and retry.",
                        }
                    )
                else:
                    raise
            except (json.JSONDecodeError, Exception) as e:
                if attempt < max_retries - 1:
                    messages_with_schema.append(
                        {
                            "role": "user",
                            "content": f"Failed to parse JSON: {e}\n\nPlease return valid JSON matching the schema.",
                        }
                    )
                else:
                    raise RuntimeError(f"Failed to get valid JSON after {max_retries} attempts: {e}")

        raise RuntimeError(f"Failed to get valid structured response after {max_retries} attempts")
