"""Unit tests for the outer chat agent's streaming loop (stubbed Gemini client)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import types

from agent.chat import outer_agent
from agent.chat.outer_agent import stream_chat


def _text_chunk(text: str):
    part = types.Part(text=text)
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))]
    )


def _function_call_chunk(name: str, args: dict):
    part = types.Part(function_call=types.FunctionCall(name=name, args=args))
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))]
    )


class _FakeStreams:
    """Returns one scripted stream (list of chunks) per generate call."""

    def __init__(self, turns: list[list]):
        self.turns = turns
        self.calls = 0

    async def generate_content_stream(self, **kwargs):
        chunks = self.turns[self.calls]
        self.calls += 1

        async def gen():
            for chunk in chunks:
                yield chunk

        return gen()


def _provider_with(turns: list[list]):
    fake = _FakeStreams(turns)
    models = SimpleNamespace(generate_content_stream=fake.generate_content_stream)
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return SimpleNamespace(client=client), fake


async def _collect(provider):
    events = []
    async for event in stream_chat([{"role": "user", "content": "hi"}], provider):
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_text_only_turn_yields_only_content():
    provider, fake = _provider_with([[_text_chunk("Hello"), _text_chunk(" there")]])

    events = await _collect(provider)

    assert [e["type"] for e in events] == ["content", "content"]
    assert "".join(e["content"] for e in events) == "Hello there"
    assert fake.calls == 1


@pytest.mark.asyncio
async def test_tool_turn_yields_status_content_citations():
    provider, fake = _provider_with(
        [
            [_function_call_chunk("query_sec_filings", {"question": "AAPL risks?"})],
            [_text_chunk("Apple faces supply chain risks.")],
        ]
    )
    citations = [{"company": "AAPL", "section": "Item 1A"}]

    async def fake_tool(question, ctx, llm_provider):
        assert question == "AAPL risks?"
        ctx.citations = citations
        return "tool answer"

    with patch.object(outer_agent, "run_filings_tool", fake_tool):
        events = await _collect(provider)

    assert [e["type"] for e in events] == ["status", "content", "citations"]
    assert events[-1]["citations"] == citations
    assert fake.calls == 2


@pytest.mark.asyncio
async def test_tool_turns_are_capped():
    # Model asks for the tool every turn; loop must stop and force a final answer.
    tool_turn = [_function_call_chunk("query_sec_filings", {"question": "q"})]
    final_turn = [_text_chunk("Final answer.")]
    provider, fake = _provider_with(
        [tool_turn, tool_turn, tool_turn, final_turn, final_turn]
    )

    async def fake_tool(question, ctx, llm_provider):
        return "tool answer"

    with patch.object(outer_agent, "run_filings_tool", fake_tool):
        events = await _collect(provider)

    # MAX_TOOL_TURNS tool rounds + one forced no-tools turn.
    assert fake.calls == outer_agent.MAX_TOOL_TURNS + 1
    assert sum(1 for e in events if e["type"] == "status") == outer_agent.MAX_TOOL_TURNS
    assert events[-1] == {"type": "content", "content": "Final answer."}
