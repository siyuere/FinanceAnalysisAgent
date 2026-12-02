"""Routing tests: the graph runs only planned tools and refuses on no evidence."""

import pytest

import agent.graph.build as build
from agent.graph.build import run_query
from agent.schemas.plan import ToolPlan


class ScriptedLLM:
    """Planner returns a fixed plan; synthesis calls are counted."""

    def __init__(self, tools: list[dict]):
        self.plan = ToolPlan(reasoning="scripted", tools=tools)
        self.synthesis_calls = 0

    async def complete(self, messages, temperature=0.7, max_tokens=2048):
        self.synthesis_calls += 1
        return "synthesized answer"

    async def complete_structured(self, messages, schema, temperature=0.7, max_tokens=2048):
        assert schema is ToolPlan, "extract should not run in these tests"
        return self.plan


@pytest.fixture
def calls(monkeypatch):
    """Stub the tools and record which ran; tests set what retrieve/memory return."""
    ran = {"names": [], "chunks": [], "facts": []}

    async def fake_retrieve(**kwargs):
        ran["names"].append("retrieve")
        return {"status": "success", "chunks": ran["chunks"]}

    async def fake_memory(**kwargs):
        ran["names"].append("memory_lookup")
        return {"status": "success", "result_count": len(ran["facts"]), "results": ran["facts"]}

    async def fake_verified(**kwargs):
        return {"status": "success", "result_count": 0, "results": []}

    monkeypatch.setattr(build, "retrieve_tool", fake_retrieve)
    monkeypatch.setattr(build, "memory_lookup_tool", fake_memory)
    monkeypatch.setattr(build, "verified_lookup_tool", fake_verified)
    return ran


CHUNK = {"text": "Cloud competition is intense.", "section": "Item 1A", "ticker": "MSFT"}
FACT = {"concept": "total_revenue", "value": 100, "unit": "USD", "fiscal_period": "FY2025"}


@pytest.mark.asyncio
async def test_runs_only_planned_tools(test_db_session, calls):
    calls["facts"] = [FACT]
    llm = ScriptedLLM([{"name": "memory_lookup", "args": {"company": "AAPL", "metric": "revenue"}}])

    result = await run_query("Apple revenue?", test_db_session, llm)

    assert calls["names"] == ["memory_lookup"]
    assert result["answer"] == "synthesized answer"


@pytest.mark.asyncio
async def test_empty_retrieval_goes_to_no_data(test_db_session, calls):
    llm = ScriptedLLM([
        {"name": "retrieve", "args": {"company": "MSFT", "query": "cloud risks"}},
        {"name": "extract", "args": {"metric": "cloud revenue"}},
    ])

    result = await run_query("What risks does Microsoft cite around cloud?", test_db_session, llm)

    assert calls["names"] == ["retrieve"]  # extract skipped: nothing to extract from
    assert llm.synthesis_calls == 0
    assert "for MSFT" in result["answer"]
    assert result["citations"] == []


@pytest.mark.asyncio
async def test_retrieval_hit_synthesizes(test_db_session, calls):
    calls["chunks"] = [CHUNK]
    llm = ScriptedLLM([{"name": "retrieve", "args": {"company": "MSFT", "query": "cloud risks"}}])

    result = await run_query("What risks does Microsoft cite around cloud?", test_db_session, llm)

    assert llm.synthesis_calls == 1
    assert result["answer"] == "synthesized answer"


@pytest.mark.asyncio
async def test_empty_plan_goes_to_no_data(test_db_session, calls):
    llm = ScriptedLLM([])

    result = await run_query("Anything?", test_db_session, llm)

    assert calls["names"] == []
    assert llm.synthesis_calls == 0
    assert result["answer"].startswith("No information")


@pytest.mark.asyncio
async def test_guessed_compute_inputs_are_not_evidence(test_db_session, calls):
    llm = ScriptedLLM([
        {"name": "memory_lookup", "args": {"company": "AAPL", "metric": "revenue"}},
        {"name": "compute", "args": {"operation": "growth_rate", "values": [123, 100]}},
    ])

    result = await run_query("Apple revenue growth?", test_db_session, llm)

    assert llm.synthesis_calls == 0
    assert result["answer"].startswith("No information")
