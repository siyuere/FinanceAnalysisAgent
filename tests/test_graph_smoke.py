"""Smoke tests for the LangGraph agent."""

import pytest

from agent.graph.build import build_graph
from agent.graph.state import AgentState
from tests.conftest import FakeLLMProvider


@pytest.mark.asyncio
async def test_graph_compiles(test_db_session, fake_llm):
    """Test that the graph can be built and compiled."""
    graph = build_graph(test_db_session, fake_llm)
    assert graph is not None


@pytest.mark.asyncio
async def test_agent_state_initialization():
    """Test AgentState can be created."""
    state = AgentState(
        messages=[{"role": "user", "content": "What is the revenue?"}],
        query="What is the revenue?",
    )

    # LangGraph states are dict-like
    assert state.get("query") == "What is the revenue?"
    assert len(state.get("messages", [])) == 1


@pytest.mark.asyncio
async def test_agent_state_with_results():
    """Test AgentState with various fields."""
    state = AgentState(
        messages=[{"role": "user", "content": "test"}],
        query="test query",
        retrieved_chunks=[
            {
                "id": 1,
                "text": "Revenue was $100M",
                "section": "Item 8",
                "filing_date": "2023-02-15",
            }
        ],
        extractions=[
            {
                "status": "success",
                "metric": "Revenue",
                "value": "100",
                "unit": "millions",
            }
        ],
        computed_values={"growth_rate": 0.15},
    )

    # LangGraph states are dict-like
    assert len(state.get("retrieved_chunks", [])) == 1
    assert len(state.get("extractions", [])) == 1
    assert "growth_rate" in state.get("computed_values", {})


@pytest.mark.asyncio
async def test_planner_node_simple(test_db_session, fake_llm):
    """Test planner node produces a tool plan."""
    from agent.graph.nodes import planner_node

    state = AgentState(
        messages=[{"role": "user", "content": "What is Apple's revenue?"}],
        query="What is Apple's revenue?",
    )

    result = await planner_node(state, fake_llm)

    assert "reasoning" in result
    assert "tool_plan" in result or "error" in result
