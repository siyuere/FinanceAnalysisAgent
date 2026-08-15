"""LangGraph agent state definition."""

from typing import Any

from langgraph.graph import MessagesState


class AgentState(MessagesState, total=False):
    """Extended state for the filing analysis agent.

    Declared ``total=False`` so the fields below are optional — LangGraph nodes
    populate them incrementally, returning partial state updates.

    Built on LangGraph's MessagesState which provides:
    - messages: list of messages (with automatic token/summary condensing)
    - state dict for arbitrary data

    This extends it with filing-analysis-specific fields.
    """

    # Main query/question
    query: str

    # Planner output
    reasoning: str
    tool_plan: list[dict]

    # Retrieved context
    retrieved_chunks: list[dict]

    # Extractions in progress
    extractions: list[dict]

    # Computations
    computed_values: dict[str, Any]

    # Memory lookups (verified facts)
    memory_results: list[dict]

    # Tool execution results
    tool_results: list[dict]

    # Final synthesis
    answer: str
    answer_citations: list[dict]

    # Error tracking
    errors: list[str]
