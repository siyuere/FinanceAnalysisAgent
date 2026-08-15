"""Build and wire the LangGraph state machine."""

import asyncio
from typing import Optional

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.config import settings
from agent.db.models import Company
from agent.graph.debug import dbg
from agent.graph.state import AgentState
from agent.graph.nodes import planner_node, synthesis_node
from agent.graph.tools import (
    retrieve_tool,
    extract_tool,
    memory_lookup_tool,
    verified_lookup_tool,
    compute_tool,
)
from agent.llm.base import LLMProvider
from agent.memory.review_queue import ReviewQueueStore


async def _resolve_cik(
    session: AsyncSession,
    cik: Optional[str] = None,
    company: Optional[str] = None,
) -> str:
    """Resolve a company CIK for a fact lookup.

    Tries, in order: an explicit CIK; a ticker/name hint matched against the
    companies table; and finally, if the DB holds exactly one company, that one
    (so a single-company DB "just works" without the planner naming it).
    """
    if cik:
        return cik

    if company:
        hint = company.strip()
        stmt = select(Company.cik).where(
            (func.upper(Company.ticker) == hint.upper())
            | (Company.name.ilike(f"%{hint}%"))
        ).limit(1)
        found = (await session.execute(stmt)).scalars().first()
        if found:
            return found

    # Fall back to the sole company if there's no ambiguity.
    only = (await session.execute(select(Company.cik).limit(2))).scalars().all()
    if len(only) == 1:
        return only[0]

    return ""


def build_graph(db_session: AsyncSession, llm_provider: LLMProvider):
    """Build the LangGraph state graph.

    Args:
        db_session: Database session for tool access
        llm_provider: LLM provider instance

    Returns:
        Compiled StateGraph
    """
    graph = StateGraph(AgentState)

    # Define nodes
    async def plan_step(state: AgentState):
        """Planning step."""
        result = await planner_node(state, llm_provider)
        return {
            "reasoning": result.get("reasoning"),
            "tool_plan": result.get("tool_plan", []),
        }

    async def retrieve_step(state: AgentState):
        """Retrieve step: execute retrieve tools."""
        tool_plan = state.get("tool_plan", [])
        results = []

        for tool_call in tool_plan:
            if tool_call.get("name") == "retrieve":
                args = tool_call.get("args", {})
                # Scope retrieval to the company the planner named. The planner
                # passes a ticker/name; resolve it to a CIK (empty -> no filter).
                cik = await _resolve_cik(
                    db_session,
                    cik=args.get("cik"),
                    company=args.get("company") or args.get("ticker"),
                )
                result = await retrieve_tool(
                    session=db_session,
                    query=args.get("query", ""),
                    company_cik=cik or None,
                    section_filter=args.get("section_filter"),
                    fiscal_period=args.get("fiscal_period"),
                    top_k=args.get("top_k", 5),
                )
                results.append(result)

        chunks = results[0].get("chunks", []) if results else []
        dbg(
            "retrieve",
            calls=sum(1 for tc in tool_plan if tc.get("name") == "retrieve"),
            company_cik=results[0].get("company_cik") if results else None,
            filing_year=results[0].get("filing_year") if results else None,
            chunk_count=len(chunks),
            top=[
                {"section": c.get("section"), "score": round(c.get("score", 0), 3)}
                for c in chunks[:5]
            ],
        )
        return {
            "retrieved_chunks": chunks,
            "tool_results": state.get("tool_results", []) + results,
        }

    async def extract_step(state: AgentState):
        """Extract step: execute extract tools."""
        tool_plan = state.get("tool_plan", [])
        results = []

        for tool_call in tool_plan:
            if tool_call.get("name") == "extract":
                args = tool_call.get("args", {})

                # Get context from retrieved chunks
                chunks = state.get("retrieved_chunks", [])
                context = "\n".join([c.get("text", "") for c in chunks[:3]])

                result = await extract_tool(
                    session=db_session,
                    metric=args.get("metric", ""),
                    context=context,
                    llm_provider=llm_provider,
                )
                results.append(result)

                # Route low-confidence extractions to the human review queue.
                # Best-effort: a queue-write failure must never break the query.
                confidence = result.get("confidence")
                if (
                    result.get("status") == "success"
                    and confidence is not None
                    and confidence < settings.review_confidence_threshold
                ):
                    try:
                        await ReviewQueueStore.enqueue(
                            session=db_session,
                            filing_id=chunks[0].get("filing_id") if chunks else None,
                            metric=result.get("metric", ""),
                            extracted_value=str(result.get("value")),
                            failure_reason="low_confidence",
                            confidence_score=confidence,
                            extraction_context=context[:2000],
                        )
                        dbg("review.enqueue", metric=result.get("metric"), confidence=confidence)
                    except Exception as e:  # pragma: no cover - defensive
                        dbg("review.enqueue_failed", error=str(e))

        if results:
            dbg("extract", extractions=results)
        return {
            "extractions": results,
            "tool_results": state.get("tool_results", []) + results,
        }

    async def memory_step(state: AgentState):
        """Memory lookup step: resolve the company, then fetch exact figures."""
        tool_plan = state.get("tool_plan", [])
        results = []

        for tool_call in tool_plan:
            if tool_call.get("name") == "memory_lookup":
                args = tool_call.get("args", {})
                cik = await _resolve_cik(
                    db_session,
                    cik=args.get("cik"),
                    company=args.get("company") or args.get("ticker"),
                )
                metric = args.get("metric", "")
                fiscal_period = args.get("fiscal_period")

                # Prefer human-verified facts: check verified memory first, then
                # fall back to raw xbrl_facts. Verified results go first in the
                # list so synthesis surfaces them ahead of the xbrl figures.
                verified = await verified_lookup_tool(
                    session=db_session,
                    cik=cik,
                    metric=metric,
                    fiscal_period=fiscal_period,
                )
                if verified.get("status") == "success" and verified.get("result_count"):
                    results.append(verified)

                result = await memory_lookup_tool(
                    session=db_session,
                    cik=cik,
                    metric=metric,
                    fiscal_period=fiscal_period,
                )
                dbg(
                    "memory_lookup",
                    company=args.get("company") or args.get("ticker"),
                    resolved_cik=cik or "(none)",
                    metric=metric,
                    fiscal_period=fiscal_period,
                    verified_hits=verified.get("result_count", 0),
                    status=result.get("status"),
                    results=result.get("results", result.get("error")),
                )
                results.append(result)

        return {
            "memory_results": results,
            "tool_results": state.get("tool_results", []) + results,
        }

    async def compute_step(state: AgentState):
        """Compute step: execute compute tools."""
        tool_plan = state.get("tool_plan", [])
        results = {}

        for tool_call in tool_plan:
            if tool_call.get("name") == "compute":
                args = tool_call.get("args", {})
                result = await compute_tool(
                    operation=args.get("operation", ""),
                    values=args.get("values", []),
                )
                if result.get("status") == "success":
                    results[args.get("operation", "")] = result.get("result")

        if results:
            dbg("compute", computed=results)
        return {
            "computed_values": results,
            "tool_results": state.get("tool_results", []) + [
                r for r in (
                    compute_tool(op, vals) for op, vals in results.items()
                ) if r
            ],
        }

    async def synthesize_step(state: AgentState):
        """Final synthesis step."""
        result = await synthesis_node(state, llm_provider)
        return {
            "answer": result.get("answer", ""),
            "answer_citations": result.get("citations", []),
        }

    # Add nodes
    graph.add_node("plan", plan_step)
    graph.add_node("retrieve", retrieve_step)
    graph.add_node("memory", memory_step)
    graph.add_node("extract", extract_step)
    graph.add_node("compute", compute_step)
    graph.add_node("synthesize", synthesize_step)

    # Define routing
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "memory")
    graph.add_edge("memory", "extract")
    graph.add_edge("extract", "compute")
    graph.add_edge("compute", "synthesize")
    graph.add_edge("synthesize", END)

    # Set entry point
    graph.set_entry_point("plan")

    # Compile
    compiled = graph.compile()
    return compiled


async def run_query(
    query: str,
    db_session: AsyncSession,
    llm_provider: LLMProvider,
    thread_id: Optional[str] = None,
) -> dict:
    """Run a query through the agent graph.

    Args:
        query: User query
        db_session: Database session
        llm_provider: LLM provider
        thread_id: Optional thread ID for checkpointing

    Returns:
        Final state with answer and citations
    """
    graph = build_graph(db_session, llm_provider)

    initial_state = AgentState(
        messages=[HumanMessage(content=query)],
        query=query,
    )

    final_state = await graph.ainvoke(initial_state)

    return {
        "query": query,
        "answer": final_state.get("answer", ""),
        "citations": final_state.get("answer_citations", []),
        # Exposed for the faithfulness eval: the judge scores the answer
        # against exactly the context the agent retrieved.
        "retrieved_chunks": final_state.get("retrieved_chunks", []),
        "errors": final_state.get("errors", []),
    }
