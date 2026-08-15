"""Agent nodes: planner and synthesis."""

from datetime import date
from typing import Any

from agent.graph.debug import dbg
from agent.graph.state import AgentState
from agent.llm.base import LLMProvider
from agent.schemas.plan import ToolPlan


async def planner_node(state: AgentState, llm_provider: LLMProvider) -> dict[str, Any]:
    """Planner node: decompose question and produce tool call plan.

    Args:
        state: Current agent state
        llm_provider: LLM provider for planning

    Returns:
        Dict with tool plan
    """
    query = state.get("query") or state["messages"][-1].content

    system = f"""You are an expert financial analyst helping answer questions about SEC filings.

Today's date is {date.today().isoformat()}. Resolve relative time references in the
question against it — e.g. "this year" is the current calendar year, "last year" is the
prior one — and express the result as a fiscal period like "FY2025". Do not guess a year.

Your role is to decompose the user's question into a sequence of tool calls.

Available tools:
1. retrieve: Semantic search over filing prose (risk factors, MD&A, business). Use for qualitative questions.
2. memory_lookup: Look up EXACT reported figures from the structured financial-facts store. ALWAYS prefer this for any numeric metric (revenue, net income, assets, cash flow, EPS, etc.) instead of extracting from prose.
3. extract: Extract a figure from retrieved prose. Only a fallback when memory_lookup can't provide the number.
4. compute: Calculate derived metrics (growth rates, ratios, etc.) from figures you already have.

The financial-facts store uses snake_case concept names from income/balance/cash statements, e.g.:
  total_revenue, total_gross_profit, total_operating_income, net_income, basic_eps, diluted_eps,
  total_assets, total_liabilities, total_equity, cash_and_equivalents,
  net_cash_from_operating_activities, net_cash_from_investing_activities, net_cash_from_financing_activities.
For memory_lookup, pass a natural metric phrase (e.g. "revenue", "net income") — it is matched to these.
Periods look like "FY2024". Pass "company" as the STOCK TICKER SYMBOL, not the company name
(e.g. "AAPL" for Apple, "MSFT" for Microsoft) — map the company in the question to its ticker.

ALWAYS pass "company" to retrieve when the question names a company — otherwise results
mix in other companies' filings. For retrieve, only pass "fiscal_period" when the user
explicitly names a specific year; for relative references like "this year", omit it —
the latest risk disclosures usually live in the most recent annual report, which may
have been filed in the prior calendar year.

For retrieve, pass "section_filter" when the question maps to a standard filing section:
"Item 1A" for risk factors, "Item 7" for MD&A (management's discussion of results),
"Item 1" for business description, "Item 3" for legal proceedings. Omit it when the
question doesn't clearly map to one section.

Respond with a JSON object:
{{
    "reasoning": "Brief explanation of your approach",
    "tools": [
        {{"name": "memory_lookup", "args": {{"company": "AAPL", "metric": "total revenue", "fiscal_period": "FY2024"}}}},
        {{"name": "retrieve", "args": {{"company": "AAPL", "query": "risk factors supply chain", "section_filter": "Item 1A", "top_k": 5}}}},
        {{"name": "compute", "args": {{"operation": "growth_rate", "values": [123, 100]}}}}
    ]
}}
"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"User question: {query}"},
    ]

    dbg("planner", query=query)
    try:
        # Planning must be deterministic — a stochastic plan means the same
        # question sometimes retrieves, sometimes looks up facts, sometimes
        # neither. Pin the temperature low. Structured output validates the
        # plan shape and tool names against the ToolPlan schema (with retries)
        # instead of regex-parsing free-form JSON.
        plan = await llm_provider.complete_structured(
            messages=messages, schema=ToolPlan, temperature=0.0
        )

        tool_plan = [t.model_dump() for t in plan.tools]
        dbg("planner.plan", reasoning=plan.reasoning, tool_plan=tool_plan)
        return {
            "reasoning": plan.reasoning,
            "tool_plan": tool_plan,
        }
    except Exception as e:
        dbg("planner.error", error=str(e))
        return {
            "reasoning": "Error during planning",
            "tool_plan": [],
            "error": str(e),
        }


async def synthesis_node(state: AgentState, llm_provider: LLMProvider) -> dict[str, Any]:
    """Synthesis node: produce final answer with citations.

    Args:
        state: Current agent state with all tool results
        llm_provider: LLM provider for synthesis

    Returns:
        Dict with final answer and citations
    """
    query = state.get("query") or "Question"
    chunks = state.get("retrieved_chunks", [])
    extractions = state.get("extractions", [])
    computed = state.get("computed_values", {})
    memory_results = state.get("memory_results", [])

    # Build context from all sources
    context_parts = []

    # Exact reported figures from the structured financial-facts store. These
    # are authoritative (straight from the filings' statements), so surface them
    # first and instruct the model to prefer them over prose-derived numbers.
    fact_lines = []
    for mem in memory_results:
        if mem.get("status") == "success":
            for fact in mem.get("results", []):
                fact_lines.append(
                    f"- {fact.get('concept')}: {fact.get('value')} "
                    f"{fact.get('unit')} ({fact.get('fiscal_period')})"
                )
    if fact_lines:
        context_parts.append("### Reported Figures (authoritative, from filings):")
        context_parts.extend(fact_lines)
        context_parts.append("")

    if chunks:
        context_parts.append("### Retrieved Filing Sections:")
        for i, chunk in enumerate(chunks[:3], 1):
            # Label each excerpt with its company so the model doesn't
            # attribute one company's disclosures to another.
            ticker = chunk.get("ticker") or ""
            label = f"{ticker} · {chunk.get('section', 'Unknown')}" if ticker else chunk.get("section", "Unknown")
            context_parts.append(
                f"{i}. [{label}] "
                f"from {chunk.get('filing_date', 'Unknown')}: "
                f"{chunk.get('text', '')[:200]}..."
            )

    if extractions:
        context_parts.append("\n### Extracted Figures:")
        for ext in extractions:
            if ext.get("status") == "success":
                context_parts.append(
                    f"- {ext.get('metric')}: {ext.get('value')} {ext.get('unit')} "
                    f"({ext.get('fiscal_period')})"
                )

    if computed:
        context_parts.append("\n### Computed Metrics:")
        for name, value in computed.items():
            context_parts.append(f"- {name}: {value}")

    context = "\n".join(context_parts)
    dbg(
        "synthesis.context",
        facts=len(fact_lines),
        chunks=len(chunks),
        extractions=len(extractions),
        computed=len(computed),
        context=context or "(empty)",
    )

    system = """You are a financial analyst synthesizing information from SEC filings.
Produce a clear, concise answer to the user's question based on the provided context.
When the context includes "Reported Figures", treat those as authoritative and cite
the exact numbers and fiscal periods — do not round or paraphrase figures away.
Filing sections are labeled with the company's ticker (e.g. [AAPL · Item 1A]).
Only attribute information to the company it came from; if a section belongs to a
different company than the one asked about, do not present it as that company's —
either exclude it or explicitly note the mismatch.
If information is uncertain, indicate the confidence level.
Include citations to the source sections."""

    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": f"""Question: {query}

Available context:
{context}

Provide a comprehensive answer based on this context.""",
        },
    ]

    try:
        answer = await llm_provider.complete(
            messages=messages,
            max_tokens=1024,
        )
        dbg("synthesis.answer", answer=answer)

        # Extract citations from context
        citations = []
        for chunk in chunks[:3]:
            citations.append({
                "company": chunk.get("ticker", ""),
                "section": chunk.get("section", "Unknown"),
                "filing_date": chunk.get("filing_date", "Unknown"),
                "accession_number": chunk.get("accession_number", "Unknown"),
            })

        return {
            "answer": answer,
            "citations": citations,
        }
    except Exception as e:
        return {
            "answer": f"Error generating answer: {e}",
            "citations": [],
            "error": str(e),
        }
