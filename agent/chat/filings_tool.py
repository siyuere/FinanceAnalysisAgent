"""The filings tool: wraps the LangGraph pipeline as a function-calling tool."""

from google.genai import types

from agent.chat.context import ChatTurnContext
from agent.db import async_session_factory
from agent.graph.build import run_query
from agent.graph.debug import dbg
from agent.llm.base import LLMProvider

FILINGS_TOOL = types.FunctionDeclaration(
    name="query_sec_filings",
    description=(
        "Answer a question about a company's SEC filings (10-K/10-Q) using an "
        "ingested database of filing text and exact XBRL financial figures. "
        "Handles qualitative questions (risk factors, business, MD&A, legal) and "
        "numeric metrics (revenue, net income, EPS, assets, cash flow, growth rates)."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "question": types.Schema(
                type=types.Type.STRING,
                description=(
                    "A single self-contained question naming the company explicitly, "
                    "with any pronouns or references from the conversation resolved."
                ),
            ),
        },
        required=["question"],
    ),
)


def _format_citation(citation: dict) -> str:
    company = citation.get("company") or "?"
    return (
        f"[{company}] {citation.get('section', 'Unknown')} "
        f"({citation.get('filing_date', 'Unknown')}), "
        f"accession {citation.get('accession_number', 'Unknown')}"
    )


async def run_filings_tool(
    question: str,
    ctx: ChatTurnContext,
    llm_provider: LLMProvider,
) -> str:
    """Run the filings pipeline and return its answer as a tool-result string.

    Citations are stashed on ``ctx`` for the endpoint to emit as a structured
    SSE event; a compact "Sources:" block is also appended to the returned text
    so the model grounds its reply in them. Errors are returned as a string —
    never raised — so the outer model loop can respond gracefully.
    """
    dbg("chat.filings_tool", question=question)
    try:
        async with async_session_factory() as session:
            result = await run_query(
                query=question,
                db_session=session,
                llm_provider=llm_provider,
            )
    except Exception as e:
        dbg("chat.filings_tool.error", error=str(e))
        return f"FILINGS_LOOKUP_FAILED: {e}"

    answer = result.get("answer", "") or "No answer was produced."
    citations = result.get("citations", [])
    ctx.citations = citations

    if citations:
        sources = "\n".join(f"- {_format_citation(c)}" for c in citations)
        return f"{answer}\n\nSources:\n{sources}"
    return answer
