"""FastAPI application."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sqlalchemy import text

from agent.chat.outer_agent import stream_chat
from agent.config import settings
from agent.db import init_db, close_db, async_session_factory
from agent.graph.build import run_query
from agent.llm.vertex import VertexProvider
from agent.retrieval.milvus_store import init_milvus

FRONTEND_DIST = Path(__file__).parents[1] / "frontend" / "dist"


class QueryRequest(BaseModel):
    """Query request model."""

    query: str
    company_cik: str | None = None


class QueryResponse(BaseModel):
    """Query response model."""

    query: str
    answer: str
    citations: list[dict]
    errors: list[str] = []


class ChatMessage(BaseModel):
    """One message of the chat transcript."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Chat request: the full visible transcript (server is stateless)."""

    messages: list[ChatMessage]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app startup and shutdown."""
    if settings.init_db_on_startup:
        await init_db()
    if settings.vector_backend == "milvus":
        await init_milvus()
    # One authenticated Vertex client for the chat agent's lifetime.
    app.state.llm = VertexProvider()
    yield
    await close_db()


app = FastAPI(
    title="Filing Analysis Agent API",
    description="Query SEC filings with LangGraph agent",
    lifespan=lifespan,
)


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest) -> QueryResponse:
    """Query SEC filings.

    Args:
        request: Query request with question and optional filters

    Returns:
        QueryResponse with answer and citations
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        llm_provider = VertexProvider()

        async with async_session_factory() as session:
            result = await run_query(
                query=request.query,
                db_session=session,
                llm_provider=llm_provider,
            )

        return QueryResponse(
            query=request.query,
            answer=result.get("answer", ""),
            citations=result.get("citations", []),
            errors=result.get("errors", []),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest) -> StreamingResponse:
    """Interactive chat over SSE.

    Streams the outer agent's events as ``data: <json>`` frames, terminated by
    ``data: [DONE]``. Event types: status, content, citations, error.
    """
    if not request.messages or request.messages[-1].role != "user":
        raise HTTPException(status_code=400, detail="Last message must be from the user")
    if not request.messages[-1].content.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    messages = [m.model_dump() for m in request.messages]

    async def event_generator():
        try:
            async for event in stream_chat(messages, app.state.llm):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/health")
@app.get("/healthz")
async def health_check():
    """Liveness: the process is up and serving. Deliberately touches no
    dependency — a database outage should not get every API pod restarted."""
    return {"status": "ok"}


@app.get("/readyz")
async def readiness_check():
    """Readiness: can this pod serve a query right now? Requires Postgres to be
    reachable *and* migrated — selecting from `chunks` fails until the schema
    exists, so a pod that starts before the init Job finishes gets no traffic.
    A failure takes the pod out of the Service without restarting it."""
    try:
        async with async_session_factory() as session:
            await session.execute(text("SELECT 1 FROM chunks LIMIT 0"))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"database not ready: {e}")
    return {"status": "ready"}


@app.get("/eval/runs")
async def list_eval_runs() -> dict:
    """List versioned eval runs (summary metrics), oldest → newest.

    Each run carries extraction-accuracy-vs-XBRL and Q&A-faithfulness aggregates
    plus the config that produced them, so the dashboard can plot a prompt or
    retrieval change as a measured delta over time.
    """
    from agent.eval.store import list_runs

    return {"runs": [r.summary() for r in list_runs()]}


@app.get("/eval/runs/{run_id}")
async def get_eval_run(run_id: str) -> dict:
    """Full detail for one run, including per-case extraction and Q&A results."""
    from agent.eval.store import get_run

    record = get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No eval run '{run_id}'")
    return record.to_dict()


# Serve the built SPA (if present) from the same origin as the API.
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="spa")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
