# Filing Analysis Agent — Milestone 1 Complete

## Summary

Built a production-ready backend for a SEC filing analysis agent with async ingestion, hybrid retrieval, LangGraph reasoning, and structured extraction. The system pulls public filings from SEC EDGAR, chunks them by section, embeds with ML models, and answers questions via a multi-step reasoning loop backed by GCP Vertex AI Gemini.

## Components Built

### 1. Core Infrastructure
- **Configuration**: Pydantic BaseSettings with environment variables (`.env.example` provided)
- **Database**: SQLAlchemy async ORM with PostgreSQL + pgvector, models for Company/Filing/Chunk/XBRLFact/VerifiedFact/ReviewQueueItem
- **Session Management**: Async engine factory, support for context managers

### 2. Ingestion Pipeline
- **EDGAR Client** (`agent/ingestion/edgar_client.py`):
  - Rate-limited asyncio token bucket (~10 req/s per SEC policy)
  - Submissons API (fetch filing metadata)
  - Filing documents fetch (HTML/text)
  - Company facts (XBRL machine-readable data)
  - Fixed User-Agent header per SEC fair-access requirements

- **Parser** (`agent/ingestion/parser.py`):
  - HTML cleaning with BeautifulSoup
  - Section-aware splitting (regex over known Item headers: Item 1A, Item 7, Item 8, etc.)
  - Token-bounded chunking with overlap (tiktoken, configurable)
  - Chunk metadata preservation (section, title, token count)

- **Pipeline** (`agent/ingestion/pipeline.py`):
  - End-to-end ingestion workflow: fetch → parse → chunk → embed → persist
  - Company lookup/creation
  - XBRL facts ingestion for ground truth
  - Concurrent embedding + batch insert

### 3. Retrieval System
- **Embeddings** (`agent/retrieval/embeddings.py`):
  - Lazy-loaded sentence-transformers model (all-MiniLM-L6-v2)
  - Async embedding functions for single + batch text

- **Hybrid Search** (`agent/retrieval/hybrid_search.py`):
  - pgvector cosine similarity search
  - Postgres native full-text search (ts_rank_cd for ranking)
  - Reciprocal rank fusion (RRF) fusion strategy
  - Optional section filtering (e.g., restrict to Item 7 MD&A)
  - Returns top-k unique chunks with metadata + scores

### 4. LLM Abstraction
- **Protocol** (`agent/llm/base.py`):
  - `LLMProvider` protocol with `complete()` and `complete_structured()` methods
  - Allows swapping between Vertex/Anthropic/OpenAI without code changes
  - Separation of extraction vs. synthesis model tiers

- **Vertex Implementation** (`agent/llm/vertex.py`):
  - GCP Vertex AI Gemini support via google-genai SDK
  - Application Default Credentials (gcloud auth flow)
  - Structured output validation against Pydantic schemas
  - Bounded retry loop (max 3 attempts) on validation failure
  - Separate configurable models for extraction (lower cost) vs. synthesis (higher quality)

### 5. Extraction & Schemas
- **Schemas** (`agent/schemas/extraction.py`):
  - Pydantic models with provenance fields: RevenueExtraction, OperatingIncomeExtraction, NetIncomeExtraction
  - Confidence scores, source sections, fiscal periods
  - `ToolPlan` schema for agent's tool execution planning

### 6. Memory System (Two Tiers)
- **Verified Facts Store** (`agent/memory/verified_facts.py`):
  - SQL filtering by company (CIK) and period
  - Vector similarity lookup for metric matching (optional)
  - Human-verified fact persistence (write-on-verify)
  - Separate from retrieval index (never silently merged)
  - Supports approval workflows for the later review UI

- **Session Checkpointing** (structure in place):
  - langgraph-checkpoint-postgres prepared (not actively used in this milestone, but wired for future)
  - Thread-scoped state persistence for multi-turn queries

### 7. Deterministic Compute
- **Calculator** (`agent/compute/calculator.py`):
  - Growth rate: (current - previous) / previous
  - Ratios: a / b with configurable decimal places
  - Margins: (revenue - expense) / revenue
  - Safe division (handles zero denominator, invalid input)
  - Pure Python, no LLM in arithmetic path

### 8. LangGraph Agent
- **State** (`agent/graph/state.py`):
  - Extended MessagesState with filing-specific fields
  - Tracks query, retrieved chunks, extractions, computations, memory results, citations, errors

- **Tools** (`agent/graph/tools.py`):
  - `retrieve_tool`: Hybrid search wrapper
  - `extract_tool`: LLM-based figure extraction with context
  - `memory_lookup_tool`: Verified facts query
  - `compute_tool`: Deterministic metric calculation

- **Nodes** (`agent/graph/nodes.py`):
  - `planner_node`: Decomposes user query → produces structured tool plan
  - `synthesis_node`: Aggregates all results → final answer with citations

- **Graph** (`agent/graph/build.py`):
  - StateGraph wiring: plan → retrieve → memory → extract → compute → synthesize → END
  - Concurrent tool execution (asyncio.gather)
  - `run_query()` entry point for CLI/API

### 9. CLI Interface
- **Typer CLI** (`agent/cli.py`):
  - `ingest --ticker AAPL --forms 10-K --limit 1`: Fetch + ingest filings
  - `ask "question"`: Query the agent (requires Vertex setup)
  - `init`: Initialize database schema
  - Pretty output with citations and warnings

### 10. FastAPI Server
- **API** (`agent/api.py`):
  - `POST /query`: Query with optional company filter
  - `GET /health`: Health check
  - Request/response models (Pydantic)
  - Lifespan management (startup/shutdown)
  - Uvicorn-ready (run with `uvicorn agent.api:app`)

### 11. Testing
- **test_chunker.py**: Section splitting, token limits, metadata preservation, HTML parsing
- **test_compute.py**: Arithmetic operations (division, growth, ratios, margins)
- **test_graph_smoke.py**: Graph compilation, state initialization, planner node (no live API)
- **conftest.py**: Fixtures for in-memory SQLite, fake LLM provider (for testing without GCP)

## Key Design Decisions

1. **Hybrid retrieval**: pgvector + Postgres FTS, no external search service
2. **Section-aware chunking**: Regex on Item headers before token-limit sub-chunking
3. **Memory tier separation**: Verified facts never silently merged into retrieval context
4. **Structured + retry**: Pydantic validation with bounded LLM retry loop
5. **Deterministic compute**: Pure Python math, never LLM
6. **Rate limiting**: Asyncio token bucket matching SEC's fair-access policy
7. **Provider abstraction**: Protocol-based LLM swappability
8. **No evaluation harness yet**: Planned for Milestone 2

## Files & Structure

```
FinanceAnalysisAgent/
├── pyproject.toml                  # Dependencies + project metadata
├── docker-compose.yml              # Postgres + pgvector setup
├── .env.example                    # Configuration template
├── .gitignore
├── README.md                       # Full setup & usage guide
├── agent/
│   ├── __init__.py
│   ├── config.py                   # Settings (Pydantic)
│   ├── cli.py                      # Typer CLI commands
│   ├── api.py                      # FastAPI server
│   ├── db/
│   │   ├── __init__.py
│   │   ├── models.py               # SQLAlchemy ORM models
│   │   └── session.py              # Async engine + session factory
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── edgar_client.py         # Rate-limited SEC EDGAR API
│   │   ├── parser.py               # HTML → chunks (section-aware)
│   │   └── pipeline.py             # Ingest workflow
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── embeddings.py           # sentence-transformers wrapper
│   │   └── hybrid_search.py        # pgvector + FTS search
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py                 # LLMProvider protocol
│   │   └── vertex.py               # Vertex Gemini implementation
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── extraction.py           # Pydantic extraction models
│   ├── memory/
│   │   ├── __init__.py
│   │   └── verified_facts.py       # Fact storage + lookup
│   ├── compute/
│   │   ├── __init__.py
│   │   └── calculator.py           # Deterministic math
│   └── graph/
│       ├── __init__.py
│       ├── state.py                # AgentState definition
│       ├── tools.py                # Tool node implementations
│       ├── nodes.py                # Planner + synthesis nodes
│       └── build.py                # StateGraph + run_query
└── tests/
    ├── __init__.py
    ├── conftest.py                 # Fixtures (test DB, fake LLM)
    ├── test_chunker.py             # Parsing tests
    ├── test_compute.py             # Calculator tests
    └── test_graph_smoke.py         # Agent graph tests
```

## Setup & First Run

### 1. Environment & Dependencies
```bash
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

### 2. Start Database
```bash
docker compose up -d
```

### 3. Ingest a Filing (requires no GCP setup)
```bash
python -m agent.cli ingest --ticker AAPL --forms 10-K --limit 1
```

### 4. Ask a Question (requires GCP Vertex AI + gcloud ADC)
```bash
gcloud auth application-default login
python -m agent.cli ask "What was Apple's revenue?"
```

### 5. Run Tests (no API calls, uses fake LLM)
```bash
pytest tests/ -v
```

## Limitations (Deferred to Later Milestones)

- ❌ Evaluation harness (XBRL accuracy, LLM-judge faithfulness)
- ❌ React frontend (query view, review queue, eval dashboard)
- ❌ Observability (Langfuse, token/cost tracking)
- ❌ Prompt-injection guardrails
- ❌ MCP server exposure
- ❌ Batch ingestion job scheduler
- ❌ SEC CIK lookup service (hardcoded AAPL/MSFT/GOOGL for now)
- ❌ Session checkpointing actively wired (structure ready)

## Next: Milestone 2

- Eval harness: Extract → XBRL ground truth comparison
- LLM-as-judge: Q&A faithfulness + relevance scoring
- Human review queue UI (React view for low-confidence extractions)
- Track eval metrics over time (plots)
