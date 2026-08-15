# Filing Analysis Agent

An async SEC filing analysis agent. It ingests 10-K/10-Q filings via the OpenBB Platform, chunks them by section, indexes them in Milvus (hybrid dense + BM25 search), and answers questions through a LangGraph reasoning pipeline (plan → retrieve → extract → compute → synthesize) wrapped in a conversational Gemini agent. A Vue 3 frontend provides a streaming chat UI and an evaluation dashboard; an eval harness scores extractions against XBRL ground truth and prose answers with an LLM judge.

## Architecture

Two-level agent design (outer conversation, inner pipeline):

- **Outer chat agent** (`agent/chat/`): Gemini with native function calling handles conversation history, follow-ups, and pronoun resolution, and invokes the filings pipeline via a single `query_sec_filings` tool. Streams over SSE.
- **Inner pipeline** (`agent/graph/`): LangGraph state graph — planner → retrieve / financial-fact lookup / extract / compute → synthesis — backed by Vertex AI Gemini (`gemini-2.5-flash`).

Supporting layers:

- **Ingestion** (`agent/ingestion/`): OpenBB Platform (openbb-sec provider) for ticker→CIK resolution, filing listing, and document fetch → section-aware chunking → embedding → Postgres + Milvus. XBRL facts from OpenBB's normalized statements are stored as ground truth.
- **Retrieval** (`agent/retrieval/`): Milvus stores each chunk's dense vector (HNSW + cosine) and BM25 sparse vector, fused at query time with an RRF ranker. Postgres remains the source of truth; Milvus is a rebuildable index (`filing-agent reindex`).
- **Memory** (`agent/memory/`): exact XBRL fact lookups (`financial_facts`), verified-facts semantic memory, and a human-in-the-loop review queue for low-confidence extractions.
- **Compute** (`agent/compute/`): deterministic calculator (growth rates, ratios) — no LLM arithmetic.
- **Evaluation** (`agent/eval/`): extraction accuracy vs. XBRL ground truth plus LLM-as-judge faithfulness/relevance over Q&A cases; versioned run artifacts feed the frontend dashboard.
- **Interfaces**: Typer CLI (`agent/cli.py`), FastAPI (`agent/api.py`), Vue 3 SPA (`frontend/`).

## Setup

### Prerequisites

- Python 3.12+
- Docker (PostgreSQL 16 + pgvector image)
- A Milvus instance — Zilliz Cloud (recommended) or self-hosted
- GCP project with Vertex AI enabled, `gcloud` ADC configured
- Node.js 18+ (frontend only)

### 1. Environment

```bash
cd FinanceAnalysisAgent
source .venv/bin/activate

pip install -e ".[dev]"

cp .env.example .env
# Edit .env: GCP_PROJECT_ID, MILVUS_URI, MILVUS_TOKEN
```

Key settings (see `.env.example` for the full list):

| Variable | Purpose |
|---|---|
| `GCP_PROJECT_ID` / `GCP_LOCATION` | Vertex AI project (required, no default) |
| `MILVUS_URI` / `MILVUS_TOKEN` | Zilliz Cloud public endpoint + API key, or `http://localhost:19530` with empty token for self-hosted |
| `GEMINI_EXTRACTION_MODEL` / `GEMINI_SYNTHESIS_MODEL` | Model per pipeline stage (default `gemini-2.5-flash`) |
| `REVIEW_CONFIDENCE_THRESHOLD` | Extractions below this confidence go to the review queue |
| `EVAL_TOLERANCE` | Relative tolerance for extraction-vs-XBRL numeric match |

### 2. Database

```bash
docker compose up -d
docker compose ps   # wait until healthy
```

Tables are created automatically on first CLI/API call. The Milvus collection is created on first ingest.

### 3. Ingest filings

```bash
filing-agent ingest --ticker AAPL --forms 10-K --limit 1
```

This fetches the filing via OpenBB, parses and chunks it by section, embeds the chunks, persists them to Postgres, indexes them in Milvus, and stores XBRL facts as ground truth. Any ticker OpenBB can resolve is supported.

For recurring multi-company ingestion:

```bash
filing-agent scheduled-ingest --tickers AAPL,MSFT,GOOGL --forms 10-K,10-Q
```

### 4. Ask questions

```bash
# One-shot query through the full pipeline
filing-agent ask "What was Apple's revenue in the latest 10-K?"

# Filter to a company; print the workflow trace (plan, retrieval, context)
filing-agent ask "How did operating margin change?" --ticker AAPL --debug
```

### 5. Run the API + frontend

```bash
filing-agent serve --port 8000        # or: python -m uvicorn agent.api:app --reload

cd frontend
npm install
npm run dev                           # Vite dev server, proxies to the API
```

API endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /query` | Single question through the inner pipeline |
| `POST /chat/stream` | Conversational agent, SSE streaming |
| `GET /eval/runs`, `GET /eval/runs/{id}` | Versioned eval runs for the dashboard |
| `GET /health` | Health check |

## CLI reference

| Command | Purpose |
|---|---|
| `ingest` | Fetch, chunk, embed, and index one company's filings |
| `scheduled-ingest` | Batch ingest across tickers with courtesy delays |
| `repair` | Detect (and with `--apply`, delete) damaged filings |
| `ask` | One-shot question; `--ticker` filter, `--debug` trace |
| `serve` | Run the FastAPI server |
| `reindex` | Rebuild the Milvus collection from Postgres |
| `eval` | Score extractions vs. XBRL; see Evaluation below |
| `init` | Create database tables |

## Evaluation

Two suites, run together with `--record`:

- **Extraction accuracy**: for each case, run the real retrieve → extract path and compare the extracted number to the `xbrl_facts` ground truth within a relative tolerance. Mismatches can be routed to the review queue.
- **Q&A faithfulness** (LLM-as-judge): run the real query path, then a judge model scores each prose answer against its retrieved context for faithfulness (no fabricated claims) and relevance.

```bash
# Curated gold cases (agent/eval/datasets/gold.json)
filing-agent eval

# Auto-generate cases from ingested XBRL facts
filing-agent eval --bootstrap --ticker AAPL

# Record a versioned run (both suites) for the frontend Evals dashboard
filing-agent eval --record --version v7-my-change --label "what changed"
```

Recorded runs land in `agent/eval/runs/` and are plotted over time by the dashboard (`frontend/src/components/EvalDashboard.vue`).

## Testing

All tests run without live API calls (fake LLM provider, SQLite via aiosqlite):

```bash
pytest -v
```

Coverage includes chunking, deterministic compute, graph smoke tests, chat streaming, eval comparison, ingest/embed failure handling, the review queue, and the verified-facts flow.

## Project structure

```
FinanceAnalysisAgent/
├── pyproject.toml
├── docker-compose.yml           # PostgreSQL 16 + pgvector
├── agent/
│   ├── config.py                # pydantic-settings
│   ├── cli.py                   # Typer CLI (see CLI reference)
│   ├── api.py                   # FastAPI: /query, /chat/stream, /eval/runs, /health
│   ├── chat/                    # Outer conversational agent
│   │   ├── outer_agent.py       #   Gemini function calling + SSE streaming
│   │   ├── filings_tool.py      #   query_sec_filings tool → inner pipeline
│   │   └── context.py           #   Per-turn chat context
│   ├── db/                      # SQLAlchemy async models + session factory
│   ├── ingestion/
│   │   ├── openbb_client.py     # OpenBB (openbb-sec): CIK lookup, filings, documents
│   │   ├── parser.py            # HTML → section-aware chunks
│   │   └── pipeline.py          # fetch → parse → embed → Postgres + Milvus
│   ├── retrieval/
│   │   ├── embeddings.py        # sentence-transformers wrapper
│   │   ├── milvus_store.py      # Dense + BM25 hybrid search, RRF fusion
│   │   └── hybrid_search.py     # Search API over Milvus; section lookups via Postgres
│   ├── llm/                     # LLMProvider protocol + VertexProvider (Gemini)
│   ├── schemas/                 # Pydantic models: extraction, planner output
│   ├── memory/
│   │   ├── financial_facts.py   # Exact XBRL fact lookups (metric-name mapping)
│   │   ├── verified_facts.py    # Verified-facts semantic memory
│   │   └── review_queue.py      # Human-in-the-loop queue for low-confidence extractions
│   ├── compute/                 # Deterministic calculator (no LLM math)
│   ├── graph/                   # LangGraph: state, tool nodes, planner/synthesis, wiring
│   └── eval/
│       ├── harness.py           # Extraction accuracy vs. XBRL
│       ├── faithfulness.py      # LLM-as-judge Q&A scoring
│       ├── cases.py / compare.py# Case loading, tolerant numeric comparison
│       ├── runner.py / store.py # Versioned run recording
│       └── datasets/            # gold.json, qa_gold.json
├── frontend/                    # Vue 3 + Pinia + Vite
│   └── src/
│       ├── components/          # ChatView, ChatMessage, ChatInput, EvalDashboard, LineChart
│       ├── stores/              # chat.ts, eval.ts
│       └── types/
└── tests/
```

## Key design decisions

1. **OpenBB for SEC access**: ticker→CIK resolution, filing listing, and document fetch go through the OpenBB Platform instead of hand-rolled EDGAR calls; XBRL facts come from OpenBB's normalized statements (snake_case concepts like `total_revenue`, periods like `FY2025`).
2. **Postgres is the source of truth, Milvus is a rebuildable index**: Milvus stores vectors plus enough metadata to answer without a Postgres round-trip, and can be re-seeded any time with `reindex`. The Milvus client opens a short-lived connection per operation so a stale gRPC channel can never wedge the process.
3. **Real hybrid search**: dense (semantic) + BM25 (lexical) vectors fused with an RRF ranker at query time — not vector-only.
4. **Two-level agent**: the outer agent owns the conversation and calls the filings pipeline as a tool with self-contained questions; the inner pipeline stays stateless and independently testable.
5. **Deterministic compute**: growth rates and ratios are pure Python — figures are never recomputed by the LLM.
6. **Ground-truth-first answers**: exact XBRL facts are preferred over prose extraction when available; extractions below the confidence threshold are queued for human review rather than silently trusted.
7. **Structured extraction with retry**: outputs validate against Pydantic; on failure the error is fed back to the LLM for up to 3 attempts.
8. **Provider abstraction**: the `LLMProvider` protocol allows swapping Vertex for other providers, with separate model settings for extraction, synthesis, and chat.

## Troubleshooting

**Docker / Postgres**
```bash
docker compose ps
docker compose logs postgres
docker compose down -v && docker compose up -d   # recreate if stuck
```

**`gcloud` not configured**
```bash
gcloud auth application-default login
gcloud auth application-default print-access-token   # verify
```

**Milvus connection errors** — check `MILVUS_URI` is the cluster's *Public Endpoint* and `MILVUS_TOKEN` is a valid API key (Zilliz Cloud), or that the local instance is reachable on port 19530. The collection can always be rebuilt from Postgres with `filing-agent reindex`.

**SSL certificate errors on macOS** — the project pins `certifi`; if OpenBB or Vertex calls fail with certificate errors, ensure the venv's `certifi` is being used (`python -m certifi`).

**Import errors after installing dependencies**
```bash
pip install --no-cache-dir -e ".[dev]"
```

## Further docs

- [GETTING_STARTED.md](GETTING_STARTED.md) — step-by-step first-run walkthrough
- [IMPLEMENTATION_CHECKLIST.md](IMPLEMENTATION_CHECKLIST.md) — milestone tracking
- [MILESTONE_1_SUMMARY.md](MILESTONE_1_SUMMARY.md) — backend-core milestone notes

## References

- [OpenBB Platform](https://docs.openbb.co/platform)
- [SEC EDGAR](https://www.sec.gov/edgar/sec-api-documentation)
- [LangGraph](https://langchain-ai.github.io/langgraph/)
- [Milvus](https://milvus.io/docs) / [Zilliz Cloud](https://docs.zilliz.com/)
- [sentence-transformers](https://www.sbert.net/)
- [Vertex AI Gemini](https://cloud.google.com/vertex-ai/docs/generative-ai/learn/models)
