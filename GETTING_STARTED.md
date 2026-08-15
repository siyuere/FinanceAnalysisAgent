# Getting Started with Filing Analysis Agent

## 🚀 Quick Start (10 minutes)

### Prerequisites
- Docker running (for Postgres)
- Python 3.12+, virtual environment activated
- A Milvus instance — [Zilliz Cloud](https://cloud.zilliz.com/) free tier works, or self-hosted
- (For live queries) GCP project with Vertex AI enabled
- (For the frontend) Node.js 18+

### Step 1: Install Dependencies
```bash
cd FinanceAnalysisAgent
source .venv/bin/activate
pip install -e ".[dev]"
```

### Step 2: Configure
```bash
cp .env.example .env
```

Edit `.env` and set at minimum:
- `GCP_PROJECT_ID` — required for live queries (tests run without it)
- `MILVUS_URI` / `MILVUS_TOKEN` — your Zilliz Cloud cluster's Public Endpoint + API key, or `http://localhost:19530` with an empty token for self-hosted

### Step 3: Start the Database
```bash
docker compose up -d
docker compose ps  # postgres should show "healthy"
```

### Step 4: Test the Installation
```bash
# Unit tests — no API calls, no Milvus, no GCP needed
pytest tests/ -v
```

## 📊 Common Tasks

### Ingest SEC Filings

```bash
# Ingest Apple's latest 10-K
filing-agent ingest --ticker AAPL --forms 10-K --limit 1

# Multiple forms
filing-agent ingest --ticker MSFT --forms "10-K,10-Q" --limit 3

# Batch across companies (with courtesy delays between them)
filing-agent scheduled-ingest --tickers AAPL,MSFT,GOOGL --forms 10-K
```

This will:
1. Resolve the ticker to a CIK and fetch filings via the OpenBB Platform (openbb-sec provider)
2. Parse HTML and split into sections (Item 1, Item 1A, Item 7, etc.)
3. Chunk by token count and embed with sentence-transformers (all-MiniLM-L6-v2)
4. Store chunks in PostgreSQL (source of truth) and index them in Milvus (dense + BM25 hybrid)
5. Store normalized XBRL facts (income/balance/cash statements) as ground truth

Any ticker OpenBB can resolve is supported — no hardcoded list.

If the Milvus index ever gets out of sync (or you switch clusters), rebuild it from Postgres:

```bash
filing-agent reindex
```

### Query the Agent (Requires GCP Setup)

```bash
# Authenticate with Google Cloud (once)
gcloud auth application-default login

# Ask a question
filing-agent ask "What was Apple's revenue in the latest 10-K?"

# Filter to one company and print the full workflow trace
filing-agent ask "How did operating margin change?" --ticker AAPL --debug
```

The agent will plan tool calls, retrieve relevant sections via hybrid search, look up exact XBRL facts or extract figures with Gemini, compute derived metrics deterministically, and synthesize an answer with citations.

### Start the API Server

```bash
filing-agent serve --port 8000
# or: python -m uvicorn agent.api:app --reload --port 8000
```

One-shot query:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What was Apple'"'"'s operating income?"}'
```

The response includes `answer`, `citations` (filing date, accession number), and `errors`. There is also `POST /chat/stream` (SSE, used by the frontend chat) and `GET /eval/runs` (eval dashboard data).

### Run the Frontend

```bash
cd frontend
npm install
npm run dev
```

Opens a Vue 3 SPA with a streaming chat view (conversational agent with follow-up support) and an Evals dashboard that plots recorded eval runs over time.

### Run the Eval Suites

```bash
# Score curated extraction cases against XBRL ground truth
filing-agent eval

# Auto-generate cases from whatever facts are already ingested
filing-agent eval --bootstrap --ticker AAPL

# Record a versioned run (extraction accuracy + LLM-judge Q&A faithfulness)
filing-agent eval --record --version v7-my-change --label "what changed"
```

Recorded runs land in `agent/eval/runs/` and show up in the frontend dashboard.

## 🔧 Configuration

All settings load from `.env` (see `.env.example` for the full annotated list):

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://...@localhost:5432/filings` | Postgres connection |
| `GCP_PROJECT_ID` | — | Required for live LLM queries |
| `GCP_LOCATION` | `us-central1` | Vertex region |
| `GEMINI_EXTRACTION_MODEL` | `gemini-2.5-flash` | Model for extracting figures |
| `GEMINI_SYNTHESIS_MODEL` | `gemini-2.5-flash` | Model for synthesizing answers |
| `MILVUS_URI` | `http://localhost:19530` | Zilliz Cloud Public Endpoint or local instance |
| `MILVUS_TOKEN` | (empty) | Zilliz API key; empty for local |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `REVIEW_CONFIDENCE_THRESHOLD` | `0.7` | Below this, extractions go to the review queue |
| `EVAL_TOLERANCE` | `0.01` | Relative tolerance for extraction-vs-XBRL match |

## 📚 Project Structure

```
agent/
├── ingestion/       # OpenBB SEC client, parser, ingest pipeline
├── retrieval/       # Milvus hybrid search (dense + BM25), embeddings
├── llm/             # LLM provider abstraction (Vertex Gemini)
├── graph/           # Inner LangGraph pipeline (plan → tools → synthesize)
├── chat/            # Outer conversational agent (function calling, SSE)
├── db/              # Database models & session
├── compute/         # Deterministic math
├── memory/          # XBRL fact lookups, verified facts, review queue
├── eval/            # Extraction accuracy + faithfulness harnesses
└── schemas/         # Pydantic models
frontend/            # Vue 3 SPA: chat + eval dashboard
```

See [README.md](README.md) for the full architecture.

## 🧪 Testing

```bash
pytest tests/ -v                   # all tests
pytest tests/test_compute.py -v    # one file
```

Tests use a fake LLM provider (no API calls) and SQLite via aiosqlite (fast, isolated) — no Postgres, Milvus, or GCP required.

## 🐛 Troubleshooting

### Docker daemon not running
Open the Docker Desktop app (macOS), then re-run `docker compose up -d`.

### Postgres connection refused
```bash
docker compose ps              # is the container running?
docker compose logs postgres   # what does it say?
docker compose down -v && docker compose up -d   # recreate if stuck
```

### Milvus connection errors
- Zilliz Cloud: `MILVUS_URI` must be the cluster's **Public Endpoint** and `MILVUS_TOKEN` a valid API key
- Self-hosted: instance reachable on port 19530, token empty
- The index is always rebuildable: `filing-agent reindex`

### Import errors after pip install
```bash
pip install --no-cache-dir -e ".[dev]"
```

### Tests are slow the first time
The first run downloads ~500MB of ML models (embedding + torch). Subsequent runs are much faster.

### GCP/Vertex errors
`GCP_PROJECT_ID must be set` → set it in `.env` for live queries; tests work without it.

### SSL certificate errors (macOS)
The project pins `certifi`. If OpenBB or Vertex calls fail on certificates, make sure the venv's `certifi` is in use (`python -m certifi`).

## 📝 Typical Workflow

```bash
# 1. Fresh start
docker compose up -d
pip install -e ".[dev]"          # first time only

# 2. Verify setup
pytest tests/

# 3. Ingest some filings
filing-agent ingest --ticker AAPL --forms 10-K --limit 1

# 4. Ask questions from the CLI...
filing-agent ask "What was Apple's revenue?" --ticker AAPL

# 5. ...or run the API + frontend chat
filing-agent serve --port 8000
cd frontend && npm run dev

# 6. Track quality over time
filing-agent eval --record --version v7-baseline --label "baseline"
```

## 💬 Need Help?

- [README.md](README.md) — architecture, design decisions, CLI reference
- `.env.example` — all config options, annotated
- `agent/cli.py` — CLI command signatures
- Test files — usage examples for each layer
