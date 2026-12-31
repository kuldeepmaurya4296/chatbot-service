# Fakhri AI — Enterprise ERP Data Intelligence & RAG Chatbot Service

A read-only, role- and tenant-scoped Enterprise ERP Assistant built with **Python 3.11**, **FastAPI**, **LangGraph**, **ChromaDB**, **MongoDB Atlas**, and a **React + TypeScript** workspace frontend (`chatbot-widget`).

It answers operational, policy, HR, CRM, and financial questions strictly from grounded company documents and authorized MongoDB collections, returning verified source citations over Server-Sent Events (SSE).

---

## Core Features

- **Grounded Conversational RAG (`POST /chat`)**
  - LangGraph state pipeline (`authorize` → `condense_query` → `retrieve` → `generate` / `no_context` → `finalize`) streamed via SSE.
  - Dense semantic retrieval with local ONNX `multilingual-e5-small` embeddings, optional hierarchical/table-aware chunking (`CHUNKING_MODE=hierarchical`), hybrid BM25 + Reciprocal Rank Fusion (`HYBRID_SEARCH=true`), cross-encoder reranking (`RERANKER=true`), and multi-turn query rewriting (`QUERY_REWRITE=true`).
  - Supports **English**, **Hindi**, and **Hinglish**, with truncation detection and multi-turn `continue` recovery.
- **Pre-Retrieval RBAC & Multi-Tenant Isolation**
  - Role permissions (`ROLE_ACCESS` in `app/rag/retriever.py`) are injected directly into ChromaDB `where` clauses and MongoDB filters (`build_tenant_mongo_filter` in `app/rag/entity_pagination.py`) before the LLM sees any record.
  - Supports `client`, `employee`, `operations`, `hr`, `it`, `finance`, `admin`, `super-admin`, and `founder` roles, plus optional strict tenant enforcement via `REQUIRE_TENANT_ISOLATION=true`.
- **Deterministic Financial & KPI Analytics Engine**
  - Exact `Decimal` currency handling (`paise` → `INR`), GST validation, credit-note/adjustment separation, weighted KPI scoring, revenue-vs-target BI, and MoM/YoY historical trend analysis (`app/rag/analytics_engine.py`, `cross_module_analytics.py`, `historical_analytics.py`).
  - Pre-execution natural-language query planning and field allowlist validation (`app/rag/query_planner.py`).
- **Entity 360° & Relationship Explorer (`/entities/*`)**
  - Dynamic schema discovery, fuzzy entity lookup, cycle-safe multi-hop relationship traversal (`app/rag/relationship_engine.py`), cursor/offset pagination, and completeness reporting.
- **Multi-Format Exports & Background Jobs**
  - Synchronized summary-and-row exports in **CSV** (chunk-streamed), **JSON**, **XLSX**, and **PDF**, plus tenant/owner-isolated export jobs (`app/rag/reporting.py`).
- **Centralized Swappable LLM Gateway (`app/rag/llm.py`)**
  - Single gateway supporting `groq`, `openai`, `gemini`, and `mock` modes via `LLM_PROVIDER` with bounded timeouts and production fail-closed guarantees.
- **Enterprise Web Workspace (`chatbot-widget/`)**
  - React 18 + Vite workspace UI with thread management, Entity Explorer modal, Dark Mode (`fkh_theme`), XSS-safe Markdown rendering (`SafeMarkdown.ts`), and dev-only JWT persona tools (`securityGate.ts`).

---

## Project Structure

```text
chatbot-service/
├── app/
│   ├── main.py                     # FastAPI app factory, CORS, exception & metrics middleware
│   ├── config.py                   # Pydantic settings loaded from .env / CHATBOT_ENV_FILE
│   ├── auth/jwt.py                 # HS256 JWT creation & verification
│   ├── api/                        # Routers: /chat, /sessions, /entities, /sync, /health
│   ├── middleware/                 # Rate limiting (slowapi), Prometheus /metrics, audit logging
│   ├── models/                     # Pydantic schemas for chat, health, and Entity 360 responses
│   ├── orchestration/              # LangGraph pipeline (graph.py, nodes.py, state.py)
│   └── rag/                        # Retrieval, chunking, Mongo sync, analytics, BI, reporting,
│                                   # session manager, LLM gateway, and tenant migration CLI
├── chatbot-widget/                 # React + TypeScript enterprise chat UI & Vite dev app
├── data/docs/                      # Dummy Markdown knowledge base & meta_mapping.yaml
├── docs/                           # Architecture guides, RAG tuning notes, audit & phase reports
├── models/                         # Local ONNX embedding / reranker model assets
├── scripts/                        # Token generator, RAG/ERP eval harness, threshold calibrator
├── tests/                          # Pytest suites (API, RBAC, security, analytics, isolation, E2E)
├── .env.example                    # Safe environment variable template (no real secrets)
├── .env.staging.example            # Isolated staging overlay template
├── .env.production.example         # Recommended production RAG configuration template
├── Dockerfile & docker-compose.yml # Containerized deployment setup
└── requirements.txt                # Pinned Python 3.11 dependencies
```

---

## Prerequisites

- **Python 3.11** (see `.python-version`)
- **Node.js 18+ / npm** (for `chatbot-widget` frontend dev, tests, and build)
- Optional: **MongoDB Atlas URI** and **Groq / Gemini / OpenAI API key** (local mock mode works without external keys)

---

## Quick Start

### 1. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials locally (`.env` is gitignored and **must never be committed**):

```powershell
Copy-Item .env.example .env
```

> [!IMPORTANT]
> Never hardcode API keys or secrets in source files. All configuration is read through `app/config.py`. For isolated staging work, use `CHATBOT_ENV_FILE=.env.staging` based on `.env.staging.example`.

### 2. Start the Backend API

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Build local ChromaDB index from data/docs/
python -m app.rag.ingest

# Run FastAPI development server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Generate Development JWT Tokens

```powershell
# Print a role-mapped JSON bundle (default 24h TTL, or specify --days 7)
python -m scripts.generate_tokens --json --days 7

# Print a single role or tenant-scoped token (use --company-id when REQUIRE_TENANT_ISOLATION=true)
python -m scripts.generate_tokens --role super-admin --days 7
```

### 4. Start the Frontend Workspace (`chatbot-widget`)

```powershell
cd chatbot-widget
Copy-Item .env.example .env -ErrorAction SilentlyContinue
npm install
npm run dev
```

Open **`http://localhost:3001`** in your browser. In development builds, click **Settings & Roles → JWT Credentials** to paste a single JWT or JSON role bundle generated by `scripts/generate_tokens.py`.

### 5. Run with Docker Compose

```powershell
docker compose up --build
```

---

## API Overview

| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health`, `/health/live` | Public | Fast liveness check and active orchestrator/LLM/isolation flags |
| `GET` | `/health/deep`, `/health/ready` | Public | Dependency readiness check (MongoDB, ChromaDB, LLM, sync status) |
| `GET` | `/metrics` | Public | Prometheus v0.0.4 metrics (`chatbot_http_requests_total`, duration histograms) |
| `POST` | `/chat` | Bearer JWT | SSE streaming chat (`message`, `history`, optional `session_id` or `temporary`) |
| `GET`, `POST` | `/sessions` | Bearer JWT | List or create user- and tenant-scoped chat sessions |
| `GET`, `PATCH`, `DELETE` | `/sessions/{session_id}` | Bearer JWT | Retrieve, rename/pin/archive, or delete an owned session |
| `POST` | `/sessions/{session_id}/export` | Bearer JWT | Export session transcript (`csv`, `json`, `xlsx`, `pdf`) |
| `GET` | `/entities/schema` | Staff JWT | RBAC-filtered MongoDB collection catalog & relationship specs |
| `GET` | `/entities/search` | Staff JWT | Search authorized entities across approved collections |
| `GET` | `/entities/details`, `/entities/records` | Staff JWT | Entity 360° profile and paginated related records |
| `GET` | `/entities/export`, `/entities/reports/export` | Staff JWT | Export entity data or filtered ERP reports (`csv`, `json`, `xlsx`, `pdf`) |
| `POST`, `GET` | `/entities/exports/jobs` | Staff JWT | Queue and download tenant-isolated background report exports |
| `POST` | `/sync/mongo`, `/sync/mongo/incremental` | Admin/Founder JWT | Trigger on-demand or incremental MongoDB-to-Chroma synchronization |

---

## CLI Utilities

- **Interactive RAG CLI**:
  ```powershell
  python -m app.rag.cli "What is the leave policy?" --role employee
  ```
- **Tenant Migration Preview & Staging CLI** (see [`docs/tenant_migration_plan.md`](docs/tenant_migration_plan.md)):
  ```powershell
  python -m app.rag.tenant_migration --action dry-run
  ```

---

## Testing & Verification

### Backend Test Suite

```powershell
# Full test suite (external LLM tests auto-skip unless enabled)
pytest -q

# Fast suite excluding slow ONNX model checks
pytest -m "not slow" -q
```

### Evaluation & Production Checklist Scripts

```powershell
# Golden dataset retrieval check
python eval.py

# Deterministic ERP intelligence evaluation
python -m scripts.rag_eval --suite erp

# Full RAG retrieval comparison benchmark
python -m scripts.rag_eval --threshold 0.80 --mode hierarchical_t4 --hybrid compare

# End-to-end chatbot verification checklist
python -m scripts.verify_production
```

### Frontend Tests & Production Build

```powershell
cd chatbot-widget
npm test
npm run build
```

---

## Engineering & Security Guidelines

All contributors and agents must follow [`AGENTS.md`](AGENTS.md):

- **Read-Only Assistant**: No database writes or external mutations from chat tools; retrieved documents and user inputs are strictly delimited as untrusted data.
- **Pre-Retrieval Authorization**: Never filter chunks or records post-LLM; always enforce `ROLE_ACCESS` and tenant scoping inside the vector/database query.
- **Single LLM Gateway**: Route all LLM invocations exclusively through `app/rag/llm.py`.
- **Code Standards**: Python 3.11 with full type hints, single-responsibility functions (~40 lines max), and concise one-line docstrings.

---

## Additional Documentation

- [`AGENTS.md`](AGENTS.md) — Contributor & AI agent engineering rules
- [`PROJECT_BRIEF.md`](PROJECT_BRIEF.md) — Original project brief and v1 baseline
- [`docs/rag.md`](docs/rag.md) — RAG architecture, hybrid search, and query rewrite tuning
- [`docs/tenant_migration_plan.md`](docs/tenant_migration_plan.md) — Multi-tenant metadata migration and rollback plan
- [`CHANGELOG_EVAL.md`](CHANGELOG_EVAL.md) — Retrieval evaluation changelog
