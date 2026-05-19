# ⚖️ Legal Document Analysis & Q&A System

A production-grade **Retrieval-Augmented Generation (RAG)** system for legal documents, enabling users to query legal texts and receive accurate, context-aware answers with citations.

> **⚠️ Disclaimer**: This system provides legal information for research purposes only. It does not constitute legal advice. Always consult a qualified attorney for legal matters.

## Architecture

```mermaid
flowchart TD
    subgraph UI["User interfaces"]
        G["Gradio UI — :7860"]
        R["REST client — :8000"]
    end

    subgraph API["FastAPI backend"]
        ASK["/ask-legal · /stream-legal"]
        SEARCH["/search"]
        AGENTIC["/ask-agentic-legal"]
    end

    subgraph CORE["Core services"]
        OS["OpenSearch 2.19\nBM25 + kNN hybrid — :9200"]
        JN["Jina AI\njina-embeddings-v3"]
        OL["Ollama — llama3.2:1b — :11434"]
    end

    subgraph SUPPORT["Support"]
        RD["Redis — :6379"]
        LF["Langfuse v3 — :3001"]
        PG["PostgreSQL 16 — :5432"]
    end

    subgraph AGENT["LangGraph agent"]
        direction TB
        GN["Guardrail"] --> OOS["Out-of-scope"]
        GN --> RN["Retrieve"]
        RN --> TR["Tool retrieve\nJina + OpenSearch"]
        TR --> PTR["Process results"]
        PTR --> GD["Grade documents"]
        GD -->|not relevant| RW["Rewrite query"]
        RW --> RN
        GD -->|relevant| GEN["Generate answer"]
    end

    subgraph INGEST["Airflow ingestion — Mon to Fri 6AM UTC — :8080"]
        direction LR
        T1["Setup"] --> T2["Fetch\nCourtListener + Docling"]
        T2 --> T3["Index\nchunk + embed + index"]
        T3 --> T4["Report"]
        T4 --> T5["Cleanup"]
    end

    G & R --> ASK & SEARCH & AGENTIC

    ASK --> JN --> OS
    ASK --> OL
    ASK --> RD
    ASK --> LF

    SEARCH --> JN
    SEARCH --> OS

    AGENTIC --> AGENT
    AGENTIC --> RD
    GEN --> OL
    GEN --> LF

    T2 -->|write| PG
    T3 -->|read| PG
    T3 -->|write| OS
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **API Framework** | FastAPI |
| **Database** | PostgreSQL 16 |
| **Search Engine** | OpenSearch 2.19 (BM25 + kNN hybrid with RRF) |
| **LLM** | Ollama (llama3.2:1b) |
| **Embeddings** | Jina AI (jina-embeddings-v3, 1024-dim) |
| **Observability** | Langfuse v3 |
| **Caching** | Redis 7 |
| **Orchestration** | Apache Airflow |
| **Agent Framework** | LangGraph |
| **UI** | Gradio |
| **Containerization** | Docker Compose |

## Quick Start

```bash
# 1. Clone and configure
cp .env.example .env
# Edit .env with your Jina API key and Langfuse credentials

# 2. Start all services
docker compose up -d

# 3. Pull the LLM model
docker exec legal-rag-ollama ollama pull llama3.2:1b

# 4. Verify health
curl http://localhost:8000/api/v1/health

# 5. Launch Gradio UI
python gradio_launcher.py
# Open http://localhost:7860
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Service health check |
| `/api/v1/search` | POST | Hybrid legal document search |
| `/api/v1/ask-legal` | POST | Synchronous RAG Q&A |
| `/api/v1/stream-legal` | POST | Streaming RAG Q&A (SSE) |
| `/api/v1/ask-agentic-legal` | POST | Agentic RAG with reasoning steps |

## Data Source

Uses the [CourtListener API](https://www.courtlistener.com/api/) to fetch public domain court opinions. The Airflow DAG (`legal_document_ingestion`) runs daily to fetch, parse, and index new documents.

## Project Structure

```
legal-rag-system/
├── compose.yml              # All Docker services
├── Dockerfile               # API container
├── pyproject.toml            # Dependencies
├── .env.example              # Configuration template
├── gradio_launcher.py        # Gradio UI launcher
├── airflow/
│   ├── Dockerfile
│   ├── dags/legal_ingestion_dag.py
│   └── entrypoint.sh
├── src/
│   ├── main.py               # FastAPI app
│   ├── config.py              # Settings
│   ├── dependencies.py        # DI
│   ├── models/legal_document.py
│   ├── routers/               # API endpoints
│   ├── schemas/               # Pydantic models
│   ├── repositories/          # DB queries
│   ├── gradio_app.py          # Chat UI
│   └── services/
│       ├── legal/client.py       # CourtListener API
│       ├── pdf_parser/parser.py  # Multi-format parser
│       ├── opensearch/client.py  # Hybrid search
│       ├── indexing/             # Chunking + indexing
│       ├── embeddings/           # Jina AI
│       ├── ollama/               # LLM + prompts
│       ├── langfuse/             # Tracing
│       ├── cache/                # Redis caching
│       └── agents/               # LangGraph agentic RAG
│           ├── agentic_rag.py
│           └── nodes/            # Guardrail, retrieve, grade, rewrite, generate
└── tests/
    ├── unit/
    └── api/
```

## Testing

```bash
# Install dev dependencies
uv sync --group dev

# Run tests
uv run pytest tests/ -v
```

## Services (Docker Compose)

| Service | Port | Description |
|---------|------|-------------|
| API | 8000 | FastAPI application |
| PostgreSQL | 5432 | Document metadata |
| OpenSearch | 9200 | Search engine |
| OpenSearch Dashboards | 5601 | Search UI |
| Ollama | 11434 | Local LLM |
| Redis | 6379 | Query cache |
| Airflow | 8080 | DAG orchestration |
| Langfuse Web | 3001 | Observability UI |
