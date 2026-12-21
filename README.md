# DocuMind RAG

**[Live Demo](https://documind-rag-navy.vercel.app)** · **[API Docs](https://documind-rag-navy.vercel.app/docs)** · **[Health Check](https://documind-rag-navy.vercel.app/health)**

A lightweight, backend-grade **Hybrid Retrieval-Augmented Generation (RAG)** knowledge engine built with **FastAPI**, **SQLite FTS5 (BM25)**, and **TF-IDF cosine similarity** fused via **Reciprocal Rank Fusion (RRF)** — with inline source citations and an automated retrieval evaluation harness.

> **Offline-first & deployment note:** Deployed on Vercel Hobby (free tier, \$0) with ephemeral `/tmp` SQLite storage (seeded automatically with 3 sample docs on cold start) and zero paid API keys required.

## Architecture

```mermaid
flowchart LR
    U[User / Client] --> API[FastAPI App]
    API --> CH[Heading-Aware Chunker]
    CH --> FTS[(SQLite FTS5 / BM25)]
    CH --> VEC[TF-IDF Vector Index]
    Q[Query] --> FTS
    Q --> VEC
    FTS --> RRF[Reciprocal Rank Fusion]
    VEC --> RRF
    RRF --> SYN[Grounded Synthesizer + Inline Citations]
    SYN --> U
```

## Key Features

- **Heading-aware chunking:** Splits Markdown documents with configurable size and overlap while preserving section headings.
- **Hybrid retrieval (RRF):** Combines lexical BM25 scores (SQLite FTS5 with Porter stemming) and dense-style TF-IDF cosine similarity via Reciprocal Rank Fusion (`1 / (k + rank)`).
- **Inline citations:** Every response returns source document title, section heading, chunk index, RRF score, BM25/vector ranks, and exact quote spans.
- **Automated evaluation:** Built-in `/eval` endpoint and CLI runner (`python -m app.eval_runner`) computing `Hit@1`, `Hit@3`, `MRR`, and citation coverage.
- **Interactive demo UI:** Minimal web interface served at `/` plus OpenAPI docs at `/docs`.

## Verified Evaluation Results (Sample Docs, 6 Benchmark Questions)

Measured with `python -m app.eval_runner`:

| Mode | Hit@1 | Hit@3 | MRR | Citation Coverage |
| --- | --- | --- | --- | --- |
| `bm25` | `1.00` | `1.00` | `1.000` | `1.00` |
| `vector` | `1.00` | `1.00` | `1.000` | `1.00` |
| `hybrid` | `1.00` | `1.00` | `1.000` | `1.00` |

*Note: These metrics are measured on the small 3-document synthetic engineering corpus included in `data/sample_docs/` for deterministic CI verification. Real-world corpora with paraphrased queries benefit more visibly from dense neural embeddings.*

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the interactive UI or `http://127.0.0.1:8000/docs` for Swagger docs.

## Testing & Evaluation

```bash
pip install pytest httpx
pytest -v
python -m app.eval_runner
```

Latest verified test run: `4 passed`.

## API Endpoints

- `GET /health` — Service status, document count, and chunk count
- `GET /documents` — List indexed documents
- `POST /documents` — Ingest a new document (`title`, `content`, `source`)
- `DELETE /documents/{id}` — Remove a document and its chunks
- `POST /query` — Query using `hybrid`, `bm25`, or `vector` mode with citations
- `GET /eval?mode=hybrid` — Run the retrieval benchmark

## Limitations & Future Work

- Uses TF-IDF vectors by default to keep memory usage small on free-tier hosting; adding an optional `sentence-transformers` / API embedding backend would improve semantic matching for paraphrased queries.
- Default answer synthesis is extractive (no generative LLM required). An optional Gemini/OpenAI provider adapter can be added behind `GEMINI_API_KEY`.
- SQLite is intended for single-instance demos; swap for Postgres + `pgvector` for multi-worker production deployments.

## License

MIT License — see [LICENSE](LICENSE).
