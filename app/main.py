"""FastAPI entrypoint for DocuMind RAG."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from app.config import get_settings
from app.eval_runner import SAMPLE_DOCS_DIR, run_evaluation
from app.schemas import (
    DocumentCreate,
    DocumentSummary,
    EvalReport,
    QueryRequest,
    QueryResponse,
)
from app.store import HybridDocumentStore
from app.synthesizer import synthesize_answer


settings = get_settings()
store = HybridDocumentStore(
    db_path=settings.database_path,
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
    rrf_k=settings.rrf_k,
)


def _ensure_seeded() -> None:
    if SAMPLE_DOCS_DIR.exists() and not store.list_documents():
        store.ingest_directory(SAMPLE_DOCS_DIR)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global store
    store = HybridDocumentStore(
        db_path=settings.database_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        rrf_k=settings.rrf_k,
    )
    _ensure_seeded()
    yield
    store.close()


app = FastAPI(
    title="DocuMind RAG",
    description="Hybrid RAG knowledge engine (SQLite FTS5 BM25 + TF-IDF cosine via Reciprocal Rank Fusion) with inline citations and automated evaluation.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    _ensure_seeded()
    docs = store.list_documents()
    return {
        "status": "ok",
        "service": "documind-rag",
        "documents": len(docs),
        "chunks": sum(d["chunk_count"] for d in docs),
        "provider": "offline-extractive",
    }


@app.get("/documents", response_model=list[DocumentSummary])
def list_documents() -> list[DocumentSummary]:
    return [DocumentSummary(**d) for d in store.list_documents()]


@app.post("/documents", response_model=DocumentSummary, status_code=201)
def create_document(payload: DocumentCreate) -> DocumentSummary:
    doc = store.add_document(
        title=payload.title,
        content=payload.content,
        source=payload.source,
    )
    return DocumentSummary(**doc)


@app.delete("/documents/{document_id}")
def delete_document(document_id: int) -> dict:
    if not store.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "document_id": document_id}


@app.post("/ingest/sample")
def ingest_sample() -> dict:
    if not Path(SAMPLE_DOCS_DIR).exists():
        raise HTTPException(status_code=404, detail="Sample docs directory missing")
    added = store.ingest_directory(SAMPLE_DOCS_DIR)
    return {"ingested": added, "total_documents": len(store.list_documents())}


@app.post("/query", response_model=QueryResponse)
def query_knowledge_base(payload: QueryRequest) -> QueryResponse:
    _ensure_seeded()
    t0 = time.perf_counter()
    chunks = store.retrieve(payload.question, top_k=payload.top_k, mode=payload.mode)
    answer, citations, provider = synthesize_answer(payload.question, chunks)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return QueryResponse(
        question=payload.question,
        mode=payload.mode,
        answer=answer,
        provider=provider,
        citations=citations,
        latency_ms=latency_ms,
    )


@app.get("/eval", response_model=EvalReport)
def evaluate(mode: str = "hybrid") -> EvalReport:
    if mode not in ("hybrid", "bm25", "vector"):
        raise HTTPException(status_code=400, detail="mode must be hybrid, bm25, or vector")
    return run_evaluation(mode=mode)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>DocuMind RAG — Hybrid Knowledge Engine</title>
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; background: #0f172a; color: #e2e8f0; }
    h1 { margin-bottom: 0.25rem; }
    p.sub { color: #94a3b8; margin-top: 0; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 1rem; margin: 1rem 0; }
    input, select, button { padding: 0.6rem 0.8rem; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 0.95rem; }
    input { width: 100%; box-sizing: border-box; margin-bottom: 0.6rem; }
    button { background: #3b82f6; border: none; font-weight: 600; cursor: pointer; }
    button:hover { background: #2563eb; }
    .row { display: flex; gap: 0.5rem; align-items: center; }
    .cit { border-left: 3px solid #38bdf8; padding-left: 0.75rem; margin: 0.6rem 0; font-size: 0.9rem; color: #cbd5e1; }
    code { color: #7dd3fc; }
  </style>
</head>
<body>
  <h1>DocuMind RAG</h1>
  <p class="sub">Hybrid Retrieval (SQLite FTS5 BM25 + TF-IDF cosine via Reciprocal Rank Fusion) with inline citations · <a href="/docs" style="color:#7dd3fc">OpenAPI Docs</a></p>
  <div class="card">
    <input id="q" placeholder="Ask a question (e.g., How long before a SEV-1 incident requires an initial update?)" value="What is the rollback procedure after a failed production deployment?" />
    <div class="row">
      <select id="mode">
        <option value="hybrid">hybrid (RRF)</option>
        <option value="bm25">bm25 only</option>
        <option value="vector">vector only</option>
      </select>
      <button onclick="runQuery()">Ask</button>
      <button onclick="runEval()" style="background:#334155">Run Eval</button>
    </div>
  </div>
  <div id="out" class="card" style="display:none"></div>
  <script>
    async function runQuery() {
      const q = document.getElementById('q').value;
      const mode = document.getElementById('mode').value;
      const res = await fetch('/query', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ question: q, mode, top_k: 3 }) });
      const data = await res.json();
      const out = document.getElementById('out');
      out.style.display = 'block';
      out.innerHTML = `<h3>Answer <small style="color:#94a3b8">(${data.mode}, ${data.latency_ms} ms, ${data.provider})</small></h3><p>${data.answer}</p><h4>Citations</h4>` +
        data.citations.map(c => `<div class="cit"><strong>${c.citation_id} ${c.document_title}</strong> — <em>${c.heading}</em> (score: ${c.score}, bm25: ${c.bm25_rank ?? '-'}, vec: ${c.vector_rank ?? '-'})<br/>${c.quote}</div>`).join('');
    }
    async function runEval() {
      const mode = document.getElementById('mode').value;
      const res = await fetch(`/eval?mode=${mode}`);
      const data = await res.json();
      const out = document.getElementById('out');
      out.style.display = 'block';
      out.innerHTML = `<h3>Evaluation (${mode})</h3><p>Total: ${data.total_cases} · Hit@1: <code>${data.hit_at_1}</code> · Hit@3: <code>${data.hit_at_3}</code> · MRR: <code>${data.mrr}</code> · Citation Coverage: <code>${data.citation_coverage}</code></p>`;
    }
  </script>
</body>
</html>"""
