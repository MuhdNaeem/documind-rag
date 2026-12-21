"""Tests for DocuMind RAG chunking, hybrid retrieval, API endpoints, and evaluation."""

from fastapi.testclient import TestClient

from app.chunker import chunk_markdown
from app.eval_runner import run_evaluation
from app.main import app


def test_chunk_markdown_preserves_headings():
    text = "# Intro\nHello world.\n\n## Details\n" + ("A" * 520)
    chunks = chunk_markdown(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 3
    assert chunks[0].heading == "Intro"
    assert chunks[1].heading == "Details"


def test_hybrid_evaluation_hits_all_sample_docs():
    report = run_evaluation(mode="hybrid")
    assert report.total_cases == 6
    assert report.hit_at_3 == 1.0
    assert report.citation_coverage == 1.0
    assert report.mrr >= 0.8


def test_api_lifecycle_and_query():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        query = client.post(
            "/query",
            json={
                "question": "What is the rollback procedure after a failed deployment?",
                "top_k": 3,
                "mode": "hybrid",
            },
        )
        assert query.status_code == 200
        body = query.json()
        assert body["citations"]
        assert "[1]" in body["answer"]

        created = client.post(
            "/documents",
            json={
                "title": "Cache Policy",
                "source": "cache_policy.md",
                "content": "# Caching\nSet Redis TTL to 300 seconds for catalog responses.",
            },
        )
        assert created.status_code == 201
        doc_id = created.json()["id"]

        bad = client.post("/query", json={"question": "hi", "mode": "invalid"})
        assert bad.status_code == 422

        deleted = client.delete(f"/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True


def test_eval_endpoint():
    with TestClient(app) as client:
        res = client.get("/eval?mode=hybrid")
        assert res.status_code == 200
        data = res.json()
        assert data["total_cases"] == 6
        assert data["hit_at_3"] == 1.0
