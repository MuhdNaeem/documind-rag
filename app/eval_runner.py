"""Automated retrieval & citation evaluation runner for DocuMind RAG."""

from __future__ import annotations

import json
from pathlib import Path

from app.schemas import EvalCaseResult, EvalReport
from app.store import HybridDocumentStore
from app.synthesizer import synthesize_answer


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_docs"
EVAL_FILE = DATA_DIR / "eval_questions.json"


def run_evaluation(mode: str = "hybrid") -> EvalReport:
    store = HybridDocumentStore(db_path=":memory:")
    try:
        store.ingest_directory(SAMPLE_DOCS_DIR)
        cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))

        results: list[EvalCaseResult] = []
        hit1_total = 0
        hit3_total = 0
        rr_total = 0.0
        cit_total = 0

        for case in cases:
            question = case["question"]
            expected = case["expected_source"]
            chunks = store.retrieve(question, top_k=3, mode=mode)
            _, citations, _ = synthesize_answer(question, chunks)

            sources = [c.source for c in chunks]
            hit1 = bool(sources) and sources[0] == expected
            hit3 = expected in sources[:3]
            rr = 0.0
            for idx, src in enumerate(sources, start=1):
                if src == expected:
                    rr = 1.0 / idx
                    break
            has_cits = len(citations) > 0

            hit1_total += int(hit1)
            hit3_total += int(hit3)
            rr_total += rr
            cit_total += int(has_cits)

            results.append(
                EvalCaseResult(
                    question=question,
                    expected_source=expected,
                    retrieved_sources=sources,
                    hit_at_1=hit1,
                    hit_at_3=hit3,
                    reciprocal_rank=round(rr, 4),
                    has_citations=has_cits,
                )
            )

        n = len(cases) or 1
        return EvalReport(
            total_cases=len(cases),
            hit_at_1=round(hit1_total / n, 4),
            hit_at_3=round(hit3_total / n, 4),
            mrr=round(rr_total / n, 4),
            citation_coverage=round(cit_total / n, 4),
            cases=results,
        )
    finally:
        store.close()


if __name__ == "__main__":
    for mode in ("bm25", "vector", "hybrid"):
        report = run_evaluation(mode=mode)
        print(
            f"[{mode:6s}] Hit@1={report.hit_at_1:.2f}  Hit@3={report.hit_at_3:.2f}  "
            f"MRR={report.mrr:.3f}  Citations={report.citation_coverage:.2f}"
        )
