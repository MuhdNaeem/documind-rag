"""Grounded extractive synthesizer with inline citations (offline-safe default)."""

from __future__ import annotations

import re

from app.schemas import Citation
from app.store import RetrievedChunk


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[a-zA-Z0-9]{3,}")


def _best_sentence(text: str, question: str) -> str:
    q_words = set(WORD_RE.findall(question.lower()))
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text.replace("\n", " ")) if s.strip()]
    if not sentences:
        return text[:220].strip()

    best = max(
        sentences,
        key=lambda s: (len(q_words & set(WORD_RE.findall(s.lower()))), -len(s)),
    )
    return best[:260].strip()


def synthesize_answer(
    question: str,
    chunks: list[RetrievedChunk],
) -> tuple[str, list[Citation], str]:
    """Build a citation-grounded extractive answer from retrieved chunks."""
    if not chunks:
        return (
            "No relevant documents were found for this question. Ingest documentation first or try broader keywords.",
            [],
            "offline-extractive",
        )

    citations: list[Citation] = []
    answer_lines: list[str] = []

    for idx, ch in enumerate(chunks, start=1):
        cit_id = f"[{idx}]"
        quote = _best_sentence(ch.content, question)
        citations.append(
            Citation(
                citation_id=cit_id,
                document_id=ch.document_id,
                document_title=ch.document_title,
                heading=ch.heading,
                chunk_index=ch.chunk_index,
                score=ch.score,
                bm25_rank=ch.bm25_rank,
                vector_rank=ch.vector_rank,
                quote=quote,
            )
        )
        answer_lines.append(f"{quote} {cit_id}")

    answer = " ".join(answer_lines)
    return answer, citations, "offline-extractive"
