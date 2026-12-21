"""SQLite FTS5 (BM25) + TF-IDF cosine hybrid store with Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.chunker import chunk_markdown


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: int
    document_title: str
    source: str
    heading: str
    chunk_index: int
    content: str
    score: float
    bm25_rank: int | None
    vector_rank: int | None


class HybridDocumentStore:
    """Stores documents and chunks in SQLite with FTS5 BM25 and in-memory TF-IDF vectors."""

    def __init__(
        self,
        db_path: str = "./data/documind.db",
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        rrf_k: int = 60,
    ) -> None:
        self.db_path = db_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.rrf_k = rrf_k

        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self._chunk_rows: list[dict] = []
        self._rebuild_vector_index()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                heading TEXT NOT NULL,
                content TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                heading,
                content,
                tokenize='porter unicode61'
            );
            """
        )
        self._conn.commit()

    def _rebuild_vector_index(self) -> None:
        rows = self._conn.execute(
            """
            SELECT c.id AS chunk_id, c.document_id, d.title AS document_title,
                   d.source, c.heading, c.chunk_index, c.content
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.id
            """
        ).fetchall()
        self._chunk_rows = [dict(r) for r in rows]

        if not self._chunk_rows:
            self._vectorizer = None
            self._tfidf_matrix = None
            return

        corpus = [f"{r['heading']}\n{r['content']}" for r in self._chunk_rows]
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

    def add_document(self, title: str, content: str, source: str = "manual") -> dict:
        created_at = datetime.now(timezone.utc).isoformat()
        chunks = chunk_markdown(
            content,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO documents (title, source, content, created_at) VALUES (?, ?, ?, ?)",
            (title.strip(), source.strip(), content, created_at),
        )
        doc_id = int(cur.lastrowid)

        for ch in chunks:
            cur.execute(
                "INSERT INTO chunks (document_id, chunk_index, heading, content) VALUES (?, ?, ?, ?)",
                (doc_id, ch.chunk_index, ch.heading, ch.content),
            )
            chunk_id = int(cur.lastrowid)
            cur.execute(
                "INSERT INTO chunks_fts (chunk_id, heading, content) VALUES (?, ?, ?)",
                (chunk_id, ch.heading, ch.content),
            )

        self._conn.commit()
        self._rebuild_vector_index()
        return {
            "id": doc_id,
            "title": title.strip(),
            "source": source.strip(),
            "chunk_count": len(chunks),
            "created_at": created_at,
        }

    def list_documents(self) -> list[dict]:
        rows = self._conn.execute(
            """
            SELECT d.id, d.title, d.source, d.created_at,
                   COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, document_id: int) -> bool:
        chunk_ids = [
            int(r["id"])
            for r in self._conn.execute(
                "SELECT id FROM chunks WHERE document_id = ?", (document_id,)
            ).fetchall()
        ]
        cur = self._conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        for cid in chunk_ids:
            self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
        self._conn.commit()
        deleted = cur.rowcount > 0
        if deleted:
            self._rebuild_vector_index()
        return deleted

    def _bm25_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        tokens = TOKEN_RE.findall(query.lower())
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:16])
        rows = self._conn.execute(
            """
            SELECT CAST(chunk_id AS INTEGER) AS chunk_id, bm25(chunks_fts) AS rank_score
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY rank_score
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        return [(int(r["chunk_id"]), float(-r["rank_score"])) for r in rows]

    def _vector_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        if not self._vectorizer or self._tfidf_matrix is None or not self._chunk_rows:
            return []
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        if not np.any(sims > 0):
            return []
        top_indices = np.argsort(sims)[::-1][:limit]
        return [
            (int(self._chunk_rows[i]["chunk_id"]), float(sims[i]))
            for i in top_indices
            if sims[i] > 0
        ]

    def retrieve(self, query: str, top_k: int = 3, mode: str = "hybrid") -> list[RetrievedChunk]:
        if not self._chunk_rows:
            return []

        by_id = {int(r["chunk_id"]): r for r in self._chunk_rows}
        pool = max(top_k * 3, 10)

        bm25_hits = self._bm25_search(query, pool) if mode in ("hybrid", "bm25") else []
        vec_hits = self._vector_search(query, pool) if mode in ("hybrid", "vector") else []

        bm25_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(bm25_hits)}
        vec_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(vec_hits)}
        bm25_scores = dict(bm25_hits)
        vec_scores = dict(vec_hits)

        candidates = set(bm25_ranks) | set(vec_ranks)
        scored: list[tuple[int, float]] = []

        for cid in candidates:
            if mode == "bm25":
                score = bm25_scores.get(cid, 0.0)
            elif mode == "vector":
                score = vec_scores.get(cid, 0.0)
            else:
                score = 0.0
                if cid in bm25_ranks:
                    score += 1.0 / (self.rrf_k + bm25_ranks[cid])
                if cid in vec_ranks:
                    score += 1.0 / (self.rrf_k + vec_ranks[cid])
            scored.append((cid, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        results: list[RetrievedChunk] = []
        for cid, score in scored[:top_k]:
            row = by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    document_id=int(row["document_id"]),
                    document_title=str(row["document_title"]),
                    source=str(row["source"]),
                    heading=str(row["heading"]),
                    chunk_index=int(row["chunk_index"]),
                    content=str(row["content"]),
                    score=round(score, 5),
                    bm25_rank=bm25_ranks.get(cid),
                    vector_rank=vec_ranks.get(cid),
                )
            )
        return results

    def ingest_directory(self, directory: Path) -> int:
        existing_sources = {d["source"] for d in self.list_documents()}
        added = 0
        for file_path in sorted(directory.glob("*.md")):
            source = file_path.name
            if source in existing_sources:
                continue
            text = file_path.read_text(encoding="utf-8")
            title = file_path.stem.replace("_", " ").title()
            self.add_document(title=title, content=text, source=source)
            added += 1
        return added

    def close(self) -> None:
        self._conn.close()
