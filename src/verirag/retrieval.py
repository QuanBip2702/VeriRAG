"""Hybrid retrieval engine: BM25Okapi + Subword Dense Projection + RRF Fusion."""

from __future__ import annotations

import hashlib
import math
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

from verirag.chunker import chunk_document, tokenize
from verirag.models import Chunk, DocumentInput, RetrievalMode, SearchHit

_DENSE_DIM = 256


def _char_ngrams(text: str, n: int = 3) -> list[str]:
    clean = f" {text.lower()} "
    if len(clean) < n:
        return [clean]
    return [clean[i : i + n] for i in range(len(clean) - n + 1)]


def _hash_embed(text: str, dim: int = _DENSE_DIM) -> np.ndarray:
    """Deterministic subword + token signed-hash dense embedding (L2-normalized)."""
    vec = np.zeros(dim, dtype=np.float32)
    for tok in tokenize(text):
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += 2.0 * sign
    for gram in _char_ngrams(text, 3):
        h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "little")
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += 0.5 * sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec


class HybridRetriever:
    """In-memory hybrid vector + BM25 index backed by optional SQLite persistence."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path
        self.documents: dict[str, DocumentInput] = {}
        self.chunks: list[Chunk] = []
        self._chunk_by_id: dict[str, Chunk] = {}
        self._doc_freqs: Counter[str] = Counter()
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avg_dl: float = 0.0
        self._dense_matrix: np.ndarray = np.zeros((0, _DENSE_DIM), dtype=np.float32)
        if db_path is not None:
            self._init_db(db_path)
            self._load_db()

    def _init_db(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _load_db(self) -> None:
        if self.db_path is None or not self.db_path.exists():
            return
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT doc_id, title, content, source FROM documents").fetchall()
        for doc_id, title, content, source in rows:
            self.documents[doc_id] = DocumentInput(doc_id=doc_id, title=title, content=content, source=source)
        if self.documents:
            self._rebuild_index()

    def ingest(self, doc: DocumentInput) -> int:
        """Insert or replace a document and rebuild sparse + dense indices."""
        self.documents[doc.doc_id] = doc
        if self.db_path is not None:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO documents (doc_id, title, content, source)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        title = excluded.title,
                        content = excluded.content,
                        source = excluded.source
                    """,
                    (doc.doc_id, doc.title, doc.content, doc.source),
                )
                conn.commit()
        new_chunks = self._rebuild_index()
        return new_chunks

    def ingest_many(self, docs: list[DocumentInput]) -> int:
        """Batch-ingest documents with a single index rebuild."""
        for doc in docs:
            self.documents[doc.doc_id] = doc
            if self.db_path is not None:
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute(
                        """
                        INSERT INTO documents (doc_id, title, content, source)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(doc_id) DO UPDATE SET
                            title = excluded.title,
                            content = excluded.content,
                            source = excluded.source
                        """,
                        (doc.doc_id, doc.title, doc.content, doc.source),
                    )
                    conn.commit()
        return self._rebuild_index()

    def _rebuild_index(self) -> int:
        self.chunks = []
        for doc in self.documents.values():
            self.chunks.extend(chunk_document(doc))
        self._chunk_by_id = {c.chunk_id: c for c in self.chunks}
        self._term_freqs = []
        self._doc_freqs = Counter()
        self._doc_lens = []

        dense_rows: list[np.ndarray] = []
        for chunk in self.chunks:
            toks = tokenize(chunk.text)
            tf = Counter(toks)
            self._term_freqs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                self._doc_freqs[term] += 1
            dense_rows.append(_hash_embed(chunk.text))

        self._avg_dl = sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 0.0
        self._dense_matrix = np.vstack(dense_rows) if dense_rows else np.zeros((0, _DENSE_DIM), dtype=np.float32)
        return len(self.chunks)

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float64)
        if n_docs == 0 or not query_tokens:
            return scores
        avg_dl = max(self._avg_dl, 1.0)
        for q in query_tokens:
            df = self._doc_freqs.get(q, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for idx, tf_map in enumerate(self._term_freqs):
                tf = tf_map.get(q, 0)
                if tf == 0:
                    continue
                dl = self._doc_lens[idx]
                denom = tf + k1 * (1.0 - b + b * dl / avg_dl)
                scores[idx] += idf * (tf * (k1 + 1.0)) / denom
        return scores

    def _dense_scores(self, query: str) -> np.ndarray:
        if len(self.chunks) == 0:
            return np.zeros(0, dtype=np.float64)
        q_vec = _hash_embed(query)
        return (self._dense_matrix @ q_vec).astype(np.float64)

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rrf",
        top_k: int = 4,
    ) -> tuple[list[SearchHit], float]:
        """Search chunks using bm25, dense, or hybrid RRF. Returns (hits, max_lexical_overlap)."""
        if not self.chunks:
            return [], 0.0

        q_tokens = tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        dense = self._dense_scores(query)

        bm25_order = np.argsort(-bm25)
        dense_order = np.argsort(-dense)
        bm25_rank = {int(idx): r + 1 for r, idx in enumerate(bm25_order) if bm25[idx] > 0}
        dense_rank = {int(idx): r + 1 for r, idx in enumerate(dense_order)}

        q_set = set(q_tokens)
        scored: list[tuple[int, float]] = []
        if mode == "bm25":
            for idx in bm25_order[:top_k]:
                scored.append((int(idx), float(bm25[idx])))
        elif mode == "dense":
            for idx in dense_order[:top_k]:
                scored.append((int(idx), float(dense[idx])))
        else:
            rrf_k = 60.0
            for idx in range(len(self.chunks)):
                r_score = 0.0
                if idx in bm25_rank:
                    r_score += 1.0 / (rrf_k + bm25_rank[idx])
                r_score += 0.85 / (rrf_k + dense_rank[idx])
                # Exact phrase / multi-token overlap bonus
                c_tokens = set(self._term_freqs[idx].keys())
                overlap_ratio = len(q_set & c_tokens) / max(len(q_set), 1)
                r_score += 0.015 * overlap_ratio
                scored.append((idx, r_score))
            scored.sort(key=lambda item: item[1], reverse=True)
            scored = scored[:top_k]

        hits = [
            SearchHit(
                chunk=self.chunks[idx],
                score=round(score, 5),
                bm25_rank=bm25_rank.get(idx),
                dense_rank=dense_rank.get(idx),
            )
            for idx, score in scored
        ]

        # Confidence signal combining content-token overlap, normalized BM25, and dense similarity
        _stop = {
            "the",
            "and",
            "for",
            "with",
            "that",
            "this",
            "from",
            "are",
            "was",
            "were",
            "what",
            "how",
            "why",
            "which",
            "when",
        }
        q_content = {t for t in q_set if len(t) > 2 and t not in _stop}
        top_bm25 = float(bm25[bm25_order[0]]) if len(bm25_order) else 0.0
        top_dense = float(dense[dense_order[0]]) if len(dense_order) else 0.0
        top_overlap = 0.0
        if hits and q_content:
            c_tok = set(tokenize(hits[0].chunk.text))
            top_overlap = len(q_content & c_tok) / len(q_content)
        confidence = min(1.0, 0.45 * top_overlap + 0.35 * min(top_bm25 / 8.0, 1.0) + 0.20 * max(0.0, top_dense))
        return hits, round(confidence, 4)
