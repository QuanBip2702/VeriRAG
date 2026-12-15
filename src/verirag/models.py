"""Pydantic schemas for VeriRAG ingestion, retrieval, verification, and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["bm25", "dense", "hybrid_rrf"]


class DocumentInput(BaseModel):
    """Input document payload submitted to the ingestion pipeline."""

    doc_id: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=10)
    source: str = Field(default="manual", max_length=200)


class Chunk(BaseModel):
    """Deterministic text chunk with heading context."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    token_count: int


class SearchHit(BaseModel):
    """Ranked retrieval result with per-retriever breakdown."""

    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


class ClaimVerification(BaseModel):
    """Sentence-level grounding audit against cited chunks."""

    sentence: str
    cited_ids: list[str]
    supported: bool
    overlap_score: float
    numeric_mismatch: bool = False
    reason: str = ""


class QueryRequest(BaseModel):
    """Request payload for /query and /query/stream."""

    question: str = Field(min_length=2, max_length=1000)
    mode: RetrievalMode = "hybrid_rrf"
    top_k: int = Field(default=4, ge=1, le=12)
    min_confidence: float = Field(default=0.014, ge=0.0, le=1.0)
    use_ollama: bool = False
    ollama_model: str = "tft-qwen3-0.6b:latest"


class QueryResponse(BaseModel):
    """Grounded RAG answer paired with citations and verification metrics."""

    question: str
    mode: RetrievalMode
    abstained: bool
    answer: str
    citations: list[SearchHit]
    claim_checks: list[ClaimVerification]
    faithfulness_score: float
    citation_precision: float
    latency_ms: float
    backend_used: str


class EvalCase(BaseModel):
    """Single automated RAG benchmark case."""

    case_id: str
    question: str
    expected_doc_ids: list[str]
    expected_keywords: list[str] = Field(default_factory=list)
    should_abstain: bool = False


class EvalModeMetrics(BaseModel):
    """Aggregated IR + grounding + latency metrics for one retrieval mode."""

    mode: RetrievalMode
    total_cases: int
    answerable_cases: int
    recall_at_1: float
    recall_at_3: float
    mrr_at_5: float
    avg_faithfulness: float
    avg_citation_precision: float
    abstention_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float


class EvalReport(BaseModel):
    """Comparison across BM25, Dense, and Hybrid RRF retrieval modes."""

    corpus_documents: int
    corpus_chunks: int
    total_cases: int
    results: list[EvalModeMetrics]
