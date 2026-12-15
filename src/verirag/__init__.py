"""VeriRAG — Grounded Hybrid RAG & Automated LLM Evaluation Platform."""

from verirag.engine import VeriRAGEngine
from verirag.models import (
    ClaimVerification,
    DocumentInput,
    EvalCase,
    EvalReport,
    QueryRequest,
    QueryResponse,
)

__all__ = [
    "ClaimVerification",
    "DocumentInput",
    "EvalCase",
    "EvalReport",
    "QueryRequest",
    "QueryResponse",
    "VeriRAGEngine",
]
