"""Core VeriRAG orchestrator combining hybrid retrieval, generation, verification, and telemetry."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

from verirag.llm import generate_with_ollama, synthesize_extractive_answer
from verirag.models import DocumentInput, QueryRequest, QueryResponse
from verirag.retrieval import HybridRetriever
from verirag.verifier import verify_answer_claims

ABSTAIN_MSG = "Insufficient grounded evidence in the indexed corpus to answer this question reliably."


class VeriRAGEngine:
    """End-to-end grounded RAG engine with Prometheus-compatible telemetry."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.retriever = HybridRetriever(db_path=db_path)
        self.total_queries = 0
        self.total_abstentions = 0
        self.latencies_ms: list[float] = []
        self.faithfulness_scores: list[float] = []

    def ingest(self, doc: DocumentInput) -> int:
        return self.retriever.ingest(doc)

    def ingest_many(self, docs: list[DocumentInput]) -> int:
        return self.retriever.ingest_many(docs)

    async def query(self, req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        hits, confidence = self.retriever.search(req.question, mode=req.mode, top_k=req.top_k)

        if not hits or confidence < req.min_confidence:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._record_telemetry(latency_ms, abstained=True, faithfulness=1.0)
            return QueryResponse(
                question=req.question,
                mode=req.mode,
                abstained=True,
                answer=ABSTAIN_MSG,
                citations=hits,
                claim_checks=[],
                faithfulness_score=1.0,
                citation_precision=1.0,
                latency_ms=latency_ms,
                backend_used="abstention_gate",
            )

        if req.use_ollama:
            answer, backend = await generate_with_ollama(req.question, hits, model=req.ollama_model)
        else:
            answer = synthesize_extractive_answer(req.question, hits)
            backend = "extractive"

        checks, faith, cite_prec = verify_answer_claims(answer, hits)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._record_telemetry(latency_ms, abstained=False, faithfulness=faith)

        return QueryResponse(
            question=req.question,
            mode=req.mode,
            abstained=False,
            answer=answer,
            citations=hits,
            claim_checks=checks,
            faithfulness_score=faith,
            citation_precision=cite_prec,
            latency_ms=latency_ms,
            backend_used=backend,
        )

    def _record_telemetry(self, latency_ms: float, *, abstained: bool, faithfulness: float) -> None:
        self.total_queries += 1
        if abstained:
            self.total_abstentions += 1
        self.latencies_ms.append(latency_ms)
        self.faithfulness_scores.append(faithfulness)

    def prometheus_metrics(self) -> str:
        """Render Prometheus exposition text format metrics."""
        p50 = statistics.median(self.latencies_ms) if self.latencies_ms else 0.0
        sorted_lat = sorted(self.latencies_ms)
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0
        avg_faith = sum(self.faithfulness_scores) / len(self.faithfulness_scores) if self.faithfulness_scores else 1.0
        return "\n".join(
            [
                "# HELP verirag_documents_total Total indexed documents",
                "# TYPE verirag_documents_total gauge",
                f"verirag_documents_total {len(self.retriever.documents)}",
                "# HELP verirag_chunks_total Total indexed chunks",
                "# TYPE verirag_chunks_total gauge",
                f"verirag_chunks_total {len(self.retriever.chunks)}",
                "# HELP verirag_queries_total Total handled queries",
                "# TYPE verirag_queries_total counter",
                f"verirag_queries_total {self.total_queries}",
                "# HELP verirag_abstentions_total Total out-of-domain abstentions",
                "# TYPE verirag_abstentions_total counter",
                f"verirag_abstentions_total {self.total_abstentions}",
                "# HELP verirag_faithfulness_avg Mean claim faithfulness score",
                "# TYPE verirag_faithfulness_avg gauge",
                f"verirag_faithfulness_avg {avg_faith:.4f}",
                "# HELP verirag_query_latency_p50_ms Median query latency in ms",
                "# TYPE verirag_query_latency_p50_ms gauge",
                f"verirag_query_latency_p50_ms {p50:.3f}",
                "# HELP verirag_query_latency_p95_ms 95th percentile query latency in ms",
                "# TYPE verirag_query_latency_p95_ms gauge",
                f"verirag_query_latency_p95_ms {p95:.3f}",
                "",
            ]
        )
