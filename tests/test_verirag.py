"""Unit and integration tests for VeriRAG retrieval, grounding verifier, eval, and FastAPI."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from verirag.api import create_app
from verirag.chunker import chunk_document
from verirag.eval_harness import DEFAULT_CORPUS, run_evaluation
from verirag.models import Chunk, DocumentInput, SearchHit
from verirag.retrieval import HybridRetriever
from verirag.verifier import verify_answer_claims


def test_chunker_preserves_markdown_headings_and_overlap() -> None:
    doc = DocumentInput(
        doc_id="d1",
        title="Guide",
        content="# Alpha\n" + " ".join(f"word{i}" for i in range(110)),
    )
    chunks = chunk_document(doc, max_words=60, overlap_words=15)
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "d1#c0"
    assert chunks[0].section == "Alpha"
    assert "word55" in chunks[0].text and "word55" in chunks[1].text


def test_sqlite_persistence_and_hybrid_retrieval(tmp_path: Path) -> None:
    db = tmp_path / "rag.sqlite"
    r1 = HybridRetriever(db_path=db)
    r1.ingest_many(DEFAULT_CORPUS)
    assert len(r1.documents) == len(DEFAULT_CORPUS)

    r2 = HybridRetriever(db_path=db)
    hits, conf = r2.search("kubeadm Flannel pod-network-cidr", mode="hybrid_rrf", top_k=3)
    assert hits and hits[0].chunk.doc_id == "k8s_ops"
    assert conf > 0.2


def test_verifier_catches_numeric_hallucination_and_missing_citations() -> None:
    hit = SearchHit(
        chunk=Chunk(
            chunk_id="llm_serving#c0",
            doc_id="llm_serving",
            title="Serving",
            section="Ollama",
            text="Ollama Metal achieves 190 to 202 tokens/sec on Apple M4 Pro.",
            token_count=11,
        ),
        score=0.9,
    )
    bad_answer = "Ollama Metal achieves 999 tokens/sec on M4 Pro [llm_serving#c0]. This sentence has no citation."
    checks, faith, cite_prec = verify_answer_claims(bad_answer, [hit])
    assert len(checks) == 2
    assert checks[0].numeric_mismatch is True
    assert checks[0].supported is False
    assert checks[1].supported is False
    assert faith == 0.0
    assert cite_prec == 1.0


def test_fastapi_ingest_query_stream_eval_and_metrics(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api.sqlite", seed_default=True)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"

    ing = client.post(
        "/ingest",
        json={
            "doc_id": "custom_doc",
            "title": "Custom SLA",
            "content": "# Latency Target\nVeriRAG API p99 latency must stay below 45 ms under load.",
        },
    )
    assert ing.status_code == 200 and ing.json()["doc_id"] == "custom_doc"

    q_ok = client.post("/query", json={"question": "VeriRAG API p99 latency target"})
    assert q_ok.status_code == 200
    body = q_ok.json()
    assert body["abstained"] is False
    assert body["faithfulness_score"] == 1.0
    assert body["citation_precision"] == 1.0

    q_ood = client.post(
        "/query",
        json={"question": "Who won the 1930 World Cup underwater hockey?", "min_confidence": 0.25},
    )
    assert q_ood.status_code == 200 and q_ood.json()["abstained"] is True

    with client.stream("POST", "/query/stream", json={"question": "kubeadm Flannel CIDR"}) as resp:
        assert resp.status_code == 200
        raw_sse = "".join(resp.iter_text())
        assert '"type": "token"' in raw_sse and '"type": "done"' in raw_sse

    ev = client.post("/eval/run")
    assert ev.status_code == 200 and len(ev.json()["results"]) == 3

    met = client.get("/metrics")
    assert met.status_code == 200 and "verirag_queries_total" in met.text


def test_eval_harness_benchmark_meets_quality_bars() -> None:
    report = asyncio.run(run_evaluation())
    by_mode = {r.mode: r for r in report.results}
    hybrid = by_mode["hybrid_rrf"]
    assert hybrid.recall_at_1 >= 0.85
    assert hybrid.recall_at_3 >= 0.95
    assert hybrid.avg_faithfulness >= 0.95
    assert hybrid.abstention_accuracy >= 0.90
