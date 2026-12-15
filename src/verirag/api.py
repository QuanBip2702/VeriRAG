"""FastAPI REST & SSE server for VeriRAG."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, StreamingResponse

from verirag.engine import ABSTAIN_MSG, VeriRAGEngine
from verirag.eval_harness import DEFAULT_CORPUS, run_evaluation
from verirag.llm import stream_answer_tokens
from verirag.models import DocumentInput, EvalReport, QueryRequest, QueryResponse
from verirag.verifier import verify_answer_claims

STATIC_DIR = Path(__file__).resolve().parents[2] / "static"


def create_app(db_path: Path | None = None, *, seed_default: bool = True) -> FastAPI:
    """Create configured FastAPI app with optional SQLite persistence."""
    resolved_db = db_path
    if resolved_db is None and os.environ.get("VERIRAG_DB_PATH"):
        resolved_db = Path(os.environ["VERIRAG_DB_PATH"])
    engine = VeriRAGEngine(db_path=resolved_db)
    if seed_default and not engine.retriever.documents:
        engine.ingest_many(DEFAULT_CORPUS)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield

    app = FastAPI(
        title="VeriRAG — Grounded Hybrid RAG & Eval Platform",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.engine = engine

    @app.get("/")
    async def root() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "documents": len(engine.retriever.documents),
            "chunks": len(engine.retriever.chunks),
            "queries": engine.total_queries,
        }

    @app.get("/documents")
    async def list_documents() -> list[dict[str, str]]:
        return [{"doc_id": d.doc_id, "title": d.title, "source": d.source} for d in engine.retriever.documents.values()]

    @app.post("/ingest")
    async def ingest_document(doc: DocumentInput) -> dict[str, object]:
        total_chunks = engine.ingest(doc)
        return {
            "doc_id": doc.doc_id,
            "indexed_documents": len(engine.retriever.documents),
            "total_chunks": total_chunks,
        }

    @app.post("/query", response_model=QueryResponse)
    async def query_rag(req: QueryRequest) -> QueryResponse:
        return await engine.query(req)

    @app.post("/query/stream")
    async def query_stream(req: QueryRequest) -> StreamingResponse:
        async def event_gen() -> AsyncIterator[str]:
            hits, confidence = engine.retriever.search(req.question, mode=req.mode, top_k=req.top_k)
            if not hits or confidence < req.min_confidence:
                yield f"data: {json.dumps({'type': 'token', 'delta': ABSTAIN_MSG})}\n\n"
                abstain_done = {
                    "type": "done",
                    "abstained": True,
                    "faithfulness_score": 1.0,
                    "citation_precision": 1.0,
                    "citations": [],
                }
                yield f"data: {json.dumps(abstain_done)}\n\n"
                return

            chunks_buf: list[str] = []
            backend = "extractive"
            async for delta, used_backend in stream_answer_tokens(
                req.question,
                hits,
                use_ollama=req.use_ollama,
                model=req.ollama_model,
            ):
                backend = used_backend
                chunks_buf.append(delta)
                yield f"data: {json.dumps({'type': 'token', 'delta': delta})}\n\n"

            full_answer = "".join(chunks_buf).strip()
            checks, faith, cite_prec = verify_answer_claims(full_answer, hits)
            done_payload = {
                "type": "done",
                "abstained": False,
                "backend_used": backend,
                "faithfulness_score": faith,
                "citation_precision": cite_prec,
                "claim_checks": [c.model_dump() for c in checks],
                "citations": [{"chunk_id": h.chunk.chunk_id, "score": h.score, "text": h.chunk.text} for h in hits],
            }
            yield f"data: {json.dumps(done_payload)}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/eval/run", response_model=EvalReport)
    async def trigger_eval() -> EvalReport:
        return await run_evaluation(engine=engine)

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=engine.prometheus_metrics(), media_type="text/plain; version=0.0.4")

    return app


app = create_app()
