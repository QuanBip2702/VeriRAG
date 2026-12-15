# VeriRAG — Grounded Hybrid RAG & Automated Evaluation Platform

Production-oriented **Retrieval-Augmented Generation (RAG)** and **Automated LLM Evaluation** service built with **FastAPI**, **Pydantic v2**, **SQLite persistence**, **Server-Sent Events (SSE) streaming**, and a deterministic **Claim-Level Citation & Numeric Fidelity Verifier**. Supports local **Ollama** models (`tft-qwen3-0.6b`, `gemma4`) as well as a zero-key extractive fallback for reproducible CI benchmarking.

## Architecture

```
Query ──► HybridRetriever (SQLite + In-Memory Index)
             ├── BM25Okapi (Sparse Lexical Scoring)
             ├── Dense 256-dim Subword Hash Cosine Index
             └── Reciprocal Rank Fusion (RRF, k=60) + Exact-Overlap Boost
                   │
                   ▼
          Confidence Abstention Gate ──(below threshold)──► Safe Abstention Response
                   │ (grounded context)
                   ▼
          Answer Synthesizer (Local Ollama /api/chat OR Extractive Fallback, SSE Stream)
                   │
                   ▼
          Claim Verifier (Citation Tag Check + Content Overlap + Numeric Fidelity Guard)
                   │
                   ▼
          Response + Prometheus Metrics (/metrics) + Eval Harness (Recall@K, MRR@5, p95)
```

## Key Features
- **Hybrid Search & Persistence:** Markdown heading-aware overlapping chunker (`chunker.py`), SQLite document store, sparse BM25Okapi, 256-dim subword dense vector search, and Reciprocal Rank Fusion (`hybrid_rrf`).
- **Hallucination & Numeric Guard:** Sentence-level verifier (`verifier.py`) checks every `[doc_id#cN]` citation for valid chunk reference, lexical overlap, and numeric consistency (catching fabricated percentages/latencies), plus an out-of-domain **Abstention Gate**.
- **Streaming API & Workbench UI:** FastAPI endpoints (`/ingest`, `/query`, `/query/stream` SSE, `/eval/run`, `/metrics`, `/health`) paired with an interactive HTML workbench at `/`.
- **Automated Eval Harness (`src/verirag/eval_harness.py`):** Compares `bm25`, `dense`, and `hybrid_rrf` across answerable + adversarial unanswerable queries.

## Verified Evaluation Metrics (`python -m verirag.eval_harness`, 16-case suite)

| Retrieval Mode | Recall@1 | Recall@3 | MRR@5 | Faithfulness | Citation Prec. | Abstention Acc. | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bm25`** | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 93.8% | 0.14 | 0.30 |
| **`dense`** | 92.9% | 100.0% | 0.952 | 100.0% | 100.0% | 87.5% | 0.14 | 0.18 |
| **`hybrid_rrf`** | 92.9% | 100.0% | 0.952 | 100.0% | 100.0% | 93.8% | 0.14 | 0.16 |

- **Tests & Lint:** `5/5` `pytest` tests passing (`0.35s`), `0` `ruff` warnings.

## Quick Start
```bash
uv sync --all-groups
uv run ruff check src tests
uv run pytest -v
PYTHONPATH=src uv run python -m verirag.eval_harness
uv run uvicorn verirag.api:app --reload --port 8000
```
Open `http://127.0.0.1:8000/` for the interactive workbench or `http://127.0.0.1:8000/docs` for Swagger UI.
