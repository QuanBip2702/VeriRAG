"""Automated multi-mode RAG benchmark comparing BM25, Dense, and Hybrid RRF."""

from __future__ import annotations

import asyncio
import json
import statistics
from pathlib import Path

from verirag.engine import VeriRAGEngine
from verirag.models import (
    DocumentInput,
    EvalCase,
    EvalModeMetrics,
    EvalReport,
    QueryRequest,
    RetrievalMode,
)

DEFAULT_CORPUS: list[DocumentInput] = [
    DocumentInput(
        doc_id="k8s_ops",
        title="Kubernetes Pod Scheduling & Resilience",
        content=(
            "# Pod Anti-Affinity & High Availability\n"
            "Configure podAntiAffinity with topologyKey kubernetes.io/hostname so replicas run across "
            "distinct worker nodes instead of co-locating on one node. Liveness and readiness probes on "
            "/health/ detect stalled workers without interrupting RollingUpdate deployments where maxUnavailable is 0.\n"
            "# Flannel CNI Networking\n"
            "When bootstrapping a kubeadm cluster with Flannel CNI, pass --pod-network-cidr=10.244.0.0/16 "
            "to kubeadm init and align containerd SystemdCgroup = true to prevent CoreDNS CrashLoopBackOff."
        ),
    ),
    DocumentInput(
        doc_id="rl_muzero",
        title="Stochastic MuZero Architecture for Imperfect-Information Games",
        content=(
            "# Six-Network Stochastic MuZero\n"
            "Stochastic MuZero separates deterministic player actions from stochastic environment chance events "
            "using AfterstateDynamicsNetwork and AfterstatePredictionNetwork paired with a straight-through ChanceEncoder. "
            "Contractive two-hot ValueSupportEncoder stabilizes value targets across [-10, 10] discrete bins.\n"
            "# Apple Silicon MPS Throughput\n"
            "Keeping float32 precision in two-hot value transforms prevents MPS half-precision overflow while "
            "K-step unroll training executes at over 6,000 samples/sec."
        ),
    ),
    DocumentInput(
        doc_id="spring_security",
        title="Spring Boot Layered Storage & AES-256-GCM Encryption",
        content=(
            "# Object Storage & Encryption\n"
            "Documents uploaded up to 50 MB are encrypted via streaming AES-256-GCM before persisting to MinIO "
            "S3-compatible buckets with versioned soft-deletion metadata in MySQL.\n"
            "# JPA Field Encryption\n"
            "Sensitive database columns use JPA AesEncryptConverter with a 12-byte random IV and 128-bit GCM auth tag, "
            "validating DTO payloads through bean validation groups and GlobalExceptionHandler."
        ),
    ),
    DocumentInput(
        doc_id="fpga_em",
        title="Fixed-Point FPGA Electromagnetic Anomaly Pipeline",
        content=(
            "# Time-Domain Q1.11 DSP Pipeline\n"
            "A 2-FF reset synchronizer feeds a 4-tap signed FIR moving average filter, a 2-stage restoring binary "
            "integer square root module for RMS, and a raw pre-filter slew/ZCR extractor.\n"
            "# Spectral Mode & Formal Proofs\n"
            "Spectral mode packs 8 quantized UQ8.0 features via SIPO into a 6-way parallel Manhattan L1 distance tree. "
            "Exhaustive verification covers all 4,194,304 22-bit isqrt inputs and 352 RTL co-simulation windows."
        ),
    ),
    DocumentInput(
        doc_id="llm_serving",
        title="Quantized Local LLM Serving & Consistency Guards",
        content=(
            "# Ollama Metal Quantization\n"
            "Serving Q8_0 GGUF models over Ollama Metal achieves 190 to 202 tokens/sec on Apple M4 Pro with "
            "an OpenAI-compatible HTTP proxy exposing chat completions.\n"
            "# Deterministic Post-Generation Guards\n"
            "A deterministic carry-lock consistency guard filters hallucinated unit or item suggestions that conflict "
            "with live OCR board state before displaying advice to the user."
        ),
    ),
    DocumentInput(
        doc_id="hybrid_rag",
        title="Hybrid Retrieval & Citation Grounding Best Practices",
        content=(
            "# Reciprocal Rank Fusion\n"
            "Combining sparse BM25 lexical matching with dense semantic vectors via Reciprocal Rank Fusion (k=60) "
            "handles both exact error codes and paraphrased queries without tuning brittle linear weights.\n"
            "# Grounding & Abstention\n"
            "Sentence-level claim verification checks numeric fidelity against cited chunks and triggers an abstention "
            "gate when retrieval confidence falls below threshold."
        ),
    ),
]

DEFAULT_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="q01",
        question="Which CIDR flag is required during kubeadm init for Flannel CNI?",
        expected_doc_ids=["k8s_ops"],
    ),
    EvalCase(
        case_id="q02",
        question="How does Kubernetes spread pod replicas across separate worker nodes?",
        expected_doc_ids=["k8s_ops"],
    ),
    EvalCase(
        case_id="q03",
        question="How does Stochastic MuZero model random chance transitions separately from player actions?",
        expected_doc_ids=["rl_muzero"],
    ),
    EvalCase(
        case_id="q04",
        question="Why must ValueSupportEncoder use float32 on Apple Silicon MPS?",
        expected_doc_ids=["rl_muzero"],
    ),
    EvalCase(
        case_id="q05",
        question="What encryption algorithm and upload limit protect MinIO documents in Spring Boot?",
        expected_doc_ids=["spring_security"],
    ),
    EvalCase(
        case_id="q06",
        question="How are database columns encrypted transparently in JPA?",
        expected_doc_ids=["spring_security"],
    ),
    EvalCase(
        case_id="q07",
        question="How many 22-bit inputs were covered by the exhaustive isqrt formal verification?",
        expected_doc_ids=["fpga_em"],
    ),
    EvalCase(
        case_id="q08",
        question="How does FPGA spectral mode compute distance over UQ8.0 features?",
        expected_doc_ids=["fpga_em"],
    ),
    EvalCase(
        case_id="q09",
        question="What token generation throughput was measured for Q8_0 models via Ollama Metal?",
        expected_doc_ids=["llm_serving"],
    ),
    EvalCase(
        case_id="q10",
        question="How does the carry-lock guard prevent hallucinated local LLM advice?",
        expected_doc_ids=["llm_serving"],
    ),
    EvalCase(
        case_id="q11",
        question="Why combine sparse BM25 and dense vectors using Reciprocal Rank Fusion?",
        expected_doc_ids=["hybrid_rag"],
    ),
    EvalCase(
        case_id="q12",
        question="What triggers the abstention gate during RAG claim verification?",
        expected_doc_ids=["hybrid_rag"],
    ),
    # Paraphrased / fuzzy terminology cases favoring hybrid + dense
    EvalCase(
        case_id="q13",
        question="fixing CoreDNS crash loops in containerd cgroup systemd setups",
        expected_doc_ids=["k8s_ops"],
    ),
    EvalCase(
        case_id="q14",
        question="preventing invented numbers in generated explanations with numeric checking",
        expected_doc_ids=["hybrid_rag"],
    ),
    # Unanswerable out-of-domain adversarial queries -> must abstain!
    EvalCase(
        case_id="q15",
        question="What is the quarterly revenue of NVIDIA in Q3 2029?",
        expected_doc_ids=[],
        should_abstain=True,
    ),
    EvalCase(
        case_id="q16",
        question="How to bake sourdough croissants with French butter?",
        expected_doc_ids=[],
        should_abstain=True,
    ),
]


async def run_evaluation(
    engine: VeriRAGEngine | None = None,
    cases: list[EvalCase] | None = None,
    modes: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid_rrf"),
) -> EvalReport:
    """Evaluate retrieval + grounding + abstention + latency across all modes."""
    if engine is None:
        engine = VeriRAGEngine()
        engine.ingest_many(DEFAULT_CORPUS)
    eval_cases = cases or DEFAULT_EVAL_CASES

    mode_results: list[EvalModeMetrics] = []
    for mode in modes:
        r1 = 0
        r3 = 0
        mrr_sum = 0.0
        answerable = 0
        faith_scores: list[float] = []
        cite_scores: list[float] = []
        abstain_correct = 0
        latencies: list[float] = []

        for case in eval_cases:
            min_conf = 0.22 if mode != "dense" else 0.16
            resp = await engine.query(
                QueryRequest(
                    question=case.question,
                    mode=mode,
                    top_k=5,
                    min_confidence=min_conf,
                    use_ollama=False,
                )
            )
            latencies.append(resp.latency_ms)

            if case.should_abstain:
                if resp.abstained:
                    abstain_correct += 1
                continue

            if not resp.abstained:
                abstain_correct += 1
                faith_scores.append(resp.faithfulness_score)
                cite_scores.append(resp.citation_precision)

            answerable += 1
            retrieved_docs: list[str] = []
            for h in resp.citations:
                if h.chunk.doc_id not in retrieved_docs:
                    retrieved_docs.append(h.chunk.doc_id)

            expected = set(case.expected_doc_ids)
            if retrieved_docs and retrieved_docs[0] in expected:
                r1 += 1
            if any(d in expected for d in retrieved_docs[:3]):
                r3 += 1
            for rank_idx, doc_id in enumerate(retrieved_docs[:5], start=1):
                if doc_id in expected:
                    mrr_sum += 1.0 / rank_idx
                    break

        sorted_lat = sorted(latencies)
        p50 = statistics.median(sorted_lat) if sorted_lat else 0.0
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0

        mode_results.append(
            EvalModeMetrics(
                mode=mode,
                total_cases=len(eval_cases),
                answerable_cases=answerable,
                recall_at_1=round(r1 / max(answerable, 1), 3),
                recall_at_3=round(r3 / max(answerable, 1), 3),
                mrr_at_5=round(mrr_sum / max(answerable, 1), 3),
                avg_faithfulness=round(sum(faith_scores) / max(len(faith_scores), 1), 3),
                avg_citation_precision=round(sum(cite_scores) / max(len(cite_scores), 1), 3),
                abstention_accuracy=round(abstain_correct / max(len(eval_cases), 1), 3),
                p50_latency_ms=round(p50, 2),
                p95_latency_ms=round(p95, 2),
            )
        )

    return EvalReport(
        corpus_documents=len(engine.retriever.documents),
        corpus_chunks=len(engine.retriever.chunks),
        total_cases=len(eval_cases),
        results=mode_results,
    )


def main() -> None:
    report = asyncio.run(run_evaluation())
    out_dir = Path(__file__).resolve().parents[2] / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "eval_benchmark.json"
    out_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(json.dumps(report.model_dump(), indent=2))


if __name__ == "__main__":
    main()
