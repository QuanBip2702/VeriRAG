"""Grounded answer synthesis backends (Ollama local + deterministic extractive fallback)."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

import httpx

from verirag.chunker import tokenize
from verirag.models import SearchHit

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def synthesize_extractive_answer(question: str, hits: list[SearchHit], max_sentences: int = 3) -> str:
    """Build a strictly grounded, cited answer directly from retrieved chunk sentences."""
    if not hits:
        return "Insufficient grounded evidence in the indexed corpus to answer this question."

    q_toks = set(tokenize(question))
    candidates: list[tuple[float, str, str]] = []
    seen: set[str] = set()

    for hit_idx, hit in enumerate(hits):
        # Strip leading [Section] prefix for cleaner output sentences
        body = re.sub(r"^\[[^\]]+\]\s*", "", hit.chunk.text).strip()
        for sent in _SENT_RE.split(body):
            s = sent.strip().rstrip(".")
            if len(s) < 18:
                continue
            norm = s.lower()
            if norm in seen:
                continue
            seen.add(norm)
            s_toks = set(tokenize(s))
            overlap = len(q_toks & s_toks) / max(len(q_toks), 1)
            rank_bonus = 0.25 / (hit_idx + 1)
            candidates.append((overlap + rank_bonus, s, hit.chunk.chunk_id))

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen = candidates[:max_sentences]
    if not chosen:
        top = hits[0]
        body = re.sub(r"^\[[^\]]+\]\s*", "", top.chunk.text).strip()
        return f"{body} [{top.chunk.chunk_id}]."

    return " ".join(f"{sent} [{cid}]." for _, sent, cid in chosen)


async def generate_with_ollama(
    question: str,
    hits: list[SearchHit],
    *,
    model: str = "tft-qwen3-0.6b:latest",
    base_url: str = "http://127.0.0.1:11434",
    timeout_sec: float = 15.0,
) -> tuple[str, str]:
    """Generate a cited answer via local Ollama; falls back to extractive synthesis if unavailable."""
    context_lines = "\n".join(f"[{h.chunk.chunk_id}] {h.chunk.text}" for h in hits)
    prompt = (
        "Answer the question using ONLY the facts below. "
        "Cite the exact chunk tag like [doc_id#c0] at the end of every sentence.\n\n"
        f"Context:\n{context_lines}\n\nQuestion: {question}\nAnswer:"
    )
    try:
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(
                f"{base_url.rstrip('/')}/api/chat",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 220},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = (data.get("message") or {}).get("content", "").strip()
            if text:
                return text, f"ollama:{model}"
    except Exception:
        pass
    return synthesize_extractive_answer(question, hits), "extractive_fallback"


async def stream_answer_tokens(
    question: str,
    hits: list[SearchHit],
    *,
    use_ollama: bool = False,
    model: str = "tft-qwen3-0.6b:latest",
    base_url: str = "http://127.0.0.1:11434",
) -> AsyncIterator[tuple[str, str]]:
    """Yield (token_delta, backend_name) chunks for Server-Sent Events."""
    if use_ollama:
        context_lines = "\n".join(f"[{h.chunk.chunk_id}] {h.chunk.text}" for h in hits)
        prompt = (
            "Answer using ONLY the context below and cite [chunk_id] on every sentence.\n\n"
            f"{context_lines}\n\nQuestion: {question}\nAnswer:"
        )
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                async with client.stream(
                    "POST",
                    f"{base_url.rstrip('/')}/api/chat",
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": True,
                        "options": {"temperature": 0.1, "num_predict": 220},
                    },
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        obj = json.loads(line)
                        delta = (obj.get("message") or {}).get("content", "")
                        if delta:
                            yield delta, f"ollama:{model}"
                    return
        except Exception:
            pass

    answer = synthesize_extractive_answer(question, hits)
    words = answer.split(" ")
    for i, word in enumerate(words):
        suffix = " " if i < len(words) - 1 else ""
        yield word + suffix, "extractive"
