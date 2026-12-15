"""Heading-aware overlapping text chunker."""

from __future__ import annotations

import re

from verirag.models import Chunk, DocumentInput

_WORD_RE = re.compile(r"[A-Za-z0-9_.\-%/]+")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,4}\s+(.+?)\s*$")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric/technical tokenizer preserving versions and metrics."""
    return [tok.lower() for tok in _WORD_RE.findall(text)]


def chunk_document(
    doc: DocumentInput,
    *,
    max_words: int = 85,
    overlap_words: int = 20,
) -> list[Chunk]:
    """Split a document into deterministic overlapping chunks retaining Markdown headings."""
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    lines = doc.content.splitlines()
    sections: list[tuple[str, list[str]]] = []
    cur_section = doc.title
    buf: list[str] = []

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            if buf:
                sections.append((cur_section, buf))
                buf = []
            cur_section = m.group(1).strip()
        elif line.strip():
            buf.append(line.strip())
    if buf:
        sections.append((cur_section, buf))

    chunks: list[Chunk] = []
    idx = 0
    step = max(1, max_words - overlap_words)
    for sec_title, sec_lines in sections:
        words = " ".join(sec_lines).split()
        if not words:
            continue
        start = 0
        while start < len(words):
            window = words[start : start + max_words]
            body = f"[{sec_title}] " + " ".join(window)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#c{idx}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=sec_title,
                    text=body,
                    token_count=len(window),
                )
            )
            idx += 1
            if start + max_words >= len(words):
                break
            start += step
    return chunks
