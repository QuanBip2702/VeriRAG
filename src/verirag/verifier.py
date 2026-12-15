"""Sentence-level claim grounding & numeric hallucination verifier."""

from __future__ import annotations

import re

from verirag.chunker import tokenize
from verirag.models import ClaimVerification, SearchHit

_CITE_RE = re.compile(r"\[([A-Za-z0-9_.\-]+#c\d+)\]")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")

_STOPWORDS = frozenset(
    {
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
        "have",
        "has",
        "into",
        "using",
        "used",
        "via",
        "can",
        "will",
        "not",
        "all",
        "its",
        "their",
        "over",
        "under",
        "between",
    }
)


def _content_tokens(text: str) -> set[str]:
    clean = _CITE_RE.sub("", text)
    return {t for t in tokenize(clean) if len(t) > 2 and t not in _STOPWORDS}


def verify_answer_claims(
    answer: str,
    hits: list[SearchHit],
    *,
    min_overlap: float = 0.28,
) -> tuple[list[ClaimVerification], float, float]:
    """Verify every answer sentence against its cited chunks.

    Returns (claim_checks, faithfulness_score, citation_precision).
    """
    chunk_map = {h.chunk.chunk_id: h.chunk.text for h in hits}
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(answer.strip()) if s.strip()]
    if not sentences:
        return [], 0.0, 0.0

    checks: list[ClaimVerification] = []
    valid_cites = 0
    total_cites = 0

    for sent in sentences:
        cited = _CITE_RE.findall(sent)
        total_cites += len(cited)
        known_cited = [cid for cid in cited if cid in chunk_map]
        valid_cites += len(known_cited)

        if not known_cited:
            checks.append(
                ClaimVerification(
                    sentence=sent,
                    cited_ids=cited,
                    supported=False,
                    overlap_score=0.0,
                    reason="Missing or unknown chunk citation.",
                )
            )
            continue

        evidence_text = " ".join(chunk_map[cid] for cid in known_cited)
        claim_toks = _content_tokens(sent)
        ev_toks = _content_tokens(evidence_text)
        overlap = len(claim_toks & ev_toks) / max(len(claim_toks), 1)

        # Numeric fidelity check: any number in the claim must appear in cited evidence
        claim_nums = {n.rstrip("%") for n in _NUM_RE.findall(_CITE_RE.sub("", sent))}
        ev_nums = {n.rstrip("%") for n in _NUM_RE.findall(evidence_text)}
        ungrounded_nums = sorted(claim_nums - ev_nums)
        numeric_mismatch = len(ungrounded_nums) > 0

        supported = overlap >= min_overlap and not numeric_mismatch
        reason = (
            f"Ungrounded numeric value(s): {', '.join(ungrounded_nums)}"
            if numeric_mismatch
            else ("" if supported else f"Low lexical overlap ({overlap:.2f} < {min_overlap:.2f})")
        )
        checks.append(
            ClaimVerification(
                sentence=sent,
                cited_ids=known_cited,
                supported=supported,
                overlap_score=round(overlap, 3),
                numeric_mismatch=numeric_mismatch,
                reason=reason,
            )
        )

    faithfulness = sum(1 for c in checks if c.supported) / len(checks)
    citation_precision = valid_cites / total_cites if total_cites else 0.0
    return checks, round(faithfulness, 3), round(citation_precision, 3)
