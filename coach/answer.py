"""Answering with citations. Default is an EXTRACTIVE FALLBACK (no LLM, no network)."""
from __future__ import annotations

import re
import hashlib
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

from coach.retrieve import Chunk, Hit, Index

LABEL = "extractive fallback (not an LLM): quoted evidence, no generated text"
CITE = re.compile(r"\[\[([^\[\]]+)\]\]")
LLMFn = Callable[[str, Sequence[Hit]], str]   # (question, retrieved hits) -> text; caller-supplied, this package makes no network calls


@dataclass
class Answer:
    status: str                      # "ok" | "abstained" | "rejected"
    text: str
    mode: str                        # "extractive" | "llm"
    citations: List[str] = field(default_factory=list)
    note: str = ""


def validate_citations(text: str, allowed_ids: Sequence[str]) -> List[str]:
    """Cited IDs, or ValueError unless there is >=1 citation and every one is a retrieved chunk ID."""
    cited = CITE.findall(text)
    if not cited:
        raise ValueError("no citations")
    allowed = set(allowed_ids)
    bad = [c for c in cited if c not in allowed]
    if bad:
        raise ValueError(f"unknown citations: {bad}")
    return list(dict.fromkeys(cited))


def extractive(hits: Sequence[Hit]) -> Answer:
    lines = [f"[{LABEL}]"] + [f"- {h.chunk.text.strip()} [[{h.chunk.id}]]" for h in hits]
    return Answer("ok", "\n".join(lines), "extractive", [h.chunk.id for h in hits])


def answer(question: str, index: Index, llm: Optional[LLMFn] = None, k: int = 4) -> Answer:
    hits = index.search(question, k)
    return answer_from_hits(question, hits, llm)


def answer_with_run(question: str, index: Index, run_id: str, llm: Optional[LLMFn] = None, k: int = 3, root=None) -> Answer:
    """Explicit, read-only tool call; append the actual saved summary as a cited evidence chunk."""
    from coach.tools import get_match_summary
    summary = get_match_summary(run_id, root)
    body = '\n'.join(summary['fields'])
    digest = hashlib.sha256(body.encode('utf-8')).hexdigest()[:8]
    source = summary['file']
    run_hit = Hit(Chunk(f'{source}#summary-{digest}', source, 0, body), 1.0)
    return answer_from_hits(question, [run_hit, *index.search(question, k)], llm)


def answer_from_hits(question: str, hits: Sequence[Hit], llm: Optional[LLMFn] = None) -> Answer:
    if not hits:
        return Answer("abstained", "No supporting evidence found in the indexed project material; not answering.", "extractive")
    if llm is None:
        return extractive(hits)
    try:
        text = llm(question, hits)
        cited = validate_citations(text, [h.chunk.id for h in hits])
    except Exception:                           # Do not expose provider errors, which can contain sensitive data.
        fb = extractive(hits)
        return Answer("rejected", fb.text, "extractive", fb.citations, "LLM output rejected or provider unavailable")
    return Answer("ok", text, "llm", cited)
