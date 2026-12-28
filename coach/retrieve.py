"""Local lexical index over project docs and match reports (deterministic BM25, stdlib only)."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the this to was were what which with how do does did".split())
TOKEN = re.compile(r"[a-z0-9_]+")
MAX_JSON_BYTES = 2_000_000
CHUNK_CHARS = 700


def tokenize(text: str) -> List[str]:
    def normalize(token):
        if len(token) > 4 and token.endswith(('ches', 'shes', 'xes', 'zes')):
            return token[:-2]
        if len(token) > 4 and token.endswith('ies'):
            return token[:-3] + 'y'
        if len(token) > 3 and token.endswith('s') and not token.endswith('ss'):
            return token[:-1]
        return token
    return [normalize(t) for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


@dataclass(frozen=True)
class Chunk:
    id: str          # stable: <relative path>#<ordinal>-<sha1(text)[:8]>
    source: str      # relative posix path
    ordinal: int
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def chunk_text(source: str, text: str, limit: int = CHUNK_CHARS) -> List[Chunk]:
    """Split on blank lines, packing paragraphs up to ~limit chars; IDs depend only on path, order and content."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    groups: List[str] = []
    cur = ""
    for p in paras:
        if len(p) > limit * 2 and cur:
            groups.append(cur)
            cur = ""
        while len(p) > limit * 2:                      # very long paragraph: hard split
            groups.append(p[:limit])
            p = p[limit:]
        if cur and len(cur) + len(p) + 2 > limit:
            groups.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        groups.append(cur)
    return [Chunk(f"{source}#{i:03d}-{hashlib.sha1(g.encode('utf-8')).hexdigest()[:8]}", source, i, g)
            for i, g in enumerate(groups)]


def flatten_json(obj, prefix: str = "", out: Optional[List[str]] = None, limit: int = 400) -> List[str]:
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(obj, dict):
        for k in sorted(obj):
            flatten_json(obj[k], f"{prefix}{k}.", out, limit)
    elif isinstance(obj, list):
        if all(not isinstance(x, (dict, list)) for x in obj):
            out.append(f"{prefix[:-1]}: {obj[:20]}")
        else:
            for i, x in enumerate(obj[:20]):
                flatten_json(x, f"{prefix}{i}.", out, limit)
    else:
        out.append(f"{prefix[:-1]}: {obj}")
    return out


class Index:
    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = sorted(chunks, key=lambda c: c.id)
        self.by_id: Dict[str, Chunk] = {c.id: c for c in self.chunks}
        self._tf = [Counter(tokenize(c.text + " " + c.source)) for c in self.chunks]
        self._len = [sum(t.values()) for t in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1.0
        df: Counter = Counter()
        for t in self._tf:
            df.update(t.keys())
        n = len(self.chunks)
        self._idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str, k: int = 4) -> List[Hit]:
        """Top-k lexical matches; require broad query overlap as a conservative abstention heuristic.

        Token overlap is not semantic entailment, and this heuristic can reject valid paraphrases.
        """
        q = set(tokenize(query))
        hits = []
        for i, c in enumerate(self.chunks):
            tf, dl = self._tf[i], self._len[i]
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self._idf[w] * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * dl / self._avg))
            text_tokens = set(tokenize(c.text))
            overlap = len(q & text_tokens) / len(q) if q else 0
            if s > 0 and overlap >= 0.6:
                hits.append(Hit(c, round(s, 6)))
        hits.sort(key=lambda h: (-h.score, h.chunk.id))
        return hits[:k]

    @classmethod
    def build(cls, root: Optional[Path] = None) -> "Index":
        """Index project docs and recognized evaluation reports; exclude benchmark outputs and model data."""
        root = (Path(root) if root else PROJECT_ROOT).resolve()
        chunks: List[Chunk] = []
        files = [root / "README.md", root / "HANDOFF.md", *sorted((root / "docs").glob("*.md"))]
        for f in files:
            if f.is_file() and root in f.resolve().parents:
                chunks += chunk_text(f.relative_to(root).as_posix(), f.read_text(encoding="utf-8", errors="replace"))
        exp = root / "experiments"
        if exp.is_dir():
            for f in sorted(exp.rglob("*.json")):
                rel = f.relative_to(exp)
                if not (len(rel.parts) >= 2 and (
                        (rel.parts[0] in {'humanoid_match', 'stage1_approach', 'stage2_shoot'} and f.name.endswith('_eval.json'))
                        or (rel.parts[0] == 'tactics' and (f.name.startswith('league_') or f.name == 'eval_final.json')))):
                    continue
                try:
                    if root not in f.resolve().parents or f.stat().st_size > MAX_JSON_BYTES:
                        continue
                    text = "\n".join(flatten_json(json.loads(f.read_text(encoding="utf-8"))))
                except (OSError, ValueError):
                    continue
                chunks += chunk_text(f.relative_to(root).as_posix(), text)
        return cls(chunks)
