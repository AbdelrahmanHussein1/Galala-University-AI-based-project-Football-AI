"""Read-only tools. Nothing here writes, deletes, launches or trains anything."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, Optional

from coach.retrieve import MAX_JSON_BYTES, PROJECT_ROOT, flatten_json

RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


class ToolError(ValueError):
    pass


def get_match_summary(run_id: str, root: Optional[Path] = None) -> dict:
    """Summary of one run's evaluation file, found only inside <root>/experiments.

    Accepts <run_id>.json, <run_id>_eval.json, or <run_id>/eval_final.json. Rejects ids with
    separators, '..' or odd characters, and any resolved path (symlinks included) outside experiments/.
    """
    if not isinstance(run_id, str) or not RUN_ID.match(run_id) or ".." in run_id:
        raise ToolError("invalid run_id")
    exp = (Path(root) if root else PROJECT_ROOT).resolve() / "experiments"
    if not exp.is_dir():
        raise ToolError("no experiments directory")
    names = {f"{run_id}.json", f"{run_id}_eval.json"}
    found = sorted(p for p in exp.rglob("*.json")
                   if p.name in names or (p.name == "eval_final.json" and p.parent.name == run_id))
    safe = sorted({p.resolve() for p in found if exp in p.resolve().parents})
    if len(safe) > 1:
        raise ToolError(f'ambiguous run_id {run_id!r}: multiple reports match')
    for r in safe:
        if r.stat().st_size > MAX_JSON_BYTES:
            raise ToolError("file too large")
        try:
            data = json.loads(r.read_text(encoding="utf-8"))
        except ValueError:
            raise ToolError("not valid JSON")
        return {"run_id": run_id, "file": r.relative_to(exp.parent).as_posix(), "fields": flatten_json(data, limit=60)}
    raise ToolError(f"no report found for run_id {run_id!r}")


# the complete tool surface; every entry is read-only
TOOLS: Dict[str, Callable] = {"get_match_summary": get_match_summary}
