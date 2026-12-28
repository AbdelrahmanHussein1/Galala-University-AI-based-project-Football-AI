"""Statistics and provenance helpers: Wilson/bootstrap intervals and run manifests."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (report with its denominator)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(values: Sequence[float], n_boot: int = 4000, seed: int = 0,
                 alpha: float = 0.05) -> Tuple[float, float, float]:
    """Mean and percentile bootstrap CI of the mean."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_diff_ci(a: Sequence[float], b: Sequence[float], **kw) -> Tuple[float, float, float]:
    """CI of mean(a - b) for matched matches (same seeds / starts / opponents)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, "paired comparison needs matched samples"
    return bootstrap_ci(a - b, **kw)


def clustered_bootstrap(per_cluster: Sequence[Sequence[float]], n_boot: int = 4000, seed: int = 0):
    """Bootstrap over trained-seed clusters first, then matches within a cluster.

    With three training seeds the interval is unstable; callers must also publish the
    raw per-seed values (master plan, section 6).
    """
    rng = np.random.default_rng(seed)
    clusters = [np.asarray(c, float) for c in per_cluster]
    means = []
    for _ in range(n_boot):
        picks = rng.integers(0, len(clusters), size=len(clusters))
        vals = [clusters[k][rng.integers(0, len(clusters[k]), size=len(clusters[k]))].mean() for k in picks]
        means.append(np.mean(vals))
    pooled = float(np.mean([c.mean() for c in clusters]))
    return pooled, float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(*args: str, cwd: Optional[str] = None) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def run_manifest(*, run_id: str, config: dict, config_path: Optional[str], train_seed: Optional[int],
                 trainer: str, scenario_seed_ranges: dict, artifacts: Optional[Dict[str, str]] = None,
                 extra: Optional[dict] = None, repo: Optional[str] = None) -> dict:
    """Provenance record (master plan section 6 'artifact manifest')."""
    import numpy
    try:
        import torch
        torch_v = torch.__version__
    except Exception:
        torch_v = None
    dirty = _git("status", "--porcelain", cwd=repo)
    manifest = {
        "run_id": run_id,
        "git_commit": _git("rev-parse", "HEAD", cwd=repo),
        "dirty_files_hash": sha256_text(dirty) if dirty else "clean",
        "unity_version": None,   # Phase A is Python-only; Phase B records ProjectVersion.txt
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "torch": torch_v,
        "hardware": {"platform": platform.platform(), "processor": platform.processor()},
        "config_hash": sha256_text(json.dumps(config, sort_keys=True)),
        "config_file_sha256": sha256_file(config_path) if config_path and os.path.exists(config_path) else None,
        "trainer": trainer,
        "train_seed": train_seed,
        "scenario_seed_ranges": scenario_seed_ranges,
        "observation_schema": "tactics-state-v1",
        "action_schema": ["SHOOT", "PASS_TO_TEAMMATE", "DRIBBLE_FORWARD", "SUPPORT", "DEFEND", "HOLD"],
        "timestamps": {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "artifact_sha256": {},
    }
    for name, path in (artifacts or {}).items():
        if os.path.exists(path):
            manifest["artifact_sha256"][name] = sha256_file(path)
    if extra:
        manifest.update(extra)
    return manifest


# Disjoint scenario-seed ranges: nothing from tuning/final test may be used in training.
SEED_RANGES = {"train": [1_000_000, 100_000_000], "tune": [800_000_000, 800_099_999],
               "final_test": [900_000_000, 900_099_999]}
