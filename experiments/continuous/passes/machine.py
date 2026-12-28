"""The laptop's free memory as the health log has it (experiments/continuous/health.csv, a line every 10 s)."""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import psutil

HEALTH = Path(__file__).resolve().parent.parent / "health.csv"
PAUSE_GB = 3.0                          # under this the players of the pass work wait


def free_gb() -> float:
    """The last health line's free memory; measured here only when the log has gone quiet for a minute."""
    try:
        with open(HEALTH, "rb") as f:
            f.seek(max(0, HEALTH.stat().st_size - 1000))
            line = f.read().decode("utf-8", "replace").strip().splitlines()[-1]
        row = next(csv.reader([line]))
        if time.time() - datetime.strptime(row[0], "%Y-%m-%d %H:%M:%S").timestamp() < 60:
            return float(row[2])
    except (OSError, ValueError, IndexError, StopIteration):
        pass
    return psutil.virtual_memory().available / 2 ** 30
