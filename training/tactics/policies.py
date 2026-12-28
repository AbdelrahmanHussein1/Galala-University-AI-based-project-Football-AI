"""Tactical policies behind the common ``choose(state, valid, rng)`` interface."""
from __future__ import annotations

import json
from typing import Optional, Sequence

import numpy as np

from training.tactics import q_learning as ql
from training.tactics.actions import N_ACTIONS, TacticalAction
from training.tactics.state import BIN_SPEC, N_BINS, N_BINS_V2, SCHEMA_VERSION, TacticalState, discretize


class QTablePolicy:
    """Greedy / epsilon-greedy policy over the 96-bin discretised state."""

    name = "q_table"

    def __init__(self, table: Optional[ql.QTable] = None, epsilon: float = 0.0, tie_seed: int = 0,
                 tie_break: str = "lowest", version: int = 1):
        """``tie_break``: ``"lowest"`` (default) picks the lowest-index best valid action, exactly as the Unity
        ``QTablePolicy`` does, so the evaluated policy is the deployed one; ``"seeded"`` breaks ties at random
        with a reproducible seed (used only for exploration while training)."""
        assert tie_break in ("lowest", "seeded")
        self.version = version          # discretiser: 1 = 96 bins, 2 = 192 bins (adds the nearest-to-ball role bit)
        self.table = table or ql.QTable(N_BINS if version == 1 else N_BINS_V2, N_ACTIONS)
        self.epsilon = epsilon
        self.tie_break = tie_break
        self.tie_seed = tie_seed
        self._tie_rng = np.random.default_rng(tie_seed)

    def reset(self, episode_id: int = 0) -> None:
        self._tie_rng = np.random.default_rng([self.tie_seed, int(episode_id) % (2 ** 31)])

    def choose(self, state: TacticalState, valid: Sequence[int], rng: np.random.Generator) -> int:
        s = discretize(state, self.version)
        if self.epsilon > 0:
            return self.table.act(s, valid, self.epsilon, rng, self._tie_rng)
        # evaluation: epsilon 0; ties keep the lowest legal index (identical to Unity's QTablePolicy.Choose)
        return self.table.greedy(s, valid, self._tie_rng if self.tie_break == "seeded" else None)

    # ---- model package: table + schema + bin spec ------------------------------
    def save(self, path: str) -> None:
        payload = {"schema_version": SCHEMA_VERSION, "bin_spec": BIN_SPEC, "bins_version": self.version,
                   "actions": [a.name for a in TacticalAction], "table": json.loads(self.table.to_json())}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str, tie_seed: int = 0) -> "QTablePolicy":
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if payload["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"schema mismatch: {payload['schema_version']} != {SCHEMA_VERSION}")
        return cls(ql.QTable.from_json(json.dumps(payload["table"])), 0.0, tie_seed, version=payload.get("bins_version", 1))
