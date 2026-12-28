"""Fixed-capacity replay buffer of option transitions (numpy ring buffer, checkpointable)."""
from __future__ import annotations

from typing import Dict

import numpy as np


class ReplayBuffer:
    FIELDS = ("s", "mask", "a", "R", "s2", "mask2", "term", "k")

    def __init__(self, capacity: int, n_features: int, n_actions: int):
        self.capacity = capacity
        self.size = 0
        self.pos = 0
        self.s = np.zeros((capacity, n_features), np.float32)
        self.s2 = np.zeros((capacity, n_features), np.float32)
        self.mask = np.zeros((capacity, n_actions), bool)
        self.mask2 = np.zeros((capacity, n_actions), bool)
        self.a = np.zeros(capacity, np.int64)
        self.R = np.zeros(capacity, np.float32)
        self.term = np.zeros(capacity, np.float32)
        self.k = np.ones(capacity, np.float32)

    def __len__(self) -> int:
        return self.size

    def add(self, s, mask, a, R, s2, mask2, terminated: bool, k: int) -> None:
        i = self.pos
        self.s[i], self.mask[i], self.a[i], self.R[i] = s, mask, a, R
        self.s2[i], self.mask2[i], self.term[i], self.k[i] = s2, mask2, float(terminated), k
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=batch)
        return {f: getattr(self, f)[idx] for f in self.FIELDS}

    def state_dict(self) -> dict:
        d = {f: getattr(self, f)[: self.size].copy() if self.size < self.capacity else getattr(self, f).copy()
             for f in self.FIELDS}
        d.update(meta=np.array([self.capacity, self.size, self.pos], dtype=np.int64))
        return d

    def load_state_dict(self, d: dict) -> None:
        capacity, size, pos = (int(x) for x in d["meta"])
        assert capacity == self.capacity
        for f in self.FIELDS:
            getattr(self, f)[: len(d[f])] = d[f]
        self.size, self.pos = size, pos
