"""Clip-balanced sampling and training-only normalization for motion windows."""
import numpy as np


def clip_weights(counts):
    if not counts or any(int(n) != n or n <= 0 for n in counts):
        raise ValueError('each clip must have a positive window count')
    return np.concatenate([np.full(int(n), 1.0 / (len(counts) * int(n)), dtype=np.float64) for n in counts])


def weighted_stats(data, weights, floor):
    data = np.asarray(data, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float64)
    if data.ndim != 2 or weights.shape != (len(data),) or np.any(weights < 0) or not np.isclose(weights.sum(), 1) or floor <= 0:
        raise ValueError('invalid normalization data, weights or floor')
    mean = np.average(data, axis=0, weights=weights)
    variance = np.average((data - mean) ** 2, axis=0, weights=weights)
    return mean.astype(np.float32)[None, :], np.maximum(np.sqrt(variance), floor).astype(np.float32)[None, :]
