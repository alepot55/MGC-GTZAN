"""How sure a number is."""

from __future__ import annotations

import numpy as np


def bootstrap(right: np.ndarray, groups: np.ndarray, draws: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% interval of an accuracy, drawing whole artists: the songs of one artist rise and fall together."""
    _, code = np.unique(groups, return_inverse=True)
    songs = np.bincount(code)
    hits = np.bincount(code, weights=right)
    pick = np.random.default_rng(seed).integers(0, len(songs), (draws, len(songs)))
    low, high = np.percentile(hits[pick].sum(1) / songs[pick].sum(1), [2.5, 97.5])
    return float(low), float(high)


def mcnemar(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided p for two models scored on the same songs."""
    from scipy.stats import binomtest

    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    return 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b).pvalue)
