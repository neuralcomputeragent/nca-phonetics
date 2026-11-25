"""How unlike two heard stretches are, however fast each was said."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def warped(first: Sequence[np.ndarray], second: Sequence[np.ndarray]) -> np.ndarray:
    """Dynamic time warping over cosine distances between unit-length rows, divided by the length of the path, for
    many pairs at once: entry k compares ``first[k]`` with ``second[k]``."""
    count, n, m = len(first), max(map(len, first)), max(map(len, second))
    a = np.zeros((count, n, first[0].shape[1]), np.float32)
    b = np.zeros((count, m, first[0].shape[1]), np.float32)
    for k, (x, y) in enumerate(zip(first, second)):
        a[k, :len(x)], b[k, :len(y)] = x, y
    cost = 1.0 - a @ b.transpose(0, 2, 1)
    total = np.full((count, n + 1, m + 1), np.inf, np.float32)
    steps = np.zeros((count, n + 1, m + 1), np.int32)
    total[:, 0, 0] = 0.0
    for k in range(2, n + m + 1):  # one diagonal at a time: a cell needs only the two diagonals before it
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        before = np.stack([total[:, i - 1, j - 1], total[:, i - 1, j], total[:, i, j - 1]])
        walked = np.stack([steps[:, i - 1, j - 1], steps[:, i - 1, j], steps[:, i, j - 1]])
        best = before.argmin(0)
        total[:, i, j] = np.take_along_axis(before, best[None], 0)[0] + cost[:, i - 1, j - 1]
        steps[:, i, j] = np.take_along_axis(walked, best[None], 0)[0] + 1
    ends = (np.arange(count), np.array([len(x) for x in first]), np.array([len(y) for y in second]))
    return np.maximum(total[ends], 0.0) / steps[ends]


def unlikeness(pair: tuple[np.ndarray, np.ndarray]) -> float:
    first, second = (np.asarray(rows, dtype=np.float32) for rows in pair)
    if first.ndim != 2 or second.ndim != 2 or not len(first) or not len(second) or first.shape[1] != second.shape[1]:
        raise ValueError("expected two nonempty stretches of rows of one width")
    return float(warped([first], [second])[0])
