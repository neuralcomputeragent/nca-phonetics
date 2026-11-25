"""How unlike two heard stretches are, however fast each was said."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def aligned(first: Sequence[np.ndarray], second: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dynamic time warping over cosine distances between unit-length rows, for many pairs at once: entry k aligns
    ``first[k]`` with ``second[k]``. Returns the summed distance along each best path divided by its length, and the
    path itself, end first: the rows matched (two padded index arrays) and which of their entries are in use."""
    count, n, m = len(first), max(map(len, first)), max(map(len, second))
    a = np.zeros((count, n, first[0].shape[1]), np.float32)
    b = np.zeros((count, m, first[0].shape[1]), np.float32)
    for k, (x, y) in enumerate(zip(first, second)):
        a[k, :len(x)], b[k, :len(y)] = x, y
    cost = 1.0 - a @ b.transpose(0, 2, 1)
    total = np.full((count, n + 1, m + 1), np.inf, np.float32)
    steps = np.zeros((count, n + 1, m + 1), np.int32)
    chosen = np.zeros((count, n + 1, m + 1), np.int8)
    total[:, 0, 0] = 0.0
    for k in range(2, n + m + 1):  # one diagonal at a time: a cell needs only the two diagonals before it
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        before = np.stack([total[:, i - 1, j - 1], total[:, i - 1, j], total[:, i, j - 1]])
        walked = np.stack([steps[:, i - 1, j - 1], steps[:, i - 1, j], steps[:, i, j - 1]])
        best = before.argmin(0)
        total[:, i, j] = np.take_along_axis(before, best[None], 0)[0] + cost[:, i - 1, j - 1]
        steps[:, i, j] = np.take_along_axis(walked, best[None], 0)[0] + 1
        chosen[:, i, j] = best
    every = np.arange(count)
    i, j = np.array([len(x) for x in first]), np.array([len(y) for y in second])
    apart = np.maximum(total[every, i, j], 0.0) / steps[every, i, j]
    left, right = np.zeros((count, n + m), np.int32), np.zeros((count, n + m), np.int32)
    used = np.zeros((count, n + m), bool)
    for step in range(n + m):  # walk every path back from its end at once
        on = (i > 0) & (j > 0)
        if not on.any():
            break
        left[on, step], right[on, step], used[on, step] = i[on] - 1, j[on] - 1, True
        came = chosen[every, i, j]
        i, j = np.where(on & (came != 2), i - 1, i), np.where(on & (came != 1), j - 1, j)
    return apart, left, right, used


def warped(first: Sequence[np.ndarray], second: Sequence[np.ndarray]) -> np.ndarray:
    """How unlike each pair is: the first result of ``aligned``."""
    return aligned(first, second)[0]


def parted(first: Sequence[np.ndarray], second: Sequence[np.ndarray]) -> np.ndarray:
    """How unlike each pair is in four ways, one a row: over the whole best alignment, over its early half, over its
    late half, and in how long the two stretches last (the absolute log ratio of their lengths). The halves let a
    reader attend to where in a stretch a difference lies; the last row gives back what warping time removes."""
    apart, left, right, used = aligned(first, second)
    a = np.stack([np.pad(x, ((0, left.max() + 1 - len(x)), (0, 0)))[i] for x, i in zip(first, left)])
    b = np.stack([np.pad(y, ((0, right.max() + 1 - len(y)), (0, 0)))[j] for y, j in zip(second, right)])
    cost = 1.0 - (a * b).sum(2)
    late = used & (np.arange(used.shape[1])[None, :] < used.sum(1, keepdims=True) / 2.0)
    early = used & ~late
    pace = np.abs(np.log([len(x) / len(y) for x, y in zip(first, second)]))
    return np.stack([apart, (cost * early).sum(1) / np.maximum(early.sum(1), 1), (cost * late).sum(1) / np.maximum(late.sum(1), 1), pace])


def unlikeness(pair: tuple[np.ndarray, np.ndarray]) -> float:
    first, second = (np.asarray(rows, dtype=np.float32) for rows in pair)
    if first.ndim != 2 or second.ndim != 2 or not len(first) or not len(second) or first.shape[1] != second.shape[1]:
        raise ValueError("expected two nonempty stretches of rows of one width")
    return float(warped([first], [second])[0])
