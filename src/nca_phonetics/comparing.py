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


def parted(first: Sequence[np.ndarray], second: Sequence[np.ndarray], tunes: Sequence[np.ndarray | None] | None = None,
           others: Sequence[np.ndarray | None] | None = None) -> np.ndarray:
    """How unlike each pair is in six ways, one a row: over the whole best alignment, over its early half, over its
    late half, in how long the two stretches last (the absolute log ratio of their lengths), and in pitch and in
    loudness, where ``tunes`` and ``others`` give the melody of each stretch (0 where they do not). The halves let
    a reader attend to where in a stretch a difference lies; length gives back what warping time removes; pitch
    and loudness are what the heard rows do not carry."""
    apart, left, right, used = aligned(first, second)
    a = np.stack([np.pad(x, ((0, left.max() + 1 - len(x)), (0, 0)))[i] for x, i in zip(first, left)])
    b = np.stack([np.pad(y, ((0, right.max() + 1 - len(y)), (0, 0)))[j] for y, j in zip(second, right)])
    cost = 1.0 - (a * b).sum(2)
    late = used & (np.arange(used.shape[1])[None, :] < used.sum(1, keepdims=True) / 2.0)
    early = used & ~late
    pace = np.abs(np.log([len(x) / len(y) for x, y in zip(first, second)]))
    given = tunes is not None and others is not None
    tune, weight = (sung(tunes, others), stressed(tunes, others)) if given else (np.zeros(len(first)), np.zeros(len(first)))
    return np.stack([apart, (cost * early).sum(1) / np.maximum(early.sum(1), 1), (cost * late).sum(1) / np.maximum(late.sum(1), 1),
                     pace, tune, weight])


POINTS = 16


def sung(first: Sequence[np.ndarray | None], second: Sequence[np.ndarray | None]) -> np.ndarray:
    """How unlike the melodies of each pair of stretches are: every stretch's pitch, where it has one, is drawn out
    to sixteen points, and the result is the mean absolute difference in octaves. A pair in which a stretch has no
    melody given, or fewer than three frames with a pitch, gives 0: nothing is known."""
    at = np.linspace(0.0, 1.0, POINTS)

    def drawn(rows: np.ndarray | None) -> np.ndarray | None:
        if rows is None:
            return None
        pitch = rows[rows[:, 1] > 0, 0]
        return np.interp(at, np.linspace(0.0, 1.0, len(pitch)), pitch) if len(pitch) >= 3 else None

    apart = np.zeros(len(first))
    for k, (x, y) in enumerate(zip(first, second)):
        a, b = drawn(x), drawn(y)
        if a is not None and b is not None:
            apart[k] = np.abs(a - b).mean()
    return apart


def stressed(first: Sequence[np.ndarray | None], second: Sequence[np.ndarray | None]) -> np.ndarray:
    """How unlike each pair of stretches is in where it is loud: the loudness of each, drawn out to sixteen points,
    and the mean absolute difference in bels. A pair in which a stretch has no melody given gives 0."""
    at = np.linspace(0.0, 1.0, POINTS)
    apart = np.zeros(len(first))
    for k, (x, y) in enumerate(zip(first, second)):
        if x is not None and y is not None:
            a, b = (np.interp(at, np.linspace(0.0, 1.0, len(rows)), rows[:, 2]) for rows in (x, y))
            apart[k] = np.abs(a - b).mean()
    return apart


def unlikeness(pair: tuple[np.ndarray, np.ndarray]) -> float:
    first, second = (np.asarray(rows, dtype=np.float32) for rows in pair)
    if first.ndim != 2 or second.ndim != 2 or not len(first) or not len(second) or first.shape[1] != second.shape[1]:
        raise ValueError("expected two nonempty stretches of rows of one width")
    return float(warped([first], [second])[0])
