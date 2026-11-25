"""Where in a longer heard stretch a taught sound occurs."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Found:
    """The rows of the longer stretch that hold the sound (first, one past the last), how unlike the nearest example
    they are, and how far the examples that agree on the place spread its start and its end (earliest, latest)."""

    first: int
    last: int
    unlikeness: float
    starts: tuple[int, int]
    ends: tuple[int, int]


def searched(examples: Sequence[np.ndarray], longer: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each example aligned against every part of the longer stretch at once: dynamic time warping over cosine
    distances with a free start and end in the longer stretch. Returns, for each example, the least mean distance
    along a path, and the first and one-past-last row of the part that gives it."""
    count, n, m = len(examples), max(map(len, examples)), len(longer)
    a = np.zeros((count, n, longer.shape[1]), np.float32)
    for k, x in enumerate(examples):
        a[k, :len(x)] = x
    cost = 1.0 - a @ longer.T
    total = np.full((count, n + 1, m + 1), np.inf, np.float32)
    steps = np.zeros((count, n + 1, m + 1), np.int32)
    chosen = np.zeros((count, n + 1, m + 1), np.int8)
    total[:, 0, :] = 0.0  # a path may start anywhere in the longer stretch
    for k in range(2, n + m + 1):
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        before = np.stack([total[:, i - 1, j - 1], total[:, i - 1, j], total[:, i, j - 1]])
        walked = np.stack([steps[:, i - 1, j - 1], steps[:, i - 1, j], steps[:, i, j - 1]])
        best = before.argmin(0)
        total[:, i, j] = np.take_along_axis(before, best[None], 0)[0] + cost[:, i - 1, j - 1]
        steps[:, i, j] = np.take_along_axis(walked, best[None], 0)[0] + 1
        chosen[:, i, j] = best
    every, lengths = np.arange(count), np.array([len(x) for x in examples])
    mean = total[every, lengths, 1:] / np.maximum(steps[every, lengths, 1:], 1)
    end = mean.argmin(1) + 1
    i, j = lengths.copy(), end.copy()
    while (i > 0).any():  # walk each path back to where it entered the longer stretch
        on = i > 0
        came = chosen[every, i, j]
        i, j = np.where(on & (came != 2), i - 1, i), np.where(on & (came != 1), j - 1, j)
    return mean[every, end - 1], j, end


def find(given: tuple[Sequence[np.ndarray], np.ndarray]) -> Found:
    """The part found by the example that fits best; the examples whose own best part overlaps it state how sure its
    start and its end are."""
    examples, longer = given
    examples, longer = [np.asarray(x, dtype=np.float32) for x in examples], np.asarray(longer, dtype=np.float32)
    if not examples or not len(longer) or any(x.ndim != 2 or not len(x) or x.shape[1] != longer.shape[1] for x in examples):
        raise ValueError("expected nonempty examples and a longer stretch of rows of one width")
    apart, first, last = searched(examples, longer)
    best = int(apart.argmin())
    agree = (first < last[best]) & (last > first[best])
    return Found(int(first[best]), int(last[best]), float(apart[best]), (int(first[agree].min()), int(first[agree].max())),
                 (int(last[agree].min()), int(last[agree].max())))
