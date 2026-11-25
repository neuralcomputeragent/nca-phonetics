"""Reading a fresh stretch of speech from a few stretches someone pointed at.

Six readers share the pointing: one compares whole stretches, one the early half of each alignment, one the late
half, one only how long the stretches last, and two only their pitch and only their loudness where a melody is given. The whole reader
answers, unless another accounts for what was taught better by a clear margin. When the two halves both account for what was taught and yet choose differently,
two readings of the pointing still fit and the answer is marked open."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .comparing import parted

RIDGE, FIT, CLEARLY, READERS = 0.1, 0.25, 2, 6


@dataclass(frozen=True)
class Reading:
    """The thing chosen, how far its score lies above the runner-up, and whether two readings still fit."""

    choice: int
    margin: float
    open: bool


def likeness(among: np.ndarray, across: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distances among the taught stretches (readers, n, n) and from fresh ones to them (readers, m, n) to likenesses:
    scaled by each reader's median over the taught pairs and made positive semi-definite."""
    scale = np.array([np.median(a[a > 0]) if (a > 0).any() else 1.0 for a in among])[:, None, None]
    pooled, crossed = np.exp(-among / scale), np.exp(-across / scale)
    values, vectors = np.linalg.eigh(pooled)
    back = vectors.transpose(0, 2, 1)
    return (vectors * np.maximum(values, 0.0)[:, None, :]) @ back, (crossed @ vectors) * (values > 1e-10)[:, None, :] @ back


def fitted(pooled: np.ndarray, crossed: np.ndarray, points: np.ndarray, things: int) -> tuple[np.ndarray, np.ndarray]:
    """Ridge fits from likeness to the thing pointed at, one per reader. Returns each reader's score of every thing for
    every fresh stretch (readers, m, things), and what each reader would have chosen for every taught stretch had that
    one been left out (readers, n)."""
    target = (points[:, None] == np.arange(things)[None, :]).astype(float)
    prior = target.mean(0)
    inverse = np.linalg.inv(pooled + RIDGE * np.eye(len(points)))
    hat = pooled @ inverse
    seen = hat @ (target - prior) + prior
    spared = target - (target - seen) / (1.0 - np.diagonal(hat, axis1=1, axis2=2))[:, :, None]
    return crossed @ (inverse @ (target - prior)) + prior, spared.argmax(2)


class Reader:
    """What has been pointed at so far: heard stretches, the melody of each where one was given, the thing each was
    pointed at, and the distances among them, kept so that reading stays cheap. ``teach`` adds an example; ``read``
    leaves the reader as it was."""

    def __init__(self, things: int) -> None:
        self.things, self.heard, self.tunes, self.points = things, [], [], []
        self.among = np.zeros((READERS, 0, 0))

    def teach(self, heard: np.ndarray, point: int, tune: np.ndarray | None = None) -> None:
        if not 0 <= point < self.things:
            raise ValueError("pointed at a thing outside the scene")
        count = len(self.heard)
        row = parted([heard] * count, self.heard, [tune] * count, self.tunes) if count else np.zeros((READERS, 0))
        grown = np.zeros((READERS, count + 1, count + 1))
        grown[:, :count, :count], grown[:, count, :count], grown[:, :count, count] = self.among, row, row
        self.among = grown
        self.heard.append(np.asarray(heard, dtype=np.float32))
        self.tunes.append(tune)
        self.points.append(point)

    def read(self, hearings: list[np.ndarray], tunes: list[np.ndarray | None] | None = None) -> Reading:
        """One fresh utterance, heard once or several times, with the melody of each hearing where pitch may matter;
        the hearings' scores are averaged."""
        if len(set(self.points)) < 2:
            raise ValueError("nothing to choose between yet")
        points = np.array(self.points)
        count = len(self.heard)
        tunes = tunes if tunes is not None else [None] * len(hearings)
        across = np.stack([parted([h] * count, self.heard, [tune] * count, self.tunes) for h, tune in zip(hearings, tunes)], 1)
        score, spared = fitted(*likeness(self.among, across), points, self.things)
        score = score.mean(1)
        chosen = score.argmax(1)
        wrong = (spared != points).sum(1)
        best = int(wrong.argmin())
        answering = best if wrong[best] <= wrong[0] - CLEARLY else 0  # the whole reader, unless another fits clearly better
        ranked = np.sort(score[answering])
        fit = wrong <= FIT * len(points)
        return Reading(int(chosen[answering]), float(ranked[-1] - ranked[-2]), bool(fit[1] and fit[2] and chosen[1] != chosen[2]))
