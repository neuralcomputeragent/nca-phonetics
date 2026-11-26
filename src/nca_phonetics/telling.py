"""Which of two kinds a fresh sound is, from a few tokens of each kind, asking to hear one again while unsure."""
from __future__ import annotations

import math
from collections.abc import Generator, Sequence
from dataclasses import dataclass

import numpy as np
from nca.abi import Request

from .comparing import warped

# Ask while the chance of a right answer is under SURE, up to MOST tokens of each kind and of the fresh sound.
SURE, MOST = 0.9, 3
# How the chance of a right answer rises with the lead: 1 / (1 + exp(-(RISE * n + BASE) * lead)) for n tokens of one
# kind and of the fresh sound together. Measured with the rows ``name-in`` gives on Catalan and English speakers kept
# out of fitting (the lead's slope was 6.0, 8.3, 10.8, 12.5 and 14.0 for n = 2 to 6); it belongs to those rows. For
# the rows ``listen`` gives it was 3.5 n + 3.
RISE, BASE = 2.0, 2.4
FIRST, SECOND, FRESH = 0, 1, 2


@dataclass(frozen=True)
class Tokens:
    """Stretches of one kind and of another, both from one voice, and of a fresh sound from another voice that is one
    of the two, each as ``name-in`` gives it; and how many more of each may still be asked for."""

    first: tuple[np.ndarray, ...]
    second: tuple[np.ndarray, ...]
    fresh: tuple[np.ndarray, ...]
    more: tuple[int, int, int] = (0, 0, 0)


@dataclass(frozen=True)
class Told:
    """The kind chosen (0 or 1), how far ahead it is, (far - near) / (far + near), the chance that it is right, and
    how many tokens of each kind and of the fresh sound the answer rests on."""

    choice: int
    lead: float
    chance: float
    heard: tuple[int, int, int]


def told(first: Sequence[np.ndarray], second: Sequence[np.ndarray], fresh: Sequence[np.ndarray]) -> Told:
    """The kind whose tokens are nearer the fresh sound's, on average over every pair of tokens."""
    if not (len(first) and len(second) and len(fresh)):
        raise ValueError("telling apart needs a token of each kind and of the fresh sound")
    apart = [float(np.mean(warped([token for token in kind for _ in fresh], [other for _ in kind for other in fresh])))
             for kind in (first, second)]
    lead = abs(apart[FIRST] - apart[SECOND]) / (apart[FIRST] + apart[SECOND] + 1e-12)
    slope = RISE * (min(len(first), len(second)) + len(fresh)) + BASE
    return Told(int(apart[SECOND] < apart[FIRST]), lead, 1.0 / (1.0 + math.exp(-slope * lead)), (len(first), len(second), len(fresh)))


def wanted(heard: tuple[int, int, int], more: Sequence[int], most: int = MOST) -> int | None:
    """Whose sound to hear next: the fresh one first, then one of each kind, in turn; ``None`` when none is left to
    ask for or ``most`` of each are heard."""
    first, second, fresh = heard
    again = fresh < most and more[FRESH] > 0
    both = first < most and more[FIRST] > 0 and more[SECOND] > 0
    if first > second:  # one of a pair was heard: the other completes it before anything is judged
        return SECOND if more[SECOND] > 0 else FRESH if again else None
    if again and (fresh <= first or not both):
        return FRESH
    return FIRST if both else None


def tell(tokens: Tokens, again: str, heard: str) -> Generator[Request, np.ndarray, Told]:
    """Answer from the tokens given, asking the kernel for a further one while the answer is unsure: each asking wants
    a heard stretch (type ``heard``) from whose sound it is and how many of it were heard (type ``again``)."""
    kinds, more = [list(tokens.first), list(tokens.second), list(tokens.fresh)], list(tokens.more)
    while True:
        answer = told(*kinds)
        even = len(kinds[FIRST]) == len(kinds[SECOND])
        which = wanted(answer.heard, more)
        if which is None or (even and answer.chance >= SURE):
            return answer
        kinds[which].append((yield Request(heard, ((again, (which, len(kinds[which]))),), required=frozenset({0}))))
        more[which] -= 1
