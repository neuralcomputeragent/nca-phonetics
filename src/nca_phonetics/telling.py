"""Which of two kinds a fresh sound is, from a few tokens of each kind, asking to hear one again while unsure.

Whether to answer or ask, and whose sound to ask for, is settled by the kernel's thinking frame: the answer is a
hypothesis with its calibrated chance, the asking worth most is another with its worth as its chance, and the frame
takes the larger (``nca.asking.Unsure``). The chance comes from the lead through temperatures the kernel's rungs
fitted for groups of inputs, and what an asking is worth from a record of askings; both were fitted on speakers kept
out of the listeners' fitting and are data of this package (``telling.npz``), made by ``fit``.

Where the telling is used the chance may be off: a language or a room it was not fitted in. A ``learner`` is the
record as one that goes on learning from the askings made from it, and with it how sure to be, which the kernel's
``Sureness`` reads from those askings with no word on what was right; ``tell`` given one states its chances so read."""
from __future__ import annotations

import math
from collections.abc import Generator, Hashable, Sequence
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from nca.abi import Contract, Manifest, Request
from nca.evidence.grouped import Grouped, fit_groups
from nca.ladder import Rung
from nca.memory import WorkingMemory
from nca.asking import Askings, Learning, Standing, Sureness, Unsure, Worth
from nca.thinking import thinking

from .comparing import warped

FIRST, SECOND, FRESH = 0, 1, 2
# What one more stretch costs where the request does not say: a fiftieth of what a right answer is worth.
CHARGE = 0.02
# The scorer's weights are exp(±SHARP · lead / 2); the fitted temperature of a group divides SHARP.
SHARP = 10.0
# The power the kernel finds from one's own askings lies too far from one where the chances after an asking are less
# off than those before it; it is used to this exponent, chosen on speakers kept for choosing in five languages.
SHRINK = 0.75


@dataclass(frozen=True)
class Tokens:
    """Stretches of one kind and of another, both from one voice, and of a fresh sound from another voice that is one
    of the two, each as ``name-in`` gives it; how many more of each may still be asked for; and what asking for one
    costs, as a share of what a right answer is worth."""

    first: tuple[np.ndarray, ...]
    second: tuple[np.ndarray, ...]
    fresh: tuple[np.ndarray, ...]
    more: tuple[int, int, int] = (0, 0, 0)
    charge: float = CHARGE


@dataclass(frozen=True)
class Told:
    """The kind chosen (0 or 1), how far ahead it is, (far - near) / (far + near), the chance that it is right, and
    how many tokens of each kind and of the fresh sound the answer rests on."""

    choice: int
    lead: float
    chance: float
    heard: tuple[int, int, int]


@dataclass(frozen=True)
class Measured:
    """How unlike the fresh sound's tokens are to those of the first kind and of the second, on average over every
    pair of tokens, and how many of each kind and of the fresh sound that rests on."""

    first: float
    second: float
    heard: tuple[int, int, int]

    @property
    def lead(self) -> float:
        """How far ahead the first kind is: positive where it is the nearer."""
        return (self.second - self.first) / (self.first + self.second + 1e-12)

    @property
    def level(self) -> float:
        return (self.first + self.second) / 2.0


class Leaning:
    """Scores the two kinds by the lead alone. The kernel's rungs read it calibrated."""

    manifest = Manifest("phonetics/lean", "1", Contract(("phonetics.measured-apart",), "phonetics.leaning"))

    def invoke(self, measured: Measured) -> tuple[float, float]:
        half = SHARP * measured.lead / 2.0
        return math.exp(half), math.exp(-half)


class Grouping:
    """The group of an input: how many tokens of each it rests on, and which band the level of its distances is in."""

    def __init__(self, cuts: np.ndarray) -> None:
        self.cuts = np.asarray(cuts, np.float64)

    def __call__(self, measured: Measured) -> Hashable:
        return (*measured.heard, int(np.searchsorted(self.cuts, measured.level)))


def measured(first: Sequence[np.ndarray], second: Sequence[np.ndarray], fresh: Sequence[np.ndarray]) -> Measured:
    if not (len(first) and len(second) and len(fresh)):
        raise ValueError("telling apart needs a token of each kind and of the fresh sound")
    apart = [float(np.mean(warped([token for token in kind for _ in fresh], [other for _ in kind for other in fresh])))
             for kind in (first, second)]
    return Measured(apart[FIRST], apart[SECOND], (len(first), len(second), len(fresh)))


def fit(apart: np.ndarray, most: int = 3, levels: int = 3, bands: int = 50, each: int = 4000) -> dict[str, np.ndarray]:
    """What ``telling.npz`` holds, from trials in which every token was heard: ``apart[kind][trial][token][token of
    the fresh sound]`` is how unlike two tokens are, kind 0 being the one the fresh sound is. Gives the cuts between
    ``levels`` bands of level, the temperature the kernel's rungs fit for each count of tokens (up to ``most`` of
    each) and band of level, on at most ``each`` inputs a group, and for each count and each asking how often a
    chance in one of ``bands`` bands was followed by a chance in another."""
    count = apart.shape[1]
    places = [(a, b, x) for a in range(1, most + 1) for b in range(1, most + 1) for x in range(1, most + 1)]
    turned = np.arange(count) % 2 == 1  # every other trial is put the other way round, so both answers are met
    near = {place: apart[0, :, :place[0], :place[2]].mean((1, 2)) for place in places}
    far = {place: apart[1, :, :place[1], :place[2]].mean((1, 2)) for place in places}
    cuts = np.quantile(np.concatenate([(near[place] + far[place]) / 2.0 for place in places]), np.arange(1, levels) / levels)
    grouping, values, labels = Grouping(cuts), [], []
    kept = np.random.default_rng(0)
    for a, b, x in places:
        band = np.searchsorted(cuts, (near[a, b, x] + far[a, b, x]) / 2.0)
        for level in range(levels):
            for way in (False, True):
                chosen = np.flatnonzero((turned == way) & (band == level))
                for k in kept.permutation(chosen)[:each // 2]:
                    # turned, the kind the fresh sound is stands second and the counts of tokens change sides with it
                    values.append(Measured(float(far[a, b, x][k]), float(near[a, b, x][k]), (b, a, x)) if way
                                  else Measured(float(near[a, b, x][k]), float(far[a, b, x][k]), (a, b, x)))
                    labels.append(int(way))
    rungs = fit_groups(Leaning(), grouping, values, labels)
    temperatures = np.ones((most, most, most, levels))
    for (a, b, x, band), rung in rungs.items():
        temperatures[a - 1, b - 1, x - 1, band] = rung.temperature()
    chance = {}
    for a, b, x in places:  # the calibrated chance of the nearer kind, as the fitted rungs read it
        band = np.searchsorted(cuts, (near[a, b, x] + far[a, b, x]) / 2.0)
        lead = np.abs(far[a, b, x] - near[a, b, x]) / (far[a, b, x] + near[a, b, x] + 1e-12)
        own, other = temperatures[a - 1, b - 1, x - 1, band], temperatures[b - 1, a - 1, x - 1, band]
        chance[a, b, x] = 1.0 / (1.0 + np.exp(-SHARP * lead / np.where(turned, other, own)))
    counts = np.zeros((most, most, most, 3, bands, bands), np.uint32)
    askings = Askings(bands)
    for place in places:
        for which in range(3):
            then = tuple(n + (kind == which) for kind, n in enumerate(place))
            if then[which] > most:
                continue
            before, after = askings.band(chance[place]), askings.band(chance[then])
            for way in (False, True):  # as the request meets it: turned, the first kind is the other one
                here = (place[1], place[0], place[2]) if way else place
                asked = 1 - which if way and which != FRESH else which
                np.add.at(counts[(*[n - 1 for n in here], asked)], (before[turned == way], after[turned == way]), 1)
    return {"cuts": cuts, "temperatures": temperatures, "counts": counts}


@cache
def fitted() -> tuple[Grouped, Askings]:
    """The calibrated reader of the lead and the record of askings this package ships."""
    with np.load(Path(__file__).with_name("telling.npz")) as kept:
        cuts, temperatures, counts = kept["cuts"], kept["temperatures"], kept["counts"]
    scorer = Leaning()
    rungs = {(*[n + 1 for n in place], band): Rung(scorer, {None: float(temperatures[(*place, band)])})
             for place in np.ndindex(temperatures.shape[:3]) for band in range(temperatures.shape[3])}
    record = {}
    for place in np.ndindex(counts.shape[:3]):
        for which in range(3):
            if counts[(*place, which)].any():
                here = tuple(n + 1 for n in place)
                record[here, which, tuple(n + (kind == which) for kind, n in enumerate(here))] = counts[(*place, which)]
    return Grouped(scorer, Grouping(cuts), rungs), Askings(counts.shape[-1], record)


@lru_cache(maxsize=32)
def worth(charge: float) -> Worth:
    return fitted()[1].worth(charge)


def read(apart: Measured) -> Told:
    """The nearer kind and the chance that it is the right one, as the kernel's rung for the input's group reads it;
    for counts of tokens no rung was fitted for, as the bare scores give it."""
    scores = fitted()[0].invoke(apart)
    choice = int(apart.second < apart.first)
    return Told(choice, abs(apart.lead), float(scores[choice] / (scores[FIRST] + scores[SECOND])), apart.heard)


def told(first: Sequence[np.ndarray], second: Sequence[np.ndarray], fresh: Sequence[np.ndarray]) -> Told:
    """The kind whose tokens are nearer the fresh sound's, on average over every pair of tokens."""
    return read(measured(first, second, fresh))


class Hearing:
    """Telling apart as an inquiry of the thinking frame: it stands at how many tokens of each were heard, and an
    asking is whose sound to hear again."""

    def __init__(self, tokens: Tokens, again: str, heard: str) -> None:
        self.kinds = [list(tokens.first), list(tokens.second), list(tokens.fresh)]
        self.more, self.again, self.heard = list(tokens.more), again, heard
        self.answer = told(*self.kinds)

    def standing(self) -> Standing:
        asking = {which: Request(self.heard, ((self.again, (which, len(self.kinds[which]))),), required=frozenset({0}))
                  for which in (FIRST, SECOND, FRESH) if self.more[which] > 0}
        first = self.answer.chance if self.answer.choice == FIRST else 1.0 - self.answer.chance
        return Standing((first, 1.0 - first), self.answer.heard, asking)

    def take(self, asking: Hashable, answer: object) -> None:
        if answer is None:  # nobody said it again: that sound is not asked for any more
            self.more[asking] = 0
            return
        self.kinds[asking].append(answer)
        self.more[asking] -= 1
        self.answer = told(*self.kinds)


def learner(charge: float = CHARGE, sure: Sureness | None = None) -> Learning:
    """The shipped record of askings as one that goes on learning from the askings made from it at ``charge``, and
    how sure to be along with it (``sure``; left out, a fresh one with this package's shrink)."""
    record = fitted()[1]
    return Learning(Askings(record.bands, record.counts), charge, tries=0, every=200, sure=Sureness(SHRINK) if sure is None else sure)


def tell(tokens: Tokens, again: str, heard: str, learning: Learning | None = None) -> Generator[Request, np.ndarray, Told]:
    """Answer from the tokens given, asking the kernel for a further one while that is worth more than answering: each
    asking wants a heard stretch (type ``heard``) from whose sound it is and how many of it were heard (type
    ``again``). Given a ``learner``, its record and its reading of how sure to be decide in place of the shipped
    record at the request's charge, and the chance stated is the one so read."""
    inquiry = Hearing(tokens, again, heard)
    yield from thinking([Unsure(inquiry, worth(float(tokens.charge)) if learning is None else learning)], WorkingMemory({}),
                        rounds=sum(max(0, left) for left in tokens.more))
    if learning is None or learning.read is None:
        return inquiry.answer
    return replace(inquiry.answer, chance=float(learning.read(np.array(inquiry.answer.chance))))
