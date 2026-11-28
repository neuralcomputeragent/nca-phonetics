"""Where the parts of words begin and end, from the words uncut and the names of their parts.

A course often gives its words whole (``radəs`` "wheel-of") and asks first what the parts are. The gloss says how many
parts a word has and in what order. A part is what recurs with its meaning, so the cuts sought are those under which
the words can be listed most briefly: each part once, as the way of saying it nearest its other ways, at a cost of
its sounds, and each other way as its change from that one: little for a sound left out or a near sound in its
place, the cost of a sound and more for a sound the listed way lacks. Listing each part once is what puts a sound that recurs into the part that recurs: a nasal that follows a
prefix in every word is the prefix's and not the first sound of eight stems. A word of one part fixes that part's
way, and a word given already cut is left as it is.

The count is brought down until neither moving one word's cuts lowers it nor moving one part's edge by a sound in
every word it is in (a prefix one sound short in all its words is not mended a word at a time), from several
beginnings, and the cuttings so reached are given the likeliest first. The count alone cannot tell a consonant that
belongs to five stems from five ways of a suffix; what can is whether the alternations a cutting leaves have an
account, which is asked of each in turn by ``alternations.underlying``.
"""
from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from functools import lru_cache
from itertools import combinations

from .surroundings import apart, heard

Way = tuple[str, ...]
ANOTHER = 0.1
"""What each further way of saying a part costs beside the change it takes."""
LEFT = 0.5
"""What a sound of the listed way costs where another way of the part leaves it out."""
ADDED = 0.5
"""What a sound costs, beyond listing it, in a way of the part that has it where the listed way does not."""
BEGINNINGS = 8
"""From so many cuttings the count is brought down: even cuts, the earliest, the latest, and others drawn by lot."""


@lru_cache(maxsize=None)
def _change(way: Way, listed: Way) -> float:
    """What it costs to give one way of saying a part as its change from the way listed: a sound of the listed way
    left out costs ``LEFT``, a sound for a near sound somewhat more and for a far one more still, and a sound the
    listed way lacks costs as much as listing it and ``ADDED`` besides."""
    row = [(1.0 + ADDED) * at for at in range(len(way) + 1)]
    for theirs in listed:
        last, row[0] = row[0], row[0] + LEFT
        for at, mine in enumerate(way, 1):
            other = 0.0 if mine == theirs else 0.5 * (0.2 + min(apart(mine, theirs), 3.0))
            last, row[at] = row[at], min(last + other, row[at] + LEFT, row[at - 1] + 1.0 + ADDED)
    return row[-1]


@lru_cache(maxsize=None)
def _listed(ways: frozenset[Way]) -> float:
    """What it costs to list a part said these ways: the sounds of one of them, and the change from it to each other."""
    return min(len(listed) + sum(_change(way, listed) for way in ways) for listed in ways) + ANOTHER * (len(ways) - 1)


def _cuts(length: int, parts: int) -> Iterator[tuple[int, ...]]:
    """Every way of cutting so many sounds into so many parts, none empty: where each part but the first begins."""
    return combinations(range(1, length), parts - 1)


def _pieces(sounds: Way, cuts: tuple[int, ...]) -> list[Way]:
    return [sounds[a:b] for a, b in zip((0, *cuts), (*cuts, len(sounds)))]


def parted(words: Sequence[tuple[str, str]], most: int = 6) -> list[list[tuple[str, str]]]:
    """The words cut into the parts their glosses name, as hyphens in the transcription: the likeliest cuttings, the
    best first, at most ``most`` of them. A word already cut into as many parts as its gloss names keeps its cuts."""
    return [cutting for _, cutting in ranked(words, most)]


def ranked(words: Sequence[tuple[str, str]], most: int = 6) -> list[tuple[float, list[tuple[str, str]]]]:
    """The likeliest cuttings of the words as ``parted`` gives them, each with what it costs to list."""
    names = [tuple(gloss.split("-")) for _, gloss in words]
    sounds, fixed = [], {}
    for at, (form, _) in enumerate(words):
        given = [heard(part) for part in form.split("-")]
        sounds.append(tuple(sound for part in given for sound in part))
        if len(given) == len(names[at]):
            ends = [sum(map(len, given[:k])) for k in range(1, len(given))]
            fixed[at] = tuple(ends)
        elif len(sounds[at]) < len(names[at]):
            raise ValueError(f"{form!r} has fewer sounds than {words[at][1]!r} names parts")
    free = [at for at in range(len(words)) if at not in fixed]

    def listing(cuts: dict[int, tuple[int, ...]]) -> float:
        said: dict[str, set[Way]] = {}
        for at, where in cuts.items():
            for name, piece in zip(names[at], _pieces(sounds[at], where)):
                said.setdefault(name, set()).add(piece)
        return sum(_listed(frozenset(ways)) for ways in said.values())

    def settled(cuts: dict[int, tuple[int, ...]]) -> tuple[float, dict[int, tuple[int, ...]]]:
        """The cutting reached from this one by moving one word's cuts, or one part's edge in all its words, while that
        lowers the count."""
        total = listing(cuts)
        moved = True
        while moved:
            moved = False
            for at in free:
                for where in _cuts(len(sounds[at]), len(names[at])):
                    now = listing({**cuts, at: where}) if where != cuts[at] else total
                    if now < total - 1e-9:
                        total, cuts, moved = now, {**cuts, at: where}, True
            for name in sorted({name for at in free for name in names[at]}):
                for edge, by in ((0, -1), (0, 1), (1, -1), (1, 1)):  # the part's beginning or its end, a sound earlier or later
                    shifted = dict(cuts)
                    for at in free:
                        for within, mine in enumerate(names[at]):
                            cut = within - 1 + edge  # which of the word's cuts is this edge of the part
                            if mine == name and 0 <= cut < len(cuts[at]):
                                where = list(shifted[at])
                                where[cut] += by
                                if all(a < b for a, b in zip((0, *where), (*where, len(sounds[at])))):
                                    shifted[at] = tuple(where)
                    now = listing(shifted) if shifted != cuts else total
                    if now < total - 1e-9:
                        total, cuts, moved = now, shifted, True
        return total, cuts

    def begun(kind: int) -> dict[int, tuple[int, ...]]:
        lot = random.Random(kind)
        cuts = dict(fixed)
        for at in free:
            length, parts = len(sounds[at]), len(names[at])
            cuts[at] = (tuple(round(k * length / parts) or 1 for k in range(1, parts)) if kind == 0 else tuple(range(1, parts)) if kind == 1
                        else tuple(range(length - parts + 1, length)) if kind == 2 else tuple(sorted(lot.sample(range(1, length), parts - 1))))
            if len(set(cuts[at])) < parts - 1 or (cuts[at] and cuts[at][-1] >= length):  # even cuts that fall together in a short word
                cuts[at] = tuple(range(1, parts))
        return cuts

    reached: dict[tuple[tuple[int, ...], ...], float] = {}
    for kind in range(BEGINNINGS if free else 1):
        total, cuts = settled(begun(kind))
        reached.setdefault(tuple(cuts[at] for at in range(len(words))), total)
    return [(total, [("-".join("".join(piece) for piece in _pieces(sounds[at], where)), words[at][1]) for at, where in enumerate(cutting)])
            for cutting, total in sorted(reached.items(), key=lambda pair: pair[1])[:most]]
