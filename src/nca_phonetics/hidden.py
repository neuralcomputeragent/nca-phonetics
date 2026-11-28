"""An account mended where two of its rules undo each other.

Where an account says one sound is said as another and, by a second rule, the other as the first, a cause is hidden:
one of the two is the true change, and what causes it is a sound that another rule alters before it is said. That is
looked for only where it can be: where the sound stands, in some word, next to one that is said otherwise than it is
underneath. A part
shows what it is underneath where it is not the last of its word, since nothing at the end of the word acts on it
there. So every part that alternates between the two sounds is given the sound it has before another part, and one
rule is stated of the places where that sound is then said otherwise, read among the sounds underneath: by one
class of a neighbour, or by a class of the neighbour with the end or the beginning of the word beyond it. The
mended account is kept if every word comes back from it and it has fewer rules.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from itertools import islice
from typing import Any

from .surroundings import EDGE, MOST, Rule, _classes, _rules
from .weighing import AGAIN, NEXT, ZERO, Place

Given = Sequence[tuple[tuple[tuple[str, ...], ...], tuple[str, ...]]]
_EDGE = frozenset({"edge"})


def _stated(first: str, second: str, mine: set[Place], other: set[Place]) -> Iterator[Rule]:
    """Rules by which ``first`` underneath is said ``second`` in the places ``mine`` and in none of ``other``."""
    near, theirs = {(place[1], place[2]) for place in mine}, {(place[1], place[2]) for place in other}
    if not near & theirs:
        for shape, _ in islice(_rules(near, theirs, twice=True), MOST):
            yield Rule(first, second, *shape, under=True)
    for side, far in ((2, 3), (1, 0)):  # the neighbour after with the end of the word beyond it; the one before with the beginning
        if all(place[far] == EDGE for place in mine):
            for terms in _classes({place[side] for place in mine}, {place[side] for place in other if place[far] == EDGE} | {EDGE})[0]:
                yield (Rule(first, second, None, terms, beyond=_EDGE, under=True) if side == 2
                       else Rule(first, second, terms, None, behind=_EDGE, under=True))


def _altered_beside(found: Any, given: Given, sounds: set[str]) -> bool:
    """Whether, in some word, one of the two sounds is said as the other next to a sound that is itself said
    otherwise than it is underneath: a neighbour that some rule alters."""
    for word, names in given:
        under = [sound for name in names for sound in found.parts[name]]
        said = [sound for part in word for sound in part]
        if len(under) != len(said):
            continue
        for at, (low, high) in enumerate(zip(under, said)):
            if low != high and {low, high} == sounds and any(0 <= k < len(under) and under[k] != said[k] for k in (at - 1, at + 1)):
                return True
    return False


def mended(found: Any, given: Given, beside: Callable[..., Place]) -> Any:
    """The account with one rule read underneath in place of two rules that undo each other, where that gives every
    word back; else the account as it was. ``given`` is the words in their parts, ``beside`` the place of a sound in
    a line."""
    signs = (ZERO, NEXT, AGAIN)
    pairs = [(one, two) for at, one in enumerate(found.rules) for two in found.rules[at + 1:]
             if one.elsewhere == two.there and one.there == two.elsewhere and one.elsewhere not in signs and one.there not in signs]
    inside: dict[str, set[tuple[str, ...]]] = defaultdict(set)  # each part as it is said before another part
    for parts, names in given:
        for part, name in zip(parts[:-1], names[:-1]):
            inside[name].add(part)
    for one, two in pairs:
        sounds = {one.elsewhere, one.there}
        if not _altered_beside(found, given, sounds):
            continue  # both neighbours are said as they are: nothing hides a cause, and the two rules are two changes
        parts = dict(found.parts)
        for name, ways in inside.items():
            if len(ways) == 1 and len(next(iter(ways))) == len(parts[name]):
                shown = next(iter(ways))
                parts[name] = tuple(seen if seen in sounds and now in sounds else now for now, seen in zip(parts[name], shown))
        mine: dict[tuple[str, str], set[Place]] = defaultdict(set)
        other: dict[str, set[Place]] = defaultdict(set)
        for word, names in given:
            under = [sound for name in names for sound in parts[name]]
            said = [sound for part in word for sound in part]
            owner = [number for number, name in enumerate(names) for _ in parts[name]]
            if len(under) != len(said):
                continue  # a sound dropped or put in: the two lines do not lie along each other
            for at, (low, high) in enumerate(zip(under, said)):
                if low in sounds:
                    (mine[(low, high)] if high != low and high in sounds else other[low]).add(beside(under, at, owner))
        if len(mine) != 1:
            continue  # still both ways, or neither
        (first, second), places = next(iter(mine.items()))
        rest = tuple(rule for rule in found.rules if rule is not one and rule is not two)
        for rule in _stated(first, second, places, other[first]):
            tried = replace(found, parts=parts, rules=(rule, *rest))
            if all(tried.said(names).split() == [sound for part in word for sound in part] for word, names in given):
                return tried
    return found
