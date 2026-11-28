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

``inside`` builds the like account where no two rules undo each other but the account has taken a part as it is said
alone: the part as it is before another part, a rule of the sounds underneath for each change, and those rules stated
also of the other sounds of their kind where they are alike. It is kept where every word comes back.

``listed`` states again a rule that needed an "or": by the sounds on one side of the changed sound, where those are
three or more and none of them stands on that side of the sound unchanged.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from itertools import islice
from typing import Any

from . import alphabet
from .surroundings import EDGE, MOST, Rule, _classes, _of, _rules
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
    if all(place[2] == EDGE and place[0] == EDGE for place in mine) and not any(place[2] == EDGE and place[0] == EDGE for place in other):
        yield Rule(first, second, None, _EDGE, behind=_EDGE, under=True)  # at the end of a word of one open syllable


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


def _lines(parts: dict[str, tuple[str, ...]], given: Given) -> Iterator[tuple[list[str], list[str], list[int]]]:
    """Each word whose sounds underneath lie along its sounds as said: both lines, and the part of each sound."""
    for word, names in given:
        under = [sound for name in names for sound in parts[name]]
        said = [sound for part in word for sound in part]
        if len(under) == len(said):
            yield under, said, [number for number, name in enumerate(names) for _ in parts[name]]


def _others(rules: list[Rule], parts: dict[str, tuple[str, ...]], given: Given, beside: Callable[..., Place]) -> list[Rule]:
    """Rules alike in their place and in what the sound gains or loses, stated also of the other sounds of their
    kind that nowhere stand unchanged in that place, where the change gives a symbol the alphabet can write."""
    if len(rules) < 2:
        return []
    change = [(alphabet.described(rule.there) - alphabet.described(rule.elsewhere), alphabet.described(rule.elsewhere) - alphabet.described(rule.there))
              for rule in rules]
    shapes = {replace(rule, elsewhere="", there="") for rule in rules}
    if len(set(change)) != 1 or len(shapes) != 1:
        return []
    gained, lost = change[0]
    kind = "vowel" if all("vowel" in _of(rule.elsewhere) for rule in rules) else "consonant" if all("consonant" in _of(rule.elsewhere) for rule in rules) else ""
    out = []
    for sound in sorted({sound for part in parts.values() for sound in part} - {rule.elsewhere for rule in rules}):
        if not kind or kind not in _of(sound) or gained <= alphabet.described(sound):
            continue
        try:
            changed = alphabet.symbol((alphabet.described(sound) - lost) | gained)
        except alphabet.Unknown:
            continue
        rule = replace(rules[0], elsewhere=sound, there=changed)
        stands = any(low == sound and high == sound and rule.holds(*(lambda place: (place[1], place[2], place[0], place[3], place[4], place[5], place[6]))(beside(under, at, owner)))
                     for under, said, owner in _lines(parts, given) for at, (low, high) in enumerate(zip(under, said)))
        if not stands:
            out.append(rule)
    return out


def inside(found: Any, given: Given, beside: Callable[..., Place]) -> Any:
    """The account in which every part has underneath the sounds it is said with before another part, and what
    it is said with alone follows by rules of the sounds underneath, where such an account gives every word back;
    else the account as it was."""
    shown: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for word, names in given:
        for part, name in zip(word[:-1], names[:-1]):
            shown[name].add(part)
    parts, moved = dict(found.parts), set()
    if any(len(ways) > 1 for ways in shown.values()):
        return found  # a part said two ways before other parts shows no one form there
    for name, ways in shown.items():
        way = next(iter(ways))
        if len(ways) == 1 and len(way) == len(parts[name]) and way != parts[name]:
            moved |= {(seen, now) for now, seen in zip(parts[name], way) if now != seen}
            parts[name] = way
    if not moved:
        return found
    mine: dict[tuple[str, str], set[Place]] = defaultdict(set)
    other: dict[str, set[Place]] = defaultdict(set)
    for under, said, owner in _lines(parts, given):
        for at, (low, high) in enumerate(zip(under, said)):
            if any(low == first for first, _ in moved):
                (mine[(low, high)] if (low, high) in moved else other[low]).add(beside(under, at, owner))
    if set(mine) != moved:
        return found
    could: dict[tuple[str, str], list[Rule]] = {}
    for (first, second), places in mine.items():
        others = other[first] | {place for (low, _), some in mine.items() if low == first for place in some} - places
        could[(first, second)] = list(_stated(first, second, places, others))
    alike: dict[object, list[tuple[str, str]]] = defaultdict(list)  # changes that gain and lose the same are one change
    for first, second in sorted(mine):
        alike[(alphabet.described(second) - alphabet.described(first), alphabet.described(first) - alphabet.described(second))].append((first, second))
    rules, further = [], []
    for some in alike.values():
        shapes = [[replace(rule, elsewhere="", there="") for rule in could[change]] for change in some]
        shape = next((shape for shape in shapes[0] if all(shape in theirs for theirs in shapes[1:])), None)
        if shape is None:
            return found  # sounds changed alike must be changed in one and the same place
        stated = [replace(shape, elsewhere=first, there=second) for first, second in some]
        rules += stated
        further += _others(stated, parts, given, beside)
    rest = [rule for rule in found.rules if (rule.there, rule.elsewhere) not in moved]
    tried = replace(found, parts=parts, rules=(*rules, *further, *rest))
    back = all(tried.said(names).split() == [sound for part in word for sound in part] for word, names in given)
    return tried if back else found


def listed(found: Any, given: Given, beside: Callable[..., Place]) -> Any:
    """The account with a rule that says "or" stated again by the sounds on one side, where the changed places
    have three or more different sounds there and none of them stands there in an unchanged place: after (or
    before) any of these, each named by the plainest class that holds it and no neighbour of the unchanged."""
    for rule in found.rules:
        if rule.also is None or rule.under or rule.elsewhere in (ZERO,) or rule.there in (ZERO, NEXT, AGAIN):
            continue
        mine, other = set(), set()
        for under, said, owner in _lines(found.parts, given):
            for at, (low, high) in enumerate(zip(under, said)):
                if low == rule.elsewhere:
                    (mine if high == rule.there else other).add(beside(said, at, owner))
        for side in (1, 2):
            here, there = {place[side] for place in mine}, {place[side] for place in other}
            if len(here) < 3 or here & there or EDGE in here:
                continue
            stated, left = None, set(here)
            while left:  # the class that holds most of the sounds still unnamed, and no neighbour of the unchanged
                could = {terms for sound in left for terms in _classes({sound}, there | {EDGE})[0]}
                if not could:
                    break
                terms = max(sorted(could, key=sorted), key=lambda some: sum(some <= _of(sound) for sound in left))
                left -= {sound for sound in left if terms <= _of(sound)}
                stated = Rule(rule.elsewhere, rule.there, *((terms, None) if side == 1 else (None, terms)), also=stated)
            if left:
                continue
            if stated is not None:
                tried = replace(found, rules=tuple(stated if one is rule else one for one in found.rules))
                if all(tried.said(names).split() == [sound for part in word for sound in part] for word, names in given):
                    return tried  # one rule so stated; a rule made here says "or" by its making and is not stated again
    return found
