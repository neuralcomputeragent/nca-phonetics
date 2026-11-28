"""What the parts of a language's words are underneath, from words in which a part is said more than one way.

A course gives words cut into their parts with what each part means (``rat`` "wheel", ``rad-əs`` "wheel-of"). A part
said two ways alternates: in some place one way has one sound and the other another, or nothing. Either the part has
the first sound there and it is said as the second in some surroundings, or the other way round. An account stands
if its rule is true of every word given: the surroundings in which the alternating sound is said the second way must
be of a class that none of the places of the first sound is of, in any word, alternating or not. A stem that keeps
``t`` between vowels is what refutes "``t`` is said ``d`` between vowels".

A sound dropped is said as nothing in a class of surroundings no kept instance of it stands in. A sound put in has
nothing underneath, and appears between two neighbours of a class that no two sounds standing together anywhere are
of. Of the accounts that stand, the one that states the alternations with the fewest places is taken (a pair with no
stem to refute either account goes the way of the pairs beside it), then the one whose changes have their reasons
(``reasons.natural``). A rule shared by several sounds is stated of the plainest class of them it is true of, and so
reaches the sounds of that class that happen not to alternate in the words given. Two sounds of a kind that
alternate where no class of their neighbours says why may follow the last sound of their kind before, whatever
stands between: a vowel takes after the vowel before it, a liquid is unlike the liquid before it. Of two sounds
that alternate, some parts may have the one underneath and others the other, with a rule each way.

The answer is checked: every word, said from the underlying forms of its parts by the rules, comes back as given.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import islice, permutations, product

from . import alphabet
from .reasons import Lessons, _steps, lessons, natural, natural_wider, stated_by_reason
from .surroundings import EDGE, MOST, Rule, _classes, _of, _rank, _rules, _wider, apart, heard

Place = tuple[str, str, str, str, tuple[str, ...]]
"""A place in a word: the sound before the one before, the one before, the one after, the one after that, and all the
sounds before, the nearest first."""
TIERS = ("vowel", "liquid", "nasal", "sibilant")
"""The kinds of sound that may follow, or shun, the last of their kind before."""

ZERO = ""
"""Nothing, where a part said one way has a sound and said another way has none."""
MANY = 4096
"""So many choices of what the alternating sounds are underneath are weighed."""
SPLIT = 6
"""In so many parts at most may two alternating sounds each be the one underneath in some."""


def _beside(line: Sequence[str], at: int) -> Place:
    """The two sounds said on each side of a place in a line and all the sounds before it, places where nothing is
    said passed over."""
    left = [EDGE, EDGE, *(sound for sound in line[:at] if sound)]
    right = [*(sound for sound in line[at + 1:] if sound), EDGE, EDGE][:2]
    return left[-2], left[-1], right[0], right[1], tuple(reversed(left[2:]))


def worded(rule: Rule) -> str:
    """A rule in words, a sound dropped or put in said so."""
    if rule.there == ZERO:
        return f"/{rule.elsewhere}/ is dropped {rule.place()}"
    return f"[{rule.there}] is put in {rule.place()}" if rule.elsewhere == ZERO else str(rule)


@dataclass(frozen=True)
class Underlying:
    """Each part as its sounds underneath, and the rules by which a sound underneath is said otherwise somewhere,
    dropped (said as nothing), or put in where nothing is underneath."""

    parts: dict[str, tuple[str, ...]]
    rules: tuple[Rule, ...]

    def underneath(self, names: Sequence[str]) -> str:
        """A word of these parts before any rule, a space between its sounds."""
        return " ".join(sound for name in names for sound in self.parts[name])

    def said(self, names: Sequence[str]) -> str:
        """A word of these parts as it is said: each sound underneath in the way the rules give between its
        neighbours as they are themselves said, and a sound put in wherever two sounds so said stand as its rule
        names."""
        under = [sound for name in names for sound in self.parts[name]]
        now, put = list(under), {}
        for _ in range(len(under) + 2):
            line = [sound for at, way in enumerate(now) for sound in ((put[at], way) if at in put else (way,))] + ([put[len(under)]] if len(under) in put else [])
            where = [at + sum(1 for before in put if before <= at) for at in range(len(under))]
            again = []
            for at, sound in enumerate(under):
                behind, before, after, beyond, last = _beside(line, where[at])
                holding = [rule for rule in self.rules if rule.elsewhere == sound and rule.holds(before, after, behind, beyond, last)]
                again.append(max(holding, key=Rule.terms).there if holding else sound)
            added = {}
            for at in range(len(under) + 1):
                if at == len(under) or again[at]:  # a place between two sounds that are said, or at an edge
                    behind, before, _, _, last = _beside([*again[:at], "?"], at)
                    _, _, after, beyond, _ = _beside(["?", *again[at:]], 0)
                    holding = [rule for rule in self.rules if rule.elsewhere == ZERO and rule.holds(before, after, behind, beyond, last)]
                    if holding:
                        added[at] = max(holding, key=Rule.terms).there
            if again == now and added == put:
                break
            now, put = again, added
        line = [sound for at, way in enumerate(now) for sound in ((put[at], way) if at in put else (way,))] + ([put[len(under)]] if len(under) in put else [])
        return " ".join(sound for sound in line if sound)


def cut(words: Sequence[tuple[str, str]]) -> list[tuple[tuple[tuple[str, ...], ...], tuple[str, ...]]]:
    """Words given as a transcription and a gloss, the parts of each divided by hyphens: the sounds of each part,
    and the names of the parts."""
    out = []
    for form, gloss in words:
        parts, names = tuple(heard(part) for part in form.split("-")), tuple(gloss.split("-"))
        if len(parts) != len(names):
            raise ValueError(f"{form!r} has {len(parts)} parts and {gloss!r} names {len(names)}")
        out.append((parts, names))
    return out


def _framed(ways: set[tuple[str, ...]]) -> dict[tuple[str, ...], tuple[str, ...]]:
    """Each way a part is said laid along the longest, nothing standing where a shorter way lacks a sound: of the
    layings, the one that changes least, a sound for a near sound costing less than a sound for nothing and that
    less than a sound for a far one."""
    longest = max(ways, key=lambda way: (len(way), way))

    def cost(mine: str, theirs: str) -> float:
        return 0.0 if mine == theirs else 0.2 + min(apart(mine, theirs), 3.0)

    out = {}
    for way in ways:
        # best[i][j]: the least change laying the first i sounds of the way along the first j of the longest
        best = [[0.0 if i == 0 else float("inf")] * (len(longest) + 1) for i in range(len(way) + 1)]
        for j in range(1, len(longest) + 1):
            best[0][j] = float(j)
            for i in range(1, min(j, len(way)) + 1):
                best[i][j] = min(best[i - 1][j - 1] + cost(way[i - 1], longest[j - 1]), best[i][j - 1] + 1.0)
        laid, i = [], len(way)
        for j in range(len(longest), 0, -1):
            if i and best[i][j] == best[i - 1][j - 1] + cost(way[i - 1], longest[j - 1]):
                i -= 1
                laid.append(way[i])
            else:
                laid.append(ZERO)
        out[way] = tuple(reversed(laid))
    return out


def _wordiness(rule: Rule) -> int:
    """How far a rule's classes are from the plainest words (vowel, consonant, the edge of a word)."""
    mine = sum(_rank(wanted)[0] for wanted in (rule.before, rule.after, rule.behind, rule.beyond, rule.last) if wanted is not None)
    return mine + (_wordiness(rule.also) if rule.also is not None else 0)


def _told(rule: Rule) -> tuple[int, int]:
    """How many terms of a rule's classes name its reason: what the sound gains there, and what it loses there (a
    sound made unlike its neighbour loses what the neighbour has)."""
    if ZERO in (rule.elsewhere, rule.there):
        return 0, 0
    lost = alphabet.described(rule.elsewhere) - alphabet.described(rule.there)
    return stated_by_reason(rule), sum(len(wanted & lost) for part in (rule, rule.also) if part is not None
                                       for wanted in (part.before, part.after, part.behind, part.beyond, part.last) if wanted is not None)


def _reasoned(rule: Rule, mine: set[Place], known: Lessons) -> bool:
    if ZERO in (rule.elsewhere, rule.there):
        return False
    if rule.last is not None:  # a sound takes after the last of its kind before in what it gains, or loses what that one has
        return bool(((_of(rule.there) - _of(rule.elsewhere)) | (_of(rule.elsewhere) - _of(rule.there))) & rule.last)
    if rule.also is None and rule.behind is None and rule.beyond is None:
        return natural(rule, {(place[1], place[2]) for place in mine}, known)
    return natural_wider(rule, {place[:4] for place in mine}, known)


def underlying(words: Sequence[tuple[str, str]], known: Lessons | None = None) -> Underlying | None:
    """The underlying forms of the parts of these words and the rules that give the words as said, or nothing where
    no account stands or the words do not come back."""
    known = lessons() if known is None else known
    given = cut(words)
    said: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for parts, names in given:
        for part, name in zip(parts, names):
            said[name].add(part)
    frames = {name: _framed(ways) for name, ways in said.items()}
    around: dict[str, set[Place]] = defaultdict(set)
    places: dict[tuple[str, int], dict[str, set[Place]]] = defaultdict(lambda: defaultdict(set))
    for parts, names in given:
        line = [(name, within, sound) for part, name in zip(parts, names) for within, sound in enumerate(frames[name][part])]
        sounds = [sound for _, _, sound in line]
        for at, (name, within, sound) in enumerate(line):
            places[(name, within)][sound].add(_beside(sounds, at))
            around[sound].add(_beside(sounds, at))  # of nothing: where nothing is said in an alternating place
        heard_so = [sound for sound in sounds if sound]
        for at in range(len(heard_so) + 1):  # every place between two sounds that stand together, and the two edges
            around[ZERO].add((*_beside([*heard_so[:at], "?"], at)[:2], *_beside(["?", *heard_so[at:]], 0)[2:4], tuple(reversed(heard_so[:at]))))
    kinds: dict[frozenset[str], list[tuple[str, int]]] = defaultdict(list)
    for place, sounds in places.items():
        if len(sounds) > 1:
            kinds[frozenset(sounds)].append(place)

    def met(kind: frozenset[str], sound: str) -> set[Place]:
        return set().union(*(places[place][sound] for place in kinds[kind]))

    def accounts(first: str, second: str, mine: set[Place], other: set[Place]) -> list[Rule]:
        """The rules by which ``first`` underneath could be said as ``second`` in the places ``mine``: true of none
        of the places ``other``, where ``first`` stands as it is or is said some third way."""
        if not mine:
            return []
        near, theirs = {(place[1], place[2]) for place in mine}, {(place[1], place[2]) for place in other}
        plain = [Rule(first, second, *shape) for shape, _ in islice(_rules(near, theirs), MOST)] if not near & theirs else []
        for tier in TIERS if not plain and first and second else ():
            if tier in _of(first) & _of(second):  # two sounds of a kind: the last of their kind before may be why
                lasts = [{next((sound for sound in place[4] if tier in _of(sound)), EDGE) for place in some} for some in (mine, other)]
                plain = [Rule(first, second, None, None, last=terms, tier=tier) for terms in _classes(*lasts)[0]]
                break
        wider = _wider(first, second, {place[:4] for place in mine}, {place[:4] for place in other}, both=True) if not plain else None
        return plain or ([wider] if wider is not None else [])

    Item = tuple[frozenset[str], str, str]

    def options(kind: frozenset[str]) -> list[tuple[dict[tuple[str, int], str], dict[Item, list[Rule]]]]:
        """What the places of one alternation may have underneath, each with the rules that could then say the rest:
        one of its sounds in every place; or, for two sounds, the one in some parts and the other in the others,
        with a rule each way (an obstruent voiced before a voiced one, and voiceless before a voiceless one)."""
        where, out = kinds[kind], []
        for first in sorted(kind):
            items = {(kind, first, second): accounts(first, second, met(kind, second), around[first] | set().union(
                *(met(more, third) for more in kinds if first in more for third in more - {first, second}))) for second in kind - {first}}
            if all(items.values()):
                out.append(({place: first for place in where}, items))
        if len(kind) == 2 and ZERO not in kind and 2 <= len(where) <= SPLIT:
            for mask in range(1, 2 ** len(where) - 1):
                has = {place: sorted(kind)[mask >> at & 1] for at, place in enumerate(where)}
                items = {}
                for first, second in permutations(sorted(kind)):
                    mine = set().union(*(places[place][second] for place in where if has[place] == first))
                    other = set().union(*(sounds.get(first, set()) for place, sounds in places.items() if has.get(place) != second))
                    items[(kind, first, second)] = accounts(first, second, mine, other)
                if all(items.values()):
                    out.append((has, items))
        return out

    weighed: list[tuple[tuple[int, ...], dict[Item, Rule], dict[tuple[str, int], str]]] = []
    for choice in islice(product(*(options(kind) for kind in kinds)), MANY):
        wanted = {item: rules for _, items in choice for item, rules in items.items()}
        taken: dict[Item, Rule] = {}
        stated = 0
        while len(taken) < len(wanted):
            # The place that states the most of what is left, then the one with the most reasons.
            left = {item: rules for item, rules in wanted.items() if item not in taken}

            def worth(place: str) -> tuple[int, ...]:
                serving = [next(rule for rule in rules if rule.place() == place) for rules in left.values() if any(rule.place() == place for rule in rules)]
                reasons = sum(_reasoned(rule, met(item[0], item[2]), known) for item, rules in left.items() for rule in rules if rule.place() == place)
                return len(serving), reasons, *map(sum, zip(*map(_told, serving))), -_wordiness(serving[0]), -serving[0].terms()

            place = max(sorted({rule.place() for rules in left.values() for rule in rules}), key=worth)
            taken |= {item: next(rule for rule in rules if rule.place() == place) for item, rules in left.items() if any(rule.place() == place for rule in rules)}
            stated += 1
        reasons = sum(_reasoned(rule, met(kind, second), known) for (kind, _, second), rule in taken.items())
        weighed.append(((-stated, reasons, *map(sum, zip(*map(_told, taken.values()))), -sum(map(_wordiness, taken.values())),
                         -sum(rule.terms() for rule in taken.values())), taken, {place: sound for has, _ in choice for place, sound in has.items()}))
    for _, taken, has in sorted(weighed, key=lambda item: item[0], reverse=True):  # the best account that gives the words back
        under = {name: list(max(frame.values(), key=lambda way: (len(way) - way.count(ZERO), way))) for name, frame in frames.items()}
        for (name, within), sound in has.items():
            under[name][within] = sound
        for name in frames:  # a place that never alternates has its one sound
            for within in range(len(under[name])):
                if len(places[(name, within)]) == 1:
                    under[name][within] = next(iter(places[(name, within)]))
        rules = [*taken.values(), *_widened(list(taken.values()), around)]
        answer = Underlying({name: tuple(sound for sound in sounds if sound) for name, sounds in under.items()}, tuple(rules))
        if all(answer.said(names) == " ".join(sound for part in parts for sound in part) for parts, names in given):
            return answer
    return None


def _widened(rules: list[Rule], around: dict[str, set[Place]]) -> list[Rule]:
    """The same rules for the sounds of their class that do not alternate in the words given. Rules that change
    several sounds alike in one place are one rule of a class of sounds: the plainest class of them that the rule is
    true of, no sound of it that the change can be made in standing in the place unchanged. The change is made in a
    further sound only where it gives a sound the language has: voiced stops voiceless at the end of a word do not
    make voiceless nasals of the nasals."""
    alike: dict[tuple[str, object], list[Rule]] = defaultdict(list)
    for rule in rules:
        if rule.elsewhere != ZERO:
            alike[(rule.place(), ZERO if rule.there == ZERO else _steps(rule.there, rule.elsewhere))].append(rule)
    have = {rule.elsewhere for rule in rules}
    out = []
    for (_, change), some in alike.items():
        if len(some) < 2:
            continue
        common = frozenset.intersection(*(_of(rule.elsewhere) for rule in some))
        shape = some[0]

        def changed(sound: str) -> str | None:
            """The sound after the change, where the change can be made in it."""
            if change == ZERO:
                return ZERO
            terms = alphabet.described(sound)
            for lost, gained in change:
                if not lost <= terms:
                    return None
                terms = terms - lost | gained
            try:
                return alphabet.symbol(terms)
            except alphabet.Unknown:
                return None

        for term in sorted(common, key=lambda term: _rank(frozenset({term}))):
            more = [sound for sound in around if sound and sound not in have and term in _of(sound) and changed(sound) in around]
            if all(not shape.holds(place[1], place[2], place[0], place[3], place[4]) for sound in more for place in around[sound]):
                out += [replace(shape, elsewhere=sound, there=changed(sound) or ZERO) for sound in more]
                break
    return out
