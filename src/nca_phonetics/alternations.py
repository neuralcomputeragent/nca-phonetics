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
that alternate, some parts may have the one underneath and others the other, with a rule each way. Where the sounds
said beside an alternating sound do not say why and the sounds underneath do, the rule is stated of those: a nasal
takes the place of a stop that is itself dropped. Of a sound said three ways, one way may come before the other:
its rule is followed wherever it holds, and the other's need only be true of the places left. A sound said in
several ways, each the same as the sound after it, is said as the next sound, in one rule. A sound that stands only
where a rule gives it, at the edge of a part past which the rule looks, has underneath the sound the rule makes it
from: beside another part it would be said otherwise. Within a part it could never be, and is left as it is said.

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

Place = tuple[str, str, str, str, tuple[str, ...], tuple[str, ...]]
"""A place in a word: the sound before the one before, the one before, the one after, the one after that, all the
sounds before, the nearest first, and all the sounds after, the nearest first."""
TIERS = ("vowel", "liquid", "nasal", "sibilant")
"""The kinds of sound that may follow, or shun, the nearest of their kind before or after."""

ZERO = ""
"""Nothing, where a part said one way has a sound and said another way has none."""
MANY = 4096
"""So many choices of what the alternating sounds are underneath are weighed."""
SPLIT = 6
"""In so many parts at most may two alternating sounds each be the one underneath in some."""
NEXT = "\u2192"
"""In place of the sound a rule gives: the same as the sound after."""


def _beside(line: Sequence[str], at: int) -> Place:
    """The two sounds said on each side of a place in a line and all the sounds before and after it, places where
    nothing is said passed over."""
    left = [EDGE, EDGE, *(sound for sound in line[:at] if sound)]
    right = [*(sound for sound in line[at + 1:] if sound), EDGE, EDGE]
    return left[-2], left[-1], right[0], right[1], tuple(reversed(left[2:])), tuple(right[:-2])


def _between(line: Sequence[str], at: int) -> Place:
    """The place between the sounds of a line before ``at`` and those from it on, where nothing stands."""
    return _beside([*line[:at], "?", *line[at:]], at)


def _followed(rules: Sequence[Rule], sound: str, place: Place, low: Place) -> Rule | None:
    """The first of the rules by which a sound is said otherwise in a place: a rule of what is said by the place
    as said, a rule of what is underneath by the place ``low`` among the sounds underneath."""
    def holds(rule: Rule) -> bool:
        behind, before, after, beyond, last, coming = low if rule.under else place
        return rule.holds(before, after, behind, beyond, last, coming)

    return next((rule for rule in rules if rule.elsewhere == sound and holds(rule)), None)


def worded(rule: Rule) -> str:
    """A rule in words, a sound dropped or put in said so."""
    if rule.there == ZERO:
        return f"/{rule.elsewhere}/ is dropped {rule.place()}"
    if rule.there == NEXT:
        return f"/{rule.elsewhere}/ is said as the next sound {rule.place()}"
    return f"[{rule.there}] is put in {rule.place()}" if rule.elsewhere == ZERO else str(rule)


@dataclass(frozen=True)
class Underlying:
    """Each part as its sounds underneath, and the rules by which a sound underneath is said otherwise somewhere,
    dropped (said as nothing), said as the sound after it (``NEXT``), or put in where nothing is underneath. Of two
    rules that hold of one sound in one place the earlier is followed."""

    parts: dict[str, tuple[str, ...]]
    rules: tuple[Rule, ...]

    def underneath(self, names: Sequence[str]) -> str:
        """A word of these parts before any rule, a space between its sounds."""
        return " ".join(sound for name in names for sound in self.parts[name])

    def said(self, names: Sequence[str]) -> str:
        """A word of these parts as it is said: each sound underneath in the way the rules give between its
        neighbours as they are themselves said, and a sound put in wherever two sounds so said stand as its rule
        names. A rule of the sounds underneath goes by those, whatever becomes of them."""
        under = [sound for name in names for sound in self.parts[name]]
        now, put = list(under), {}
        for _ in range(len(under) + 2):
            line = [sound for at, way in enumerate(now) for sound in ((put[at], way) if at in put else (way,))] + ([put[len(under)]] if len(under) in put else [])
            where = [at + sum(1 for before in put if before <= at) for at in range(len(under))]
            again = []
            for at, sound in enumerate(under):
                here = _beside(line, where[at])
                rule = _followed(self.rules, sound, here, _beside(under, at))
                again.append(sound if rule is None or (rule.there == NEXT and here[2] == EDGE) else here[2] if rule.there == NEXT else rule.there)
            added = {}
            for at in range(len(under) + 1):
                if at == len(under) or again[at]:  # a place between two sounds that are said, or at an edge
                    rule = _followed(self.rules, ZERO, _between(again, at), _between(under, at))
                    if rule is not None:
                        added[at] = rule.there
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
    if ZERO in (rule.elsewhere, rule.there) or rule.there == NEXT:
        return 0, 0
    lost = alphabet.described(rule.elsewhere) - alphabet.described(rule.there)
    return stated_by_reason(rule), sum(len(wanted & lost) for part in (rule, rule.also) if part is not None
                                       for wanted in (part.before, part.after, part.behind, part.beyond, part.last) if wanted is not None)


def _reasoned(rule: Rule, mine: set[Place], known: Lessons) -> bool:
    if rule.there == NEXT:  # a sound wholly like its neighbour
        return True
    if ZERO in (rule.elsewhere, rule.there):
        return False
    if rule.last is not None:  # a sound takes after the last of its kind before in what it gains, or loses what that one has
        return bool(((_of(rule.there) - _of(rule.elsewhere)) | (_of(rule.elsewhere) - _of(rule.there))) & (rule.last | {rule.tier}))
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
    lines = [[(name, within, sound) for part, name in zip(parts, names) for within, sound in enumerate(frames[name][part])] for parts, names in given]
    around: dict[str, set[Place]] = defaultdict(set)
    places: dict[tuple[str, int], dict[str, set[Place]]] = defaultdict(lambda: defaultdict(set))
    for line in lines:
        sounds = [sound for _, _, sound in line]
        for at, (name, within, sound) in enumerate(line):
            places[(name, within)][sound].add(_beside(sounds, at))
            around[sound].add(_beside(sounds, at))  # of nothing: where nothing is said in an alternating place
        heard_so = [sound for sound in sounds if sound]
        around[ZERO] |= {_between(heard_so, at) for at in range(len(heard_so) + 1)}  # between two sounds that stand together, and the edges
    kinds: dict[frozenset[str], list[tuple[str, int]]] = defaultdict(list)
    for place, sounds in places.items():
        if len(sounds) > 1:
            kinds[frozenset(sounds)].append(place)

    def met(kind: frozenset[str], sound: str) -> set[Place]:
        return set().union(*(places[place][sound] for place in kinds[kind]))

    found: dict[tuple[object, ...], list[Rule]] = {}

    def plain(first: str, second: str, mine: set[Place], other: set[Place]) -> list[Rule]:
        """The rules of one class of the neighbours by which ``first`` underneath could be said as ``second`` in the
        places ``mine``: true of none of the places ``other``, where ``first`` stands as it is or is said some third
        way. Where there is none and ``second`` is of a kind, by the nearest sound of that kind before or after."""
        key = ("plain", first, second, frozenset(mine), frozenset(other))
        if key not in found:
            near, theirs = {(place[1], place[2]) for place in mine}, {(place[1], place[2]) for place in other}
            out = [Rule(first, second, *shape) for shape, _ in islice(_rules(near, theirs, twice=True), MOST)] if mine and not near & theirs else []
            gained = sorted(_of(second) - _of(first) - set(TIERS), key=lambda term: _rank(frozenset({term}))) if first and second else []
            for tier, onward in product((*TIERS, *gained), (False, True)) if mine and not out and first and second else ():
                if tier in _of(second):
                    nearest = [{next((sound for sound in place[5 if onward else 4] if tier in _of(sound)), EDGE) for place in some} for some in (mine, other)]
                    if tier in TIERS:
                        out = [Rule(first, second, None, None, last=terms, tier=tier, onward=onward) for terms in _classes(*nearest)[0]]
                    elif EDGE not in nearest[0] and nearest[1] <= {EDGE}:  # of what the sound gains, one stands earlier (or later) and nowhere else
                        out = [Rule(first, second, None, None, last=frozenset({tier}), tier=tier, onward=onward)]
                    if out:
                        break
            found[key] = out
        return found[key]

    def wide(first: str, second: str, mine: set[Place], other: set[Place]) -> list[Rule]:
        """The rule by a sound beyond a neighbour, or of two places joined, where no one class of the neighbours does."""
        key = ("wide", first, second, frozenset(mine), frozenset(other))
        if key not in found:
            rule = _wider(first, second, {place[:4] for place in mine}, {place[:4] for place in other}, both=True) if mine else None
            found[key] = [rule] if rule is not None else []
        return found[key]

    Item = tuple[frozenset[str], str, str]
    Seen = tuple[list[Rule], list[Rule], set[Place], str | None]

    def options(kind: frozenset[str]) -> list[tuple[dict[tuple[str, int], str], dict[Item, Seen], Item | None]]:
        """What the places of one alternation may have underneath, each with the rules of what is said that could
        then say the rest (those of one class, else the wider one) and the places they are to hold in: one of its
        sounds in every place; or, for two sounds, the one in some parts and the other in the others, with a rule
        each way (an obstruent voiced before a voiced one, and voiceless before a voiceless one). Where a sound is
        said three ways and not both have a plain rule, also with one of the two coming first: the places where it
        is said that way do not count against the other's rule. The item that comes first is given third."""
        where, out = kinds[kind], []
        for first in sorted(kind):
            def stated(over: str | None) -> dict[Item, Seen]:
                items = {}
                for second in kind - {first}:
                    mine, skip = met(kind, second), over if second != over else None
                    other = around[first] | set().union(*(met(more, third) for more in kinds if first in more for third in more - {first, second}
                                                          if more != kind or third != skip))
                    easy = plain(first, second, mine, other)
                    items[(kind, first, second)] = (easy, [] if easy else wide(first, second, mine, other), mine, skip)
                return items

            out.append(({place: first for place in where}, stated(None), None))
            like = {second for second in kind - {first, ZERO} if first and all(place[2] == second for place in met(kind, second))}
            if len(like) > 1:  # said in several ways each the same as the sound after: as the next sound, in one rule
                mine = set().union(*(met(kind, second) for second in like))
                rules = [Rule(first, NEXT, None, terms) for terms in _classes({place[2] for place in mine}, {place[2] for place in around[first]})[0]]
                if rules:
                    out.append(({place: first for place in where}, {**{item: seen for item, seen in out[-1][1].items() if item[2] not in like},
                                                                    **{(kind, first, second): (rules, [], met(kind, second), None) for second in like}}, None))
            if len(kind) > 2 and not all(easy for easy, *_ in out[-1][1].values()):
                out += [({place: first for place in where}, stated(over), (kind, first, over)) for over in sorted(kind - {first})]
        if len(kind) == 2 and ZERO not in kind and 2 <= len(where) <= SPLIT:
            for mask in range(1, 2 ** len(where) - 1):
                has = {place: sorted(kind)[mask >> at & 1] for at, place in enumerate(where)}
                items = {}
                for first, second in permutations(sorted(kind)):
                    mine = set().union(*(places[place][second] for place in where if has[place] == first))
                    other = set().union(*(sounds.get(first, set()) for place, sounds in places.items() if has.get(place) != second))
                    easy = plain(first, second, mine, other)
                    items[(kind, first, second)] = (easy, [] if easy else wide(first, second, mine, other), mine, None)
                if all(easy or more for easy, more, *_ in items.values()):
                    out.append((has, items, None))
        return out

    def beneath(has: dict[tuple[str, int], str]) -> list[list[tuple[str, int, str, str]]]:
        """Every word as its places, each with the sound said there and the sound underneath."""
        return [[(name, within, sound, has[(name, within)] if (name, within) in has else next(iter(places[(name, within)])))
                 for name, within, sound in line] for line in lines]

    def below(low: list[list[tuple[str, int, str, str]]], item: Item, skip: str | None) -> tuple[set[Place], set[Place]]:
        """Among the sounds underneath, the places where an alternation's first sound is said as its second, and
        those where it is said otherwise (but for the way ``skip``, whose rule comes first)."""
        (kind, first, second), mine, other = item, set(), set()
        for line in low:
            under = [sound for *_, sound in line if sound]
            at, here, never = 0, set(), set()
            for name, within, sound, deep in line:
                if deep:
                    if deep == first and (sound != second or (name, within) in kinds[kind]) and not (sound == skip and (name, within) in kinds[kind]):
                        (mine if sound == second else other).add(_beside(under, at))
                    at += 1
                elif sound:  # put in before the sound underneath that comes next
                    (here if sound == second and (name, within) in kinds[kind] else never).add(at)
            if not first:
                mine |= {_between(under, at) for at in here}
                other |= {_between(under, at) for at in range(len(under) + 1) if at not in here | never}
        return mine, other

    weighed: list[tuple[tuple[int, ...], list[Rule], dict[tuple[str, int], str]]] = []
    for choice in islice(product(*(options(kind) for kind in kinds)), MANY):
        has = {place: sound for some, *_ in choice for place, sound in some.items()}
        wanted: dict[Item, list[Rule]] = {}
        seen: dict[Item, set[Place]] = {}
        low = None
        for _, items, _ in choice:
            for item, (easy, more, mine, skip) in items.items():
                if not easy:  # nothing plain in what is said: what is underneath, then the wider statements of each
                    low = beneath(has) if low is None else low
                    deep = below(low, item, skip)
                    easy = [replace(rule, under=True) for rule in plain(item[1], item[2], *deep)]
                    if not easy and not more:
                        easy = [replace(rule, under=True) for rule in wide(item[1], item[2], *deep)]
                    mine = deep[0] if easy else mine
                wanted[item], seen[item] = easy or more, mine
        if not all(wanted.values()):
            continue
        taken: dict[Item, Rule] = {}
        stated = 0
        while len(taken) < len(wanted):
            # The place that states the most of what is left, then the one with the most reasons.
            left = {item: rules for item, rules in wanted.items() if item not in taken}

            def worth(place: str) -> tuple[int, ...]:
                serving = [next(rule for rule in rules if rule.place() == place) for rules in left.values() if any(rule.place() == place for rule in rules)]
                reasons = sum(_reasoned(rule, seen[item], known) for item, rules in left.items() for rule in rules if rule.place() == place)
                return len(serving), reasons, *map(sum, zip(*map(_told, serving))), -_wordiness(serving[0]), -serving[0].terms()

            place = max(sorted({rule.place() for rules in left.values() for rule in rules}), key=worth)
            taken |= {item: next(rule for rule in rules if rule.place() == place) for item, rules in left.items() if any(rule.place() == place for rule in rules)}
            stated += 1
        reasons = sum(_reasoned(rule, seen[item], known) for item, rule in taken.items())
        ahead = {item for *_, item in choice if item is not None}
        weighed.append(((-stated, -sum(rule.under for rule in taken.values()), reasons, *map(sum, zip(*map(_told, taken.values()))),
                         -sum(map(_wordiness, taken.values())), -sum(rule.terms() for rule in taken.values())),
                        [rule for _, rule in sorted(taken.items(), key=lambda pair: (pair[0] not in ahead, -pair[1].terms()))], has))
    for _, taken, has in sorted(weighed, key=lambda item: item[0], reverse=True):  # the best account that gives the words back
        under = {name: list(max(frame.values(), key=lambda way: (len(way) - way.count(ZERO), way))) for name, frame in frames.items()}
        for (name, within), sound in has.items():
            under[name][within] = sound
        for name in frames:  # a place that never alternates has its one sound
            for within in range(len(under[name])):
                if len(places[(name, within)]) == 1:
                    under[name][within] = next(iter(places[(name, within)]))
        deep: dict[str, set[Place]] = defaultdict(set)
        for line in beneath(has) if any(rule.under for rule in taken) else ():
            sounds = [sound for *_, sound in line if sound]
            for at, sound in enumerate(sounds):
                deep[sound].add(_beside(sounds, at))
        for rule in taken:  # a sound that stands only where a rule gives it, at an edge the rule looks past
            if not rule.under and rule.also is None and ZERO not in (rule.elsewhere, rule.there) and rule.there != NEXT and all(
                    rule.holds(place[1], place[2], place[0], place[3], place[4], place[5]) for place in around[rule.there]):
                back = rule.before is not None or rule.behind is not None or (rule.last is not None and not rule.onward)
                on = rule.after is not None or rule.beyond is not None or (rule.last is not None and rule.onward)
                for name in frames:
                    for within in {0} if back and not on else {len(under[name]) - 1} if on and not back else ():
                        if under[name][within] == rule.there and len(places[(name, within)]) == 1:
                            under[name][within] = rule.elsewhere
        rules = list(dict.fromkeys([*taken, *_widened(taken, around, deep)]))
        answer = Underlying({name: tuple(sound for sound in sounds if sound) for name, sounds in under.items()}, tuple(rules))
        if all(answer.said(names) == " ".join(sound for part in parts for sound in part) for parts, names in given):
            return answer
    return None


def _changed(sound: str, change: object) -> str | None:
    """A sound after a change (the steps of it, or nothing for a sound dropped), where the change can be made in it
    and the alphabet writes the outcome."""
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


def _widened(rules: list[Rule], around: dict[str, set[Place]], deep: dict[str, set[Place]]) -> list[Rule]:
    """The same rules for the sounds of their class that do not alternate in the words given. Rules that change
    several sounds alike in one place are one rule of a class of sounds: the plainest class of them that the rule is
    true of, no sound of it that the change can be made in standing in the place unchanged. The change is made in a
    further sound only where it gives a sound the language has: voiced stops voiceless at the end of a word do not
    make voiceless nasals of the nasals. But a sound that has every class shared by the sounds changed in one place,
    and nowhere stands there unchanged, is changed as the nearest of them is, even where that gives a sound not
    met: with ``t``, ``s`` and ``z`` said farther back before a front vowel, ``d`` is too. ``deep`` has each
    sound's places among the sounds underneath, which a rule of those is held against."""
    alike: dict[tuple[str, object], list[Rule]] = defaultdict(list)
    beside: dict[str, list[Rule]] = defaultdict(list)
    for rule in rules:
        if rule.elsewhere != ZERO and rule.there != NEXT:
            alike[(rule.place(), ZERO if rule.there == ZERO else _steps(rule.there, rule.elsewhere))].append(rule)
            beside[rule.place()].append(rule)
    have = {rule.elsewhere for rule in rules}
    out: list[Rule] = []

    def kept(shape: Rule, sound: str) -> bool:
        """Whether the sound stands unchanged somewhere in the rule's place."""
        return any(shape.holds(place[1], place[2], place[0], place[3], place[4], place[5]) for place in (deep if shape.under else around).get(sound, ()))

    for (_, change), some in alike.items():
        if len(some) < 2:
            continue
        common = frozenset.intersection(*(_of(rule.elsewhere) for rule in some))
        for term in sorted(common, key=lambda term: _rank(frozenset({term}))):
            more = [sound for sound in around if sound and sound not in have and term in _of(sound) and _changed(sound, change) in around]
            if not any(kept(some[0], sound) for sound in more):
                out += [replace(some[0], elsewhere=sound, there=_changed(sound, change) or ZERO) for sound in more]
                break
    for some in beside.values():
        if len(some) < 2 or any(rule.there == ZERO for rule in some):
            continue
        common = frozenset.intersection(*(_of(rule.elsewhere) for rule in some))
        manners = frozenset({*alphabet.MANNERS, "lateral"})
        for sound in around:
            if sound and sound not in have | {rule.elsewhere for rule in out} and common <= _of(sound) and not kept(some[0], sound):
                near = sorted(some, key=lambda rule: (alphabet.described(rule.elsewhere) & manners != alphabet.described(sound) & manners, apart(rule.elsewhere, sound)))
                image = next((there for there in (_changed(sound, _steps(rule.there, rule.elsewhere)) for rule in near) if there), None)
                if image is not None:
                    out.append(replace(some[0], elsewhere=sound, there=image))
    return out
