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
several ways, each the same as the sound after it, is said as the next sound, in one rule. A sound met only
where a rule gives it, in a place of its part that the rule looks out of, has underneath the sound the rule makes
it from, unless the two sounds stand in surroundings of one sort somewhere: beside another part it would be said
otherwise. Within a part it could never be, and is left as it is said. Where several parts alternate among the
same sounds and are said differently in one surrounding (the bare word, or before a vowel), each has underneath
what it is said with there. A sound changed or dropped only next to the very same sound is so stated, and the
statement is of every sound; and a sound may lose what a sound later or earlier in the word has.

Accounts are weighed in this order: the fewest places, two places joined counting as two unless they are the end of
a syllable (the end of a word, or before a consonant); the most changes that have their reasons; the least strained
rules, in the order of trust (one class of what is said; one class where two parts meet, or of what is underneath;
then a statement with a sound beyond a neighbour, of what is said and of what is underneath; then two places
joined); then plain words. Changes alike in several sounds are one rule: where their plain statements do not agree on a place,
one statement is looked for that is true of them all together, of what is said and of what is underneath, and of
two ways of stating an account the one with fewer rules (a change in a place) is kept. A rule may hold only where
the sound and the neighbour it names belong to different parts (a stop said farther back before a suffix's vowel
and not before its own stem's).

The answer is checked: every word, said from the underlying forms of its parts by the rules, comes back as given.
An account in which two rules undo each other is mended where that can be done (``hidden.mended``).
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import islice, permutations, product

from . import alphabet, hidden, parting
from .reasons import Lessons, _steps, lessons
from .surroundings import EDGE, MOST, SAME, Rule, _classes, _of, _rank, _rules, _wider, apart, heard
from .weighing import AGAIN, CLUSTERS, NEXT, ZERO, Place, _changed, _cluster, _holds, _places, _reasoned, _sort, _strain, _told, _weak, _where, _widened, _wordiness

TIERS = ("vowel", "liquid", "nasal", "sibilant")
"""The kinds of sound that may follow, or shun, the nearest of their kind before or after."""
_PLACES, _PARTS = frozenset(alphabet.PLACES), frozenset({"labial", "coronal", "dorsal", "laryngeal"})

MANY = 4096
"""So many choices of what the alternating sounds are underneath are weighed."""
SPLIT = 6
"""In so many parts at most may two alternating sounds each be the one underneath in some."""
KINDS = 12
"""With more alternations than so many (sets of sounds that alternate) no account is sought: no cutting of words
into parts that a person would propose leaves so many."""
SLACK = 2 * 2.0
"""A cutting of uncut words is reasoned over only if listing it costs at most this much more than the briefest."""
RULE = 2.0
"""What a place stated by a rule costs beside the sounds of the parts, where cuttings of uncut words are compared,
and what each step of a rule's strain costs: a contrived rule is longer to state than a plain one."""
MEND = 256
"""So many times at most is an account whose words do not come back tried again with one rule stated otherwise."""


def _beside(line: Sequence[str], at: int, part: Sequence[int] | None = None) -> Place:
    """The two sounds said on each side of a place in a line and all the sounds before and after it, places where
    nothing is said passed over. ``part`` numbers the part each place of the line belongs to."""
    left = [EDGE, EDGE, *(sound for sound in line[:at] if sound)]
    right = [*(sound for sound in line[at + 1:] if sound), EDGE, EDGE]
    sides = [next((part[k] for k in order if line[k]), part[at]) for order in (range(at - 1, -1, -1), range(at + 1, len(line)))] if part else []
    return left[-2], left[-1], right[0], right[1], tuple(reversed(left[2:])), tuple(right[:-2]), tuple(side != part[at] for side in sides) or (False, False)


def _between(line: Sequence[str], at: int, part: Sequence[int] | None = None) -> Place:
    """The place between the sounds of a line before ``at`` and those from it on, where nothing stands: one where
    two parts meet if the sounds on its two sides belong to different parts."""
    sides = [next((part[k] for k in order if line[k]), None) for order in (range(at - 1, -1, -1), range(at, len(line)))] if part else [None]
    meet = None not in sides and sides[0] != sides[1]
    return (*_beside([*line[:at], "?", *line[at:]], at)[:6], (meet, meet))


def _followed(rules: Sequence[Rule], sound: str, place: Place, low: Place) -> Rule | None:
    """The first of the rules by which a sound is said otherwise in a place: a rule of what is said by the place
    as said, a rule of what is underneath by the place ``low`` among the sounds underneath."""
    return next((rule for rule in rules if rule.elsewhere == sound and _holds(rule, low if rule.under else place)), None)


def worded(rule: Rule) -> str:
    """A rule in words, a sound dropped or put in said so."""
    if rule.there == ZERO:
        return f"/{rule.elsewhere}/ is dropped {rule.place()}"
    if rule.there == NEXT:
        return f"/{rule.elsewhere}/ is said as the next sound {rule.place()}"
    if rule.there == AGAIN:
        return f"the vowel before is said again {rule.place()}"
    return f"[{rule.there}] is put in {rule.place()}" if rule.elsewhere == ZERO else str(rule)


@dataclass(frozen=True)
class Underlying:
    """Each part as its sounds underneath, and the rules by which a sound underneath is said otherwise somewhere,
    dropped (said as nothing), said as the sound after it (``NEXT``), or put in where nothing is underneath. Of two
    rules that hold of one sound in one place the earlier is followed. ``cut`` has the words as they were cut into
    their parts, where they were given uncut."""

    parts: dict[str, tuple[str, ...]]
    rules: tuple[Rule, ...]
    cut: tuple[str, ...] = ()

    def underneath(self, names: Sequence[str]) -> str:
        """A word of these parts before any rule, a space between its sounds."""
        return " ".join(sound for name in names for sound in self.parts[name])

    def said(self, names: Sequence[str]) -> str:
        """A word of these parts as it is said: each sound underneath in the way the rules give between its
        neighbours as they are themselves said, and a sound put in wherever two sounds so said stand as its rule
        names. A rule of the sounds underneath goes by those, whatever becomes of them."""
        under = [sound for name in names for sound in self.parts[name]]
        part = [number for number, name in enumerate(names) for _ in self.parts[name]]
        now, put = list(under), {}

        def laid() -> tuple[list[str], list[int]]:
            """The line as it now stands, the sounds put in among it, and the part of each (none, for one put in)."""
            both = [pair for at, way in enumerate(now) for pair in (((put[at], -1), (way, part[at])) if at in put else ((way, part[at]),))]
            both += [(put[len(under)], -1)] if len(under) in put else []
            return [sound for sound, _ in both], [number for _, number in both]

        for _ in range(len(under) + 2):
            line, owner = laid()
            where = [at + sum(1 for before in put if before <= at) for at in range(len(under))]
            again = []
            for at, sound in enumerate(under):
                here = _beside(line, where[at], owner)
                rule = _followed(self.rules, sound, here, _beside(under, at, part))
                again.append(sound if rule is None or (rule.there == NEXT and here[2] == EDGE) else here[2] if rule.there == NEXT else rule.there)
            added = {}
            for at in range(len(under) + 1):
                if at == len(under) or again[at]:  # a place between two sounds that are said, or at an edge
                    rule = _followed(self.rules, ZERO, _between(again, at, part), _between(under, at, part))
                    if rule is not None:  # the sound the rule names, or the last vowel said before the place
                        added[at] = rule.there if rule.there != AGAIN else next((sound for sound in reversed(again[:at]) if sound and "vowel" in _of(sound)), ZERO)
            if again == now and added == put:
                break
            now, put = again, added
        return " ".join(sound for sound in laid()[0] if sound)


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


def underlying(words: Sequence[tuple[str, str]], known: Lessons | None = None) -> Underlying | None:
    """The underlying forms of the parts of these words and the rules that give the words as said, or nothing where
    no account stands or the words do not come back. Words given uncut are cut first: of the likeliest cuttings
    (``parting.parted``) the first whose alternations have an account."""
    known = lessons() if known is None else known
    if any(form.count("-") != gloss.count("-") for form, gloss in words):
        # Of the likeliest cuttings, the one that states the words most briefly: the sounds of each part underneath, and
        # the rules that say the rest, a strained rule costing more than a plain one.
        best: tuple[float, Underlying] | None = None
        cuttings = parting.ranked(words)
        for listed, cutting in cuttings:
            if listed > cuttings[0][0] + SLACK:  # so much longer to list that no account could make up for it
                break
            found = _account(cutting, known, MANY if best is None else MANY // 16)  # the likeliest cutting is reasoned over most fully
            if found is not None:
                cost = sum(map(len, found[1].parts.values())) + RULE * found[0]
                if best is None or cost < best[0]:
                    best = cost, replace(found[1], cut=tuple(form for form, _ in cutting))
        return None if best is None else best[1]
    found = _account(words, known)
    if found is None:
        return None
    given, out = cut(words), found[1]
    for mend in (hidden.mended, hidden.inside, hidden.listed):
        out = mend(out, given, _beside)
    return out


def _account(words: Sequence[tuple[str, str]], known: Lessons, many: int = MANY) -> tuple[int, Underlying] | None:
    """The account of words cut into their parts that weighs best and gives the words back, and how much its rules
    take to state: their places, and the strain of each. ``many`` choices of what the alternating sounds are
    underneath are weighed."""
    given = cut(words)
    said: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for parts, names in given:
        for part, name in zip(parts, names):
            said[name].add(part)
    frames = {name: _framed(ways) for name, ways in said.items()}
    lines = [[(name, within, sound) for part, name in zip(parts, names) for within, sound in enumerate(frames[name][part])] for parts, names in given]
    owners = [[number for number, (part, name) in enumerate(zip(parts, names)) for _ in frames[name][part]] for parts, names in given]
    around: dict[str, set[Place]] = defaultdict(set)
    places: dict[tuple[str, int], dict[str, set[Place]]] = defaultdict(lambda: defaultdict(set))
    for line, owner in zip(lines, owners):
        sounds = [sound for _, _, sound in line]
        for at, (name, within, sound) in enumerate(line):
            places[(name, within)][sound].add(_beside(sounds, at, owner))
            around[sound].add(_beside(sounds, at, owner))  # of nothing: where nothing is said in an alternating place
        heard_so, theirs = [sound for sound in sounds if sound], [number for sound, number in zip(sounds, owner) if sound]
        around[ZERO] |= {_between(heard_so, at, theirs) for at in range(len(heard_so) + 1)}  # between two sounds that stand together, and the edges
    kinds: dict[frozenset[str], list[tuple[str, int]]] = defaultdict(list)
    for place, sounds in places.items():
        if len(sounds) > 1:
            kinds[frozenset(sounds)].append(place)
    if len(kinds) > KINDS:
        return None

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
            for side in (1, 2) if mine and first else ():  # next to the very same sound, and nowhere else next to it
                if all(place[side] == first for place in mine) and not any(place[side] == first for place in other):
                    out.insert(0, Rule(first, second, *((frozenset({SAME}), None) if side == 1 else (None, frozenset({SAME})))))
            for shape in CLUSTERS if mine and not first and second else ():  # a vowel put in where two consonants would meet at an edge
                rule = Rule(first, second, *(None if term is None else frozenset({term}) for term in shape[1:3]),
                            **{slot: frozenset({term}) for slot, term in (("behind", shape[0]), ("beyond", shape[3])) if term is not None})
                if _cluster(rule) and all(_holds(rule, place) for place in mine) and not any(_holds(rule, place) for place in other):
                    out.insert(0, rule)
            if out and not first and second and all(next((sound for sound in place[4] if "vowel" in _of(sound)), EDGE) == second for place in mine):
                out.insert(0, replace(out[0], there=AGAIN))  # a vowel put in only after the same vowel: the vowel before, said again
            both = (_of(second) | _of(first)) - (_of(second) & _of(first)) - set(TIERS) if first and second else set()
            gained = sorted(both, key=lambda term: (term not in _of(second), _rank(frozenset({term})), term))  # what the sound gains, then what it loses
            for tier, onward in product((*TIERS, *gained), (False, True)) if mine and not out and first and second else ():
                if tier not in TIERS and tier not in _of(second) and wide(first, second, mine, other):
                    continue  # what the sound loses is told nearer by a sound beyond a neighbour
                if tier in _of(second) or tier in gained or tier in _of(first):  # of the kind before the change or after it
                    nearest = [{next((sound for sound in place[5 if onward else 4] if tier in _of(sound)), EDGE) for place in some} for some in (mine, other)]
                    if tier in TIERS:
                        out = [Rule(first, second, None, None, last=terms, tier=tier, onward=onward) for terms in _classes(*nearest)[0]]
                    elif EDGE not in nearest[0] and nearest[1] <= {EDGE}:  # of what the sound gains or loses, one stands earlier (or later) and nowhere else
                        out = [Rule(first, second, None, None, last=frozenset({tier}), tier=tier, onward=onward)]
                    if out:
                        break
            for side in (1, 0) if mine and not out else ():  # only where two parts meet: the sound and the neighbour named are of different parts
                if all(place[6][side] for place in mine):
                    terms, _ = _classes({place[1 + side] for place in mine}, {place[1 + side] for place in other if place[6][side]} | {EDGE})
                    out = [Rule(first, second, *((None, some) if side else (some, None)), joint=True) for some in terms]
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
    Seen = tuple[list[Rule], list[Rule], set[Place], set[Place], str | None]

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
                for second in sorted(kind - {first}):
                    mine, skip = met(kind, second), over if second != over else None
                    other = around[first] | set().union(*(met(more, third) for more in kinds if first in more for third in more - {first, second}
                                                          if more != kind or third != skip))
                    easy = plain(first, second, mine, other)
                    items[(kind, first, second)] = (easy, [] if easy else wide(first, second, mine, other), mine, other, skip)
                return items

            out.append(({place: first for place in where}, stated(None), None))
            like = {second for second in kind - {first, ZERO} if first and all(place[2] == second for place in met(kind, second))}
            if len(like) > 1:  # said in several ways each the same as the sound after: as the next sound, in one rule
                mine = set().union(*(met(kind, second) for second in like))
                rules = [Rule(first, NEXT, None, terms) for terms in _classes({place[2] for place in mine}, {place[2] for place in around[first]})[0]]
                if rules:
                    out.append(({place: first for place in where}, {**{item: seen for item, seen in out[-1][1].items() if item[2] not in like},
                                                                    **{(kind, first, second): (rules, [], met(kind, second), set(around[first]), None)
                                                                       for second in sorted(like)}}, None))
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
                    items[(kind, first, second)] = (easy, [] if easy else wide(first, second, mine, other), mine, other, None)
                if all(easy or more for easy, more, *_ in items.values()):
                    out.append((has, items, None))
        elif ZERO not in kind and len(where) > 1:  # each place as it is said in one surrounding where the places differ
            for side, sort in product((2, 1), ("edge", "vowel", "consonant")):
                shown = [{sound for sound, met_in in places[place].items() if any(_sort(at[side]) == sort for at in met_in)} for place in where]
                if all(len(sounds) == 1 for sounds in shown) and len(set(map(frozenset, shown))) > 1:
                    has = {place: next(iter(sounds)) for place, sounds in zip(where, shown)}
                    items = {}
                    for first, second in permutations(sorted(kind), 2):
                        mine = set().union(*(places[place].get(second, set()) for place in where if has[place] == first))
                        other = set().union(*(sounds.get(first, set()) for place, sounds in places.items() if has.get(place) in (None, first)))
                        easy = plain(first, second, mine, other) if mine else []
                        if mine:
                            items[(kind, first, second)] = (easy, [] if easy else wide(first, second, mine, other), mine, other, None)
                    if items and all(easy or more for easy, more, *_ in items.values()) and not any(has == had for had, *_ in out):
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
        for line, owner in zip(low, owners):
            under, part = [sound for *_, sound in line if sound], [number for (*_, sound), number in zip(line, owner) if sound]
            at, here, never = 0, set(), set()
            for name, within, sound, deep in line:
                if deep:
                    if deep == first and (sound != second or (name, within) in kinds[kind]) and not (sound == skip and (name, within) in kinds[kind]):
                        (mine if sound == second else other).add(_beside(under, at, part))
                    at += 1
                elif sound:  # put in before the sound underneath that comes next
                    mate = (name, within) in kinds[kind]  # another sound of this alternation put in here counts against the rule
                    (here if sound == second and mate else never if not mate or sound == skip else set()).add(at)
            if not first:
                mine |= {_between(under, at, part) for at in here}
                other |= {_between(under, at, part) for at in range(len(under) + 1) if at not in here | never}
        return mine, other

    change_of: dict[tuple[str, str], object] = {}

    def changed(item: Item, rule: Rule) -> object:
        """What a rule changes in an alternation: a rule is this in a place."""
        _, first, second = item
        if rule.there in (NEXT, AGAIN):
            return "next" if rule.there == NEXT else "again"
        if (first, second) not in change_of:
            steps = _steps(second, first) if first and second else frozenset()
            if len(steps) > 1:  # with another step, a move of place within one part of the mouth is no change of its own (d let through as a dental)
                steps = frozenset((lost, gained) for lost, gained in steps if not (
                    lost and gained and lost <= _PLACES and alphabet.broader(lost) & _PARTS == alphabet.broader(gained) & _PARTS))
            change_of[(first, second)] = "dropped" if not second else ("put in", second) if not first else steps
        return change_of[(first, second)]

    Account = tuple[tuple[int, ...], dict[Item, Rule], dict[tuple[str, int], str], dict[Item, list[Rule]], set[Item]]
    weighed: list[Account] = []
    for choice in islice(product(*(options(kind) for kind in kinds)), many):
        has = {place: sound for some, *_ in choice for place, sound in some.items()}
        given_of = {item: seen for _, items, _ in choice for item, seen in items.items()}
        wanted: dict[Item, list[Rule]] = {}
        spots: dict[Item, list[set[Place]]] = {}
        deep: dict[Item, tuple[set[Place], set[Place]]] = {}
        low = None

        def deeper(item: Item) -> tuple[set[Place], set[Place]]:
            """An alternation's places among the sounds underneath."""
            nonlocal low
            if item not in deep:
                low = beneath(has) if low is None else low
                deep[item] = below(low, item, given_of[item][4])
                spots[item][1] = deep[item][0]
            return deep[item]

        def under(rules: list[Rule]) -> list[Rule]:
            return [replace(rule, under=True) for rule in rules]

        for item, (easy, more, mine, _, _) in given_of.items():
            spots[item] = [mine, set()]
            # nothing plain in what is said: what is underneath, then the wider statements of each
            wanted[item] = easy or under(plain(item[1], item[2], *deeper(item))) or more or under(wide(item[1], item[2], *deeper(item)))
        alike: dict[object, list[Item]] = defaultdict(list)
        for item in wanted:
            alike[changed(item, Rule(item[1], item[2], None, None))].append(item)
        together: dict[Item, list[Rule]] = {}
        for group in alike.values():
            # Changes alike stated of one place where another sound of their class stands unchanged: the place true of the
            # class is the narrower one that sound is not in, and it is stated in the other's stead.
            if len(group) > 1 and all(item[1] for item in group) and not any(rule.under for item in group for rule in wanted[item]):
                first, second = group[0][1:]
                firsts = {item[1] for item in group}
                common = frozenset.intersection(*(_of(sound) for sound in firsts))
                beside = set().union(*(around[sound] for sound in list(around) if sound and sound not in firsts and common <= _of(sound)
                                       and (not second or _changed(sound, _steps(second, first)) not in (None, sound))))
                held = {rule.place() for item in group for rule in wanted[item] if any(_holds(rule, place) for place in beside)}
                if held and set.intersection(*({rule.place() for rule in wanted[item]} for item in group)):  # stated of one place till now
                    said_so = [set().union(*(given_of[item][at] for item in group)) for at in (2, 3)]
                    narrower = plain(first, second, said_so[0], said_so[1] | beside)
                    left = {item: [*(replace(rule, elsewhere=item[1], there=item[2]) for rule in narrower),
                                   *(rule for rule in wanted[item] if rule.place() not in held)] for item in group}
                    if all(left.values()):
                        wanted |= left
            # Changes alike that no one place among these states: one statement true of them all together, of what is said and
            # of what is underneath, is offered to each.
            if len(group) > 1 and not set.intersection(*({rule.place() for rule in wanted[item]} for item in group)):
                first, second = group[0][1:]
                said_so = [set().union(*(given_of[item][at] for item in group)) for at in (2, 3)]
                below_so = [set().union(*(deeper(item)[at] for item in group)) for at in (0, 1)]
                shared = [*(plain(first, second, *said_so) or wide(first, second, *said_so)),
                          *under(plain(first, second, *below_so) or wide(first, second, *below_so))]
                each = {item: under(plain(item[1], item[2], *deeper(item))) for item in group}  # or each by its own sounds underneath, in one place
                one = set.intersection(*({rule.place() for rule in rules} for rules in each.values()))
                together |= {item: [*(replace(rule, elsewhere=item[1], there=item[2]) for rule in shared),
                                    *(rule for rule in each[item] if rule.place() in one)] for item in group}
        if not all(wanted.values()):
            continue
        ahead = {item for *_, item in choice if item is not None}

        why: dict[tuple[Item, int], tuple[Rule, bool]] = {}
        worded_as: dict[int, tuple[Rule, str]] = {}  # by the rule itself, not its contents; the rule is held, so that no other takes its place

        def where(rule: Rule) -> str:
            if id(rule) not in worded_as:
                worded_as[id(rule)] = rule, rule.place()
            return worded_as[id(rule)][1]

        def reasoned(item: Item, rule: Rule) -> bool:
            if (item, id(rule)) not in why:
                why[(item, id(rule))] = rule, _reasoned(rule, spots[item][rule.under], known)
            return why[(item, id(rule))][1]

        def stated(offered: dict[Item, list[Rule]], by_change: bool) -> dict[Item, Rule]:
            """Rules chosen one at a time: the place (or the change in a place) that states the most of what is left, then
            the least strained, then the one with the most reasons."""
            serves: dict[tuple[str, object], dict[Item, Rule]] = {}
            for item, rules in offered.items():
                for rule in rules:
                    serves.setdefault((where(rule), changed(item, rule) if by_change else None), {}).setdefault(item, rule)
            taken: dict[Item, Rule] = {}
            while len(taken) < len(offered):
                def worth(pair: tuple[str, object]) -> tuple[int, ...]:
                    some = {item: rule for item, rule in serves[pair].items() if item not in taken}
                    if not some:
                        return (0,)
                    first = next(iter(some.values()))
                    reasons = sum(reasoned(item, one) for item, one in some.items())
                    return len(some), -_strain(first), reasons, *map(sum, zip(*map(_told, some.values()))), -_wordiness(first), -first.terms()

                best = max(sorted(serves, key=str), key=worth)
                taken |= {item: rule for item, rule in serves[best].items() if item not in taken}
            return taken

        for offered in [wanted, *([{item: list(dict.fromkeys([*rules, *together.get(item, [])])) for item, rules in wanted.items()}] if together else [])]:
            # of the two ways of stating it, the one with fewer rules, a rule being a change in a place
            taken = min((stated(offered, by_change) for by_change in (False, True)),
                        key=lambda some: len({(where(rule), changed(item, rule)) for item, rule in some.items()}))
            rules = list({(where(rule), changed(item, rule)): rule for item, rule in taken.items()}.values())
            reasons = sum(reasoned(item, rule) and not _weak(rule) for item, rule in taken.items())  # no reason makes a consonant fuller before a vowel
            weighed.append(((-sum({where(rule): _places(rule) for rule in rules}.values()), reasons, -sum(map(_strain, rules)), -sum(map(_weak, rules)), -sum(map(bool, has.values())), *map(sum, zip(*map(_told, taken.values()))),
                             -sum(map(_wordiness, taken.values())), -sum(rule.terms() for rule in taken.values()), -sum(map(len, has.values()))), taken, has, offered, ahead))  # last, the sounds underneath written most plainly

    def answered(stated: dict[Item, Rule], has: dict[tuple[str, int], str], ahead: set[Item]) -> Underlying | None:
        """The underlying forms and rules of an account, if every word given comes back from them."""
        taken = [rule for _, rule in sorted(stated.items(), key=lambda pair: (pair[0] not in ahead, -pair[1].terms()))]
        under = {name: list(max(frame.values(), key=lambda way: (len(way) - way.count(ZERO), way))) for name, frame in frames.items()}
        for (name, within), sound in has.items():
            under[name][within] = sound
        for name in frames:  # a place that never alternates has its one sound
            for within in range(len(under[name])):
                if len(places[(name, within)]) == 1:
                    under[name][within] = next(iter(places[(name, within)]))
        deep: dict[str, set[Place]] = defaultdict(set)
        for line, owner in zip(beneath(has), owners) if any(rule.under for rule in taken) else ():
            sounds, part = [sound for *_, sound in line if sound], [number for (*_, sound), number in zip(line, owner) if sound]
            for at, sound in enumerate(sounds):
                deep[sound].add(_beside(sounds, at, part))
        for rule in taken:  # a sound that stands only where a rule gives it, in a place of its part the rule looks out of
            if not rule.under and rule.also is None and ZERO not in (rule.elsewhere, rule.there) and rule.there != NEXT:
                back = rule.before is not None or rule.behind is not None or (rule.last is not None and not rule.onward)
                on = rule.after is not None or rule.beyond is not None or (rule.last is not None and rule.onward)
                if back == on:
                    continue
                near, far = (1, 0) if back else (2, 3)
                sorts = [{(_sort(place[near]), _sort(place[far])) for place in around[sound]} for sound in (rule.there, rule.elsewhere)]
                if not all(_holds(rule, place) for place in around[rule.there]) and sorts[0] & sorts[1]:
                    continue  # the two sounds stand in surroundings of one sort: the sound may be itself underneath
                reach = 2 if (rule.behind if back else rule.beyond) is not None else 1
                for name in frames:
                    for within in range(min(reach, len(under[name]))) if back else range(max(len(under[name]) - reach, 0), len(under[name])):
                        mine = places[(name, within)]
                        if under[name][within] == rule.there and len(mine) == 1 and all(_holds(rule, place) for place in mine[rule.there]):
                            under[name][within] = rule.elsewhere
        for rule in taken:  # a sound that stands only where a rule puts it in is not underneath at the edge of a part
            if not rule.elsewhere and rule.there and rule.there != AGAIN and not rule.under and rule.also is None and all(_holds(rule, place) for place in around[rule.there]):
                for name in frames:
                    for edge in {0, len(under[name]) - 1} if len(under[name]) > 1 else ():
                        if under[name][edge] == rule.there and len(places[(name, edge)]) == 1:
                            under[name][edge] = ZERO
        for rule in taken:  # a sound dropped where a rule looks out of a part: a part met only there has it, if nothing ever stands in its stead
            back, on = rule.before is not None or rule.behind is not None, rule.after is not None or rule.beyond is not None
            if rule.there != ZERO or not rule.elsewhere or rule.under or rule.also is not None or rule.last is not None or back == on:
                continue
            stands = {(_sort(place[1]), _sort(place[2])) for place in around[rule.elsewhere]}
            if not stands or stands & {(_sort(place[1]), _sort(place[2])) for place in around[ZERO]}:
                continue  # somewhere nothing stands where the sound does: a part may be without it
            for name in frames:
                edge = 0 if back else len(under[name]) - 1
                if not under[name] or not under[name][edge] or len(places[(name, edge)]) > 1 or not any(
                        _sort(place[2 if back else 1]) == _sort(under[name][edge]) for place in around[rule.elsewhere]):
                    continue
                met_in = []
                for parts, names in given:
                    said_so = [sound for part in parts for sound in part]
                    for number, mine in enumerate(names):
                        if mine == name:
                            at = sum(map(len, parts[:number])) + (0 if back else len(parts[number]))
                            left, right = [EDGE, EDGE, *said_so[:at]], [*said_so[at:], EDGE, EDGE]
                            met_in.append((left[-2], left[-1], right[0], right[1], tuple(reversed(said_so[:at])), tuple(said_so[at:]),
                                           (back and number > 0, on and number < len(names) - 1)))
                if met_in and all(_holds(rule, place) for place in met_in):
                    under[name].insert(0 if back else len(under[name]), rule.elsewhere)
        rules = list(dict.fromkeys([*taken, *_widened(taken, around, deep)]))
        answer = Underlying({name: tuple(sound for sound in sounds if sound) for name, sounds in under.items()}, tuple(rules))
        return answer if all(answer.said(names) == " ".join(sound for part in parts for sound in part) for parts, names in given) else None

    mended = 0
    for _, taken, has, offered, ahead in sorted(weighed, key=lambda item: item[0], reverse=True):  # the best account that gives the words back
        answer = answered(taken, has, ahead)
        for item, rule in ((item, rule) for item, rules in offered.items() for rule in rules) if answer is None and mended < MEND else ():
            if rule != taken[item]:  # one of its rules stated in another of its places may be what the words want
                mended += 1
                answer = answered({**taken, item: rule}, has, ahead)
                if answer is not None:
                    break
        if answer is not None:
            return sum({_where(rule): _places(rule) + _strain(rule) for rule in taken.values()}.values()), answer
    return None
