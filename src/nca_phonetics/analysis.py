"""Which sounds of a language contrast and which are one phoneme said two ways, from its words in transcription.

Two sounds contrast where two words differ in them alone. Two sounds that are near each other by what the alphabet
says of them, never contrast, and never stand in the same surroundings may be one phoneme: then one of them is found
only where its neighbour is of some class the alphabet can name (before a close front vowel, after a nasal, between
voiceless sounds, at the end of a word), and the other everywhere else.

Whether they are joined is a matter of evidence. Keeping apart so cleanly has a chance of one in the number of ways
the meetings of the two could have been dealt out; against it stand the classes that were tried, and how likely such
a change is before any word is seen. A change with a reason in its surroundings (a consonant made on the palate
before a front vowel, a vowel nasalized after a nasal, a stop let through between vowels) is likely beforehand and
is looked for in few places; one without a reason needs far more. Several pairs of sounds that change alike in the
same surroundings (``t``, ``s`` and ``z`` each said further back before ``i``) are one rule, and their evidence counts
together: that is how a short list of words settles what no pair in it could settle alone.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
from math import comb, prod

from . import alphabet

EDGE = "#"
NEAR = 1.5
"""Two sounds may be one phoneme when they are at most this far apart: one for a different voicing, manner, place,
or rounding (a half where the place is of the same part of the mouth, or one is a plosive and the other an affricate),
a half for each step of the chart between
two heights or two backnesses, and three quarters for each mark said of one and not of the other."""
MOTIVES: dict[str, tuple[str, ...]] = {
    "postalveolar": ("front",), "palatal": ("front",), "alveolo-palatal": ("front",), "palatalized": ("front",),
    "nasalized": ("nasal",), "labialized": ("rounded",), "rounded": ("labial",), "bilabial": ("rounded",),
    "velarized": ("nonfront",), "pharyngealized": ("nonfront",), "velarized or pharyngealized": ("nonfront",),
    "velar": ("nonfront",), "uvular": ("nonfront",), "affricate": ("high",), "fricative": ("high",),
    "close-mid": ("uvular",), "open-mid": ("uvular",), "long": ("voiced",)}
"""What a sound may take from a neighbour of another kind: a consonant made further forward on the palate beside a
front vowel, a vowel nasalized beside a nasal, a stop ending in friction or turned to it before a close vowel, a
fricative made at the lips before a rounded one, a close vowel lowered beside a uvular, a vowel long before a voiced
sound, and so on. Beside these a sound takes on what is said of the neighbour
itself (a velar before a velar, a voiced sound after a voiced one, a continuant between continuants), and loses
what the opposite neighbour would have given it (a dark ``l`` clear before a front vowel)."""
OPPOSITE = {"front": "nonfront", "nonfront": "front", "high": "nonhigh", "nonhigh": "high", "back": "nonback", "nonback": "back"}
AT_END = frozenset({"voiceless", "no audible release", "glottalized", "velarized", "velarized or pharyngealized"})
AT_START = frozenset({"aspirated"})
"""What a sound may gain for standing last or first in a word."""
SURE = 20.0
"""Sounds are joined when the odds for one phoneme are at least this: the ways their meetings could have been dealt
out, over the classes tried, and over ``PLAIN`` where the change has no reason."""
PLAIN = 100.0
"""How much less likely beforehand a change with no reason in its surroundings is than one with a reason."""
REASONED = 4
"""A change with a reason is looked for where the reason is: counted as this many classes tried when the class is one
term on one side."""
LONGER = 4
"""Each further term of the class, and a class that may stand on either side, counts as so many times the classes
tried."""
LEAST = 3
"""A pair is judged when the meetings could have been dealt out at least so many ways and its confined sound was met
at least twice. A pair that is not is joined only once the judged ones have settled the rule, and only beside one of
them that changes in exactly the same way (``ʃ`` to ``s`` beside ``ʒ`` to ``z``); it adds nothing to the odds."""
MOST = 8
"""So many classes on either side, and so many pairs of classes on both, are considered for one pair of sounds."""


@dataclass(frozen=True)
class Rule:
    """One phoneme said two ways: ``there`` where the sound before, the sound after, or both are of the classes given
    (the edge of a word is the class ``edge``), ``elsewhere`` in every other place. With ``either`` the two classes
    are one and the same, and it is enough that the sound before or the sound after is of it."""

    elsewhere: str
    there: str
    before: frozenset[str] | None
    after: frozenset[str] | None
    either: bool = False

    def __str__(self) -> str:
        def named(terms: frozenset[str]) -> str:
            kind = "vowel" if terms & (frozenset(alphabet.HEIGHTS) | frozenset(alphabet.BACKNESSES) | {"vowel", "high", "low", "nonhigh", "nonlow", "nonfront", "nonback", "oral"}) \
                else "consonant" if terms & (frozenset(alphabet.PLACES) | frozenset(alphabet.MANNERS) | {"consonant", "plain"}) else "sound"
            return " ".join([*sorted(terms - {"vowel", "consonant"}), kind])

        if self.either:
            place = f"next to a {named(self.after)}"
        elif self.before is not None and self.after is not None:
            place = f"between a {named(self.before)} and a {named(self.after)}"
        elif self.after is not None:
            place = "at the end of a word" if self.after == {"edge"} else f"before a {named(self.after)}"
        else:
            place = "at the beginning of a word" if self.before == {"edge"} else f"after a {named(self.before)}"
        return f"/{self.elsewhere}/ is [{self.there}] {place}"

    def holds(self, before: str, after: str) -> bool:
        """Whether the phoneme is said the second way between these two neighbours."""
        fits = [wanted is None or wanted <= _of(neighbour) for wanted, neighbour in ((self.before, before), (self.after, after))]
        return any(fits) if self.either else all(fits)


@dataclass(frozen=True)
class Analysis:
    """The sounds met, a pair of words for every two sounds found to contrast, the rules, and the phonemes: each as the
    ways it is said, the one found elsewhere first."""

    sounds: tuple[str, ...]
    contrasts: dict[frozenset[str], tuple[str, str]]
    rules: tuple[Rule, ...]
    phonemes: tuple[tuple[str, ...], ...]


@lru_cache(maxsize=None)
def _of(sound: str) -> frozenset[str]:
    """What is said of a neighbour, its broader classes among it. Height and backness are also said coarsely, a vowel
    that is not nasalized is oral, and a consonant with no second place is plain. The
    chart's open front unrounded vowel is the letter most languages use for their one open vowel, which is rarely
    front, so it is counted as neither front nor back."""
    if sound == EDGE:
        return frozenset({"edge"})
    terms = alphabet.described(sound)
    coarse: set[str] = set()
    if alphabet.is_vowel(terms):
        if terms >= {"open", "front", "unrounded"}:
            terms = terms - {"front"}
        front, back = bool(terms & {"front", "near-front"}), bool(terms & {"back", "near-back"})
        coarse = {"high" if terms & {"close", "near-close"} else "nonhigh", "low" if terms & {"open", "near-open"} else "nonlow",
                  *(["front"] if front else ["nonfront"]), *(["back"] if back else ["nonback"])}
        if "nasalized" not in terms:
            coarse.add("oral")
    elif not terms & {"palatalized", "velarized", "labialized", "pharyngealized", "velarized or pharyngealized"}:
        coarse.add("plain")  # a consonant with no second place of its own
    voiced = frozenset({"voiced"}) if "sonorant" in alphabet.broader(terms) else frozenset()
    return terms | alphabet.broader(terms) | coarse | voiced


_SCALED = (frozenset(alphabet.HEIGHTS) | frozenset(alphabet.BACKNESSES) | frozenset(alphabet.ROUNDINGS) | frozenset(alphabet.VOICINGS)
           | frozenset(alphabet.MANNERS) | frozenset(alphabet.PLACES) | {"lateral"})
_COARSE = frozenset({"high", "nonhigh", "low", "nonlow", "nonfront", "nonback", "oral", "plain"})


def apart(first: str, second: str) -> float:
    """How far apart two sounds are by what the alphabet says of them."""
    a, b = alphabet.described(first), alphabet.described(second)
    if alphabet.is_vowel(a) != alphabet.is_vowel(b):
        return 9.0
    total = 0.0
    for scale in ((alphabet.HEIGHTS, alphabet.BACKNESSES) if alphabet.is_vowel(a) else ()):
        mine, theirs = [k for k, term in enumerate(scale) if term in a], [k for k, term in enumerate(scale) if term in b]
        if mine != theirs:
            total += 0.5 * abs(mine[0] - theirs[0]) if mine and theirs else 1.0
    for kinds in (alphabet.ROUNDINGS, alphabet.VOICINGS):
        total += float((a & frozenset(kinds)) != (b & frozenset(kinds)))
    manners = frozenset({*alphabet.MANNERS, "lateral"})
    if (a & manners) != (b & manners):  # an affricate is a plosive let go slowly
        total += 0.5 if (a ^ b) & manners == {"plosive", "affricate"} else 1.0
    places = frozenset(alphabet.PLACES)
    if (a & places) != (b & places):
        parts = frozenset({"labial", "coronal", "dorsal", "laryngeal"})
        total += 0.5 if alphabet.broader(a) & parts == alphabet.broader(b) & parts else 1.0
    return total + 0.75 * len((a ^ b) - _SCALED)


def natural(rule: Rule, mine: set[tuple[str, str]]) -> bool:
    """Whether the confined sound has a reason to be as it is where it is: what it has and the other way of saying
    the phoneme lacks is said of its neighbours there, or follows from them; or it is what a sound gains for standing
    first or last in a word; or the two are liquids, or differ only by a mark, and the confined one is the way
    before a vowel."""
    there, elsewhere = alphabet.described(rule.there), alphabet.described(rule.elsewhere)
    gained = set(there - elsewhere)
    reasons = {reason for term in gained for reason in MOTIVES.get(term, ())}
    reasons |= {OPPOSITE[reason] for term in elsewhere - there for reason in MOTIVES.get(term, ()) if reason in OPPOSITE}
    if rule.either:
        beside = [_of(sound) for a, b in mine for sound in (a, b) if rule.after <= _of(sound)]
        return bool((gained | reasons) & frozenset.intersection(*beside)) if beside else False
    if rule.before is None and rule.after == {"edge"}:
        return bool(gained & AT_END)
    if rule.after is None and rule.before == {"edge"}:
        return bool(gained & AT_START)
    if rule.before is None and rule.after == {"vowel"}:
        liquids = all("liquid" in alphabet.broader(terms) for terms in (there, elsewhere))
        if liquids or not (there ^ elsewhere) & _SCALED:
            return True
    sides = [({a for a, _ in mine}, True)] * (rule.before is not None) + [({b for _, b in mine}, False)] * (rule.after is not None)
    said = [(frozenset.intersection(*(_of(sound) for sound in side)), before) for side, before in sides]
    parts = frozenset({"labial", "coronal", "dorsal", "laryngeal"})
    if "obstruent" in alphabet.broader(there):
        # A nasal or a liquid takes its neighbour's place. An obstruent keeps its own, and is made with another part
        # of the mouth only where that has a reason of its own.
        if alphabet.broader(there) & parts != alphabet.broader(elsewhere) & parts:
            moved = {reason for term in gained & frozenset(alphabet.PLACES) for reason in MOTIVES.get(term, ())}
            if not any(moved & terms for terms, _ in said):
                return False
        gained -= frozenset(alphabet.PLACES)
    gained |= reasons
    let_through = bool(elsewhere & {"plosive", "affricate", "trill"} and there & {"fricative", "approximant", "tap"})
    # A stop or a trill is let through after sounds that let the air through; what follows it is no reason.
    return any((gained | ({"continuant"} if let_through and before else set())) & terms for terms, before in said)


def heard(word: str) -> tuple[str, ...]:
    """A transcribed word as its sounds, each as the alphabet writes it; stress, tones and breaks are set aside."""
    return tuple(alphabet.symbol(token.terms) for token in alphabet.parsed(word) if token.kind == "sound")


def _rank(terms: frozenset[str]) -> tuple[int, list[str]]:
    """Classes are stated by the plainest words that fit: vowel, consonant and the edge first, then the broader
    classes, then the chart's own terms, and the coarse ones last."""
    return (sum(0 if term in ("edge", "vowel", "consonant") else 1 if term in alphabet.CLASSES else 3 if term in _COARSE else 2
                for term in terms), sorted(terms))


def _classes(mine: set[str], others: set[str]) -> tuple[list[frozenset[str]], int]:
    """Every class of the fewest terms said of each neighbour in ``mine`` and of no neighbour in ``others`` all at
    once, the plainest first, and how many classes were tried on the way."""
    common = frozenset.intersection(*(_of(sound) for sound in mine))
    theirs = [_of(sound) for sound in others]
    tried = 0
    for size in (1, 2, 3):
        each = [frozenset(terms) for terms in combinations(sorted(common), size)]
        tried += len(each)
        fitting = [terms for terms in each if not any(terms <= has for has in theirs)]
        if fitting:
            return sorted(fitting, key=_rank)[:MOST], tried
    return [], tried


Shape = tuple[frozenset[str] | None, frozenset[str] | None, bool]


def _rules(mine: set[tuple[str, str]], other: set[tuple[str, str]]) -> Iterator[tuple[Shape, int]]:
    """The ways one sound's surroundings can be told from another's: by what follows, by what goes before, by one
    class on either side, or by a class on each; each with how many classes had been tried when it was found."""
    after, tried = _classes({b for _, b in mine}, {b for _, b in other})
    for terms in after:
        yield (None, terms, False), tried
    before, more = _classes({a for a, _ in mine}, {a for a, _ in other})
    tried += more
    for terms in before:
        yield (terms, None, False), tried
    if not after and not before:
        beside = sorted(frozenset.intersection(*(_of(a) | _of(b) for a, b in mine)) - {"edge"}, key=lambda term: _rank(frozenset({term})))
        tried += len(beside)
        for term in [term for term in beside if not any(term in _of(a) | _of(b) for a, b in other)][:MOST]:
            yield (frozenset({term}), frozenset({term}), True), tried
    left = sorted(frozenset.intersection(*(_of(a) for a, _ in mine)), key=lambda term: _rank(frozenset({term})))
    right = sorted(frozenset.intersection(*(_of(b) for _, b in mine)), key=lambda term: _rank(frozenset({term})))
    found = 0
    for a_term in left:
        for b_term in right:
            tried += 1
            if found < MOST and not any(a_term in _of(a) and b_term in _of(b) for a, b in other):
                found += 1
                yield (frozenset({a_term}), frozenset({b_term}), False), tried


@dataclass(frozen=True)
class _Pair:
    """One sound that may be the confined way of a phoneme: its surroundings, the phoneme's, and the ways their
    meetings could have been dealt out."""

    there: str
    root: str
    mine: frozenset[tuple[str, str]]
    other: frozenset[tuple[str, str]]
    met: int
    ways: int

    def told(self, shape: Shape) -> bool:
        """Whether the classes hold everywhere the sound stands and nowhere the phoneme's other ways do."""
        rule = Rule(self.root, self.there, *shape)
        return all(rule.holds(a, b) for a, b in self.mine) and not any(rule.holds(a, b) for a, b in self.other)

    def steps(self) -> frozenset[tuple[frozenset[str], frozenset[str]]]:
        """The change as its steps: on each scale of the chart what is lost and what gained, and each mark gained or
        lost. Two pairs change alike when they share a step."""
        there, root = alphabet.described(self.there), alphabet.described(self.root)
        scales = [frozenset(scale) for scale in (alphabet.VOICINGS, alphabet.PLACES, (*alphabet.MANNERS, "lateral"), alphabet.HEIGHTS,
                                                 alphabet.BACKNESSES, alphabet.ROUNDINGS)]
        out = {(root & scale - there, there & scale - root) for scale in scales if (root ^ there) & scale}
        out |= {(frozenset(), frozenset({term})) for term in there - root - _SCALED} | {(frozenset({term}), frozenset()) for term in root - there - _SCALED}
        return frozenset(out)

    def change(self) -> tuple[frozenset[str], frozenset[str]]:
        """What the confined sound has that the phoneme's home way lacks, and what it lacks."""
        there, root = alphabet.described(self.there), alphabet.described(self.root)
        return there - root, root - there

    def judged(self) -> bool:
        return self.met >= 2 and self.ways >= LEAST

    def free(self) -> bool:
        """Whether the two may be one phoneme with no reason found: two vowels, two of the liquids, nasals and glides,
        or two sounds that differ by a mark or by the next place. An obstruent changes its manner, its voicing or
        the part of the mouth it is made with for a reason or not at all."""
        there, root = alphabet.described(self.there), alphabet.described(self.root)
        return apart(self.there, self.root) <= 0.75 or all("sonorant" in alphabet.broader(terms) for terms in (there, root))


def analysed(words: Sequence[str], asked: Sequence[Collection[str]] | None = None) -> Analysis:
    """The contrasts, the rules and the phonemes that a language's words show. With ``asked``, groups of sounds a
    question names, only those sounds are looked at and no odds are asked of them: two of a group are one phoneme
    when they never contrast, never share a place, and some class tells the surroundings of one from the other's."""
    spoken = sorted({heard(word) for word in words})
    around: dict[str, set[tuple[str, str]]] = defaultdict(set)
    met: dict[str, int] = defaultdict(int)
    frames: dict[tuple[int, tuple[str, ...]], list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    for word in spoken:
        padded = (EDGE, *word, EDGE)
        for at, sound in enumerate(word):
            around[sound].add((padded[at], padded[at + 2]))
            met[sound] += 1
            frames[(at, (*word[:at], *word[at + 1:]))].append((sound, word))
    contrasts: dict[frozenset[str], tuple[str, str]] = {}
    for same in frames.values():
        for (a, first), (b, second) in combinations(same, 2):
            if a != b:
                contrasts.setdefault(frozenset({a, b}), ("".join(first), "".join(second)))
    sounds = sorted(around)
    near = sorted((apart(a, b), a, b) for a, b in combinations(sounds, 2) if apart(a, b) <= NEAR)
    home = {sound: sound for sound in sounds}
    members: dict[str, set[str]] = {sound: {sound} for sound in sounds}
    stated: dict[str, Rule] = {}

    def places(root: str, but: str = "") -> set[tuple[str, str]]:
        return set().union(*(around[sound] for sound in members[root] if sound != but))

    while asked is not None:
        choice: tuple[tuple[float, bool, int, int], str, str, Shape] | None = None
        for group in asked:
            named = sorted({heard(sound)[0] for sound in group} & set(sounds))
            for there, other in permutations(named, 2):
                root = home[other]
                if home[there] != there or len(members[there]) > 1 or root == there or around[there] & places(root):
                    continue
                if any(frozenset({there, sound}) in contrasts for sound in members[root]):
                    continue
                step = alphabet.described(there) - alphabet.described(other), alphabet.described(other) - alphabet.described(there)
                for shape, _ in _rules(around[there], places(root)):
                    rule = Rule(root, there, *shape)
                    if any(rule.holds(*place) != (sound == b) for pair in contrasts for a, b in permutations(sorted(pair))
                           if (alphabet.described(b) - alphabet.described(a), alphabet.described(a) - alphabet.described(b)) == step
                           for sound in (a, b) for place in around[sound]):
                        continue  # two sounds that contrast differ in just this way, and do not keep to the rule
                    key = (-min(apart(there, sound) for sound in members[root]), natural(rule, around[there]), -10 * ((shape[0] is not None) + (shape[1] is not None) - shape[2]) - len(shape[0] or ())
                           - len(shape[1] or ()), -len(around[there]))
                    if choice is None or key > choice[0]:
                        choice = key, there, root, shape
        if choice is None:
            break
        _, there, root, shape = choice
        stated[there] = Rule(root, there, *shape)
        home[there] = root
        members[root] |= members.pop(there)
    while asked is None:
        pairs = []
        for _, a, b in near:
            if home[a] == home[b] or places(home[a]) & places(home[b]):
                continue
            if any(frozenset({x, y}) in contrasts for x in members[home[a]] for y in members[home[b]]):
                continue
            for there, other in ((a, b), (b, a)):
                if home[there] == there and len(members[there]) == 1:  # the confined way of one phoneme, not the home of another
                    rest = sum(met[sound] for sound in members[home[other]])
                    pairs.append(_Pair(there, home[other], frozenset(around[there]), frozenset(places(home[other])), met[there],
                                       comb(met[there] + rest, met[there])))
        def far(pair: _Pair) -> float:
            return min(apart(pair.there, sound) for sound in members[pair.root])

        best: tuple[tuple[bool, int, float, int, float], list[_Pair], Shape] | None = None
        for seed in pairs:
            if not seed.judged():
                continue
            for shape, tried in _rules(set(seed.mine), set(seed.other)):
                told = [pair for pair in pairs if pair is seed or pair.told(shape)]
                if any(pair.there == seed.there and far(pair) < far(seed) for pair in told):
                    continue  # the same rule makes this sound a way of saying a nearer phoneme
                nearest = {pair.there: min((far(other), -other.ways) for other in told if other.there == pair.there) for pair in told}
                told = [pair for pair in told if pair is seed or (far(pair), -pair.ways) == nearest[pair.there]]
                reasoned = natural(Rule(seed.root, seed.there, *shape), set(seed.mine))
                if not reasoned and not seed.free():
                    continue

                def fits(pair: _Pair) -> bool:
                    """Beside a change with a reason stand those with a reason; beside one without, those that change exactly so."""
                    if reasoned:
                        return natural(Rule(pair.root, pair.there, *shape), set(pair.mine))
                    return pair.free() and pair.change() == seed.change()

                def taken_in(group: list[_Pair], pair: _Pair) -> bool:
                    """A sound is confined once, a phoneme has one way in one place, and one that takes a sound in is not itself taken in."""
                    return all(pair.there not in (taken.there, taken.root) and pair.root not in (taken.there, taken.root) for taken in group)

                group = [seed]
                for pair in sorted((pair for pair in told if pair is not seed and pair.judged() and pair.steps() & seed.steps() and fits(pair)),
                                   key=lambda pair: (far(pair), -pair.ways)):
                    if taken_in(group, pair):
                        group.append(pair)
                changes, confined = {pair.change() for pair in group}, {pair.there for pair in group}
                kind = frozenset.intersection(*(_of(pair.root) for pair in group))  # what the rule's phonemes have in common
                holds = Rule("", "", *shape).holds
                if any(not holds(*place) for one, other in combinations(sounds, 2) for a, b in ((one, other), (other, one))
                       if b not in confined and kind <= _of(a)
                       and (alphabet.described(b) - alphabet.described(a), alphabet.described(a) - alphabet.described(b)) in changes
                       for place in around[b]):
                    continue  # two more sounds of their kind differ in just this way, and the second stands where the rule does not hold
                sides, terms = (shape[0] is not None) + (shape[1] is not None) - shape[2], len(shape[0] or ()) + len(shape[1] or ())
                odds = prod(pair.ways for pair in group) / ((REASONED * LONGER ** (terms - 1)) if reasoned else PLAIN * tried)
                if odds >= SURE:
                    for pair in told:  # the rule is settled: what is met too seldom to judge stands beside what changes exactly so
                        if not pair.judged() and fits(pair) and taken_in(group, pair) and any(taken.change() == pair.change() for taken in group):
                            group.append(pair)
                    key = (reasoned, len(group), -sum(map(far, group)) / len(group), -sides * 10 - terms, odds)
                    if best is None or key > best[0]:
                        best = key, group, shape
        if best is None:
            break
        for pair in best[1]:
            stated[pair.there] = Rule(pair.root, pair.there, *best[2])
            home[pair.there] = pair.root
            members[pair.root] |= members.pop(pair.there)
    for root in [root for root in members if len(members[root]) > 2]:
        # A phoneme said three ways or more: its home way is the one met in the most surroundings from which each of
        # the others can be told, and each of the others is told from all the rest.
        for first in sorted(members[root], key=lambda sound: (-len(around[sound]), sound)):
            again = {}
            for there in members[root] - {first}:
                rest = set().union(*(around[sound] for sound in members[root] if sound != there))
                found = next(_rules(around[there], rest), None)
                if found is None:
                    break
                again[there] = Rule(first, there, *found[0])
            else:
                for there in members[root]:
                    stated.pop(there, None)
                    home[there] = first
                stated.update(again)
                members[first] = members.pop(root)
                break
    rules = list(stated.values())
    phonemes = tuple((root, *sorted(members[root] - {root})) for root in sorted(members))
    return Analysis(tuple(sounds), contrasts, tuple(rules), phonemes)
