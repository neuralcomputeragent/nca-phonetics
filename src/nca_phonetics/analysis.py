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

A change has a reason by rules that hold whatever the change (each step of it is what is said of the neighbours
there), or because a solved problem has shown that step in such surroundings. The solved problems are a book the
package holds (``book``); ``taught`` reads the lessons off one key, and other lessons can be given in their place.
"""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from itertools import combinations, permutations
from math import comb, prod
from typing import NamedTuple

from . import alphabet

EDGE = "#"
NEAR = 1.5
"""Two sounds may be one phoneme when they are at most this far apart: one for a different voicing, manner, place,
or rounding (a half where the place is of the same part of the mouth, or one is a plosive and the other an affricate),
a half for each step of the chart between
two heights or two backnesses, and three quarters for each mark said of one and not of the other."""
AT_END = frozenset({"voiceless", "no audible release", "glottalized", "velarized", "velarized or pharyngealized", "long"})
AT_START = frozenset({"aspirated"})
"""What a sound may gain for standing last or first in a word."""
KIN = ((frozenset({"front", "near-front"}), frozenset({"palatal", "alveolo-palatal", "labial-palatal", "palatalized", "advanced"})),
       (frozenset({"back", "near-back"}), frozenset({"velar", "labial-velar", "uvular", "pharyngeal", "velarized", "pharyngealized",
                                                     "velarized or pharyngealized", "retracted"})),
       (frozenset({"rounded"}), frozenset({"bilabial", "labiodental", "labial-velar", "labial-palatal", "labialized"})))
"""A vowel's frontness, backness and rounding are the gestures of a consonant's palatal, velar and labial places:
what is said of a neighbour in a vowel's words is a reason for what a sound gains in a consonant's, and the other way."""
Step = tuple[frozenset[str], frozenset[str]]
Lesson = tuple[Step, str, frozenset[str]]
"""What one solved problem shows about a change: a step of it (what is lost and what gained on one scale of the chart,
or a mark), the side (``before``, ``after``, ``beside``), and a class of the neighbours on that side where the
changed sound stands."""
Lessons = dict[tuple[Step, str], tuple[frozenset[str], ...]]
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
            steps = abs(mine[0] - theirs[0]) if mine and theirs else 2
            if scale is alphabet.BACKNESSES and any(terms >= {"open", "front", "unrounded"} for terms in (a, b)):
                steps = min(steps, abs(2 - (theirs if a >= {"open", "front"} else mine)[0]))  # the letter for an open vowel that is rarely front
            total += 0.5 * steps
    for kinds in (alphabet.ROUNDINGS, alphabet.VOICINGS):  # a vowel of which no rounding is said differs from none by it
        total += float(bool(a & frozenset(kinds)) and bool(b & frozenset(kinds)) and (a & frozenset(kinds)) != (b & frozenset(kinds)))
    manners = frozenset({*alphabet.MANNERS, "lateral"})
    if (a & manners) != (b & manners):  # an affricate is a plosive let go slowly
        total += 0.5 if (a ^ b) & manners == {"plosive", "affricate"} else 1.0
    places = frozenset(alphabet.PLACES)
    if (a & places) != (b & places):
        parts = frozenset({"labial", "coronal", "dorsal", "laryngeal"})
        total += 0.5 if alphabet.broader(a) & parts == alphabet.broader(b) & parts else 1.0
    return total + 0.75 * len((a ^ b) - _SCALED)


@lru_cache(maxsize=None)
def _akin(sound: str) -> frozenset[str]:
    """What is said of a neighbour, and what its kin across vowels and consonants would be called."""
    terms = _of(sound)
    return terms.union(*(theirs for pair in KIN for mine, theirs in (pair, pair[::-1]) if terms & mine))


def _general(rule: Rule, mine: set[tuple[str, str]]) -> bool:
    """A reason by the rules that hold whatever the change: every step of it is what is said of the neighbours
    there or of their kin (a velar before a velar, a voiced sound after a voiced one, a palatal before a front
    vowel), a stop or a trill is let through after sounds that let the air through, a sound gains what sounds gain
    for standing first or last in a word, a sonorant is syllabic with no vowel beside it, and of two liquids, or two
    sounds that differ by a mark, one is the way before a vowel."""
    there, elsewhere = alphabet.described(rule.there), alphabet.described(rule.elsewhere)
    gained = set(there - elsewhere)
    if rule.either:
        beside = [_akin(sound) for a, b in mine for sound in (a, b) if rule.after <= _of(sound)]
        return bool(gained & frozenset.intersection(*beside)) if beside else False
    if rule.before is None and rule.after == {"edge"}:
        return bool(gained & AT_END)
    if rule.after is None and rule.before == {"edge"}:
        return bool(gained & AT_START)
    if rule.before is None and rule.after == {"vowel"}:
        liquids = all("liquid" in alphabet.broader(terms) for terms in (there, elsewhere))
        if liquids or not (there ^ elsewhere) & _SCALED:
            return True
    if gained == {"syllabic"} and not any("vowel" in _of(sound) for place in mine for sound in place):
        return True  # with no vowel beside it a sonorant is the peak of its own syllable
    sides = [({a for a, _ in mine}, True)] * (rule.before is not None) + [({b for _, b in mine}, False)] * (rule.after is not None)
    said = [(frozenset.intersection(*(_akin(sound) for sound in side)), before) for side, before in sides]
    parts = frozenset({"labial", "coronal", "dorsal", "laryngeal"})
    same_part = alphabet.broader(there) & parts == alphabet.broader(elsewhere) & parts
    if "obstruent" in alphabet.broader(there):
        # A nasal or a liquid takes its neighbour's place. An obstruent keeps its own: that it is made with another
        # part of the mouth is for a solved problem to show.
        if not same_part:
            return False
    # A stop or a trill is let through after sounds that let the air through; what follows it is no reason. A
    # lateral is closed in the middle as a stop is, so it is not a stop let through.
    let_through = bool(elsewhere & {"plosive", "affricate", "trill"} and there & {"fricative", "approximant", "tap"}) and "lateral" not in there
    manners = frozenset({*alphabet.MANNERS, "lateral"})
    steps = _steps(rule.there, rule.elsewhere)
    for _, won in steps:
        # Every step of the change wants its reason: a sound voiced after a vowel is not thereby made a lateral. A
        # move to the next place in the same part of the mouth rides with another step (the fricative of ``d`` is
        # dental, the affricate of ``t`` postalveolar).
        if len(steps) > 1 and won & frozenset(alphabet.PLACES) and same_part:
            continue
        if not any(((won & gained) | ({"continuant"} if let_through and before and won & manners else set())) & terms for terms, before in said):
            return False
    return True


def _met(rule: Rule, mine: set[tuple[str, str]], known: Lessons) -> bool:
    """A reason by what solved problems have shown: every step of the change was met in a solved problem, in
    surroundings of a class that these surroundings are of too."""
    steps = _steps(rule.there, rule.elsewhere)
    if rule.either:
        return all(any(frozenset({term}) in known.get((step, "beside"), ()) for term in rule.after or ()) for step in steps)
    common = {name: frozenset.intersection(*(_of(place[side]) for place in mine))
              for side, name, wanted in ((0, "before", rule.before), (1, "after", rule.after)) if wanted is not None}
    return all(any(terms <= has for name, has in common.items() for terms in known.get((step, name), ())) for step in steps)


def natural(rule: Rule, mine: set[tuple[str, str]], known: Lessons | None = None) -> bool:
    """Whether the confined sound has a reason to be as it is where it is: by the rules that hold whatever the change,
    or by what solved problems have shown (those of the package's own book when none are given)."""
    return _general(rule, mine) or _met(rule, mine, lessons() if known is None else known)


def _steps(there: str, root: str) -> frozenset[Step]:
    """A change as its steps: on each scale of the chart what is lost and what gained, and each mark gained or lost."""
    a, b = alphabet.described(there), alphabet.described(root)
    scales = [frozenset(scale) for scale in (alphabet.VOICINGS, alphabet.PLACES, (*alphabet.MANNERS, "lateral"), alphabet.HEIGHTS,
                                             alphabet.BACKNESSES, alphabet.ROUNDINGS)]
    out = {(b & scale - a, a & scale - b) for scale in scales if (b ^ a) & scale}
    out |= {(frozenset(), frozenset({term})) for term in a - b - _SCALED} | {(frozenset({term}), frozenset()) for term in b - a - _SCALED}
    return frozenset(out)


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

    def steps(self) -> frozenset[Step]:
        """The change as its steps: on each scale of the chart what is lost and what gained, and each mark gained or
        lost. Two pairs change alike when they share a step."""
        return _steps(self.there, self.root)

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


class Solved(NamedTuple):
    """A problem with its key: a language's words, the phonemes said more than one way, surroundings (the sound
    before, the sound after, ``#`` for the edge of a word) with the way the phoneme is said there, and the sounds
    the problem names where they are not just those of its key."""

    words: tuple[str, ...]
    phonemes: tuple[tuple[str, ...], ...]
    surroundings: tuple[tuple[str, str, str], ...]
    named: tuple[tuple[str, ...], ...]


@lru_cache
def book() -> dict[str, Solved]:
    """The solved problems the package learns its particular reasons from: short word lists of the kind a first
    course in phonology sets, rebuilt from memory of the usual ones, each with its key."""
    kept = json.loads(files(__package__).joinpath("problems.json").read_text(encoding="utf-8"))
    return {name: Solved(tuple(entry["words"].split()), *(tuple(tuple(item) for item in entry[part]) for part in ("phonemes", "surroundings")),
                         tuple(tuple(item) for item in entry.get("named", entry["phonemes"]))) for name, entry in kept.items()}


def _around(words: Iterable[str]) -> dict[str, set[tuple[str, str]]]:
    around: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for word in {heard(word) for word in words}:
        padded = (EDGE, *word, EDGE)
        for at, sound in enumerate(word):
            around[sound].add((padded[at], padded[at + 2]))
    return around


def taught(words: Iterable[str], phonemes: Iterable[Collection[str]]) -> set[Lesson]:
    """What a solved problem shows. For each sound its key joins to a phoneme: every step of its change from the way
    met in the most surroundings (of two met in as many, the one the key names first), with each smallest class that tells its neighbours on one side from those of the
    phoneme's other ways, each single term that does so on either side, or, where neither does, the two terms of a
    class on each side."""
    around = _around(words)
    out: set[Lesson] = set()
    for phoneme in phonemes:
        sounds = [sound for sound in dict.fromkeys(heard(sound)[0] for sound in phoneme) if sound in around]
        home = max(sounds, key=lambda sound: len(around[sound]), default="")
        for there in sounds:
            if there == home:
                continue
            mine, other = around[there], set().union(*(around[sound] for sound in sounds if sound != there))
            told: set[tuple[str, frozenset[str]]] = set()
            for side, name in ((0, "before"), (1, "after")):
                told |= {(name, terms) for terms in _classes({place[side] for place in mine}, {place[side] for place in other})[0]}
            beside = frozenset.intersection(*(_of(a) | _of(b) for a, b in mine)) - {"edge"}
            told |= {("beside", frozenset({term})) for term in beside if not any(term in _of(a) | _of(b) for a, b in other)}
            if not told:
                common = [frozenset.intersection(*(_of(place[side]) for place in mine)) for side in (0, 1)]
                told = {pair for first in common[0] for second in common[1] if not any(first in _of(a) and second in _of(b) for a, b in other)
                        for pair in (("before", frozenset({first})), ("after", frozenset({second})))}
            out |= {(step, name, terms) for step in _steps(there, home) for name, terms in told}
    return out


@lru_cache
def lessons(but: str | None = None) -> Lessons:
    """The lessons of the package's book gathered for looking up, those of the problem named ``but`` left out."""
    gathered: dict[tuple[Step, str], set[frozenset[str]]] = defaultdict(set)
    for name, solved in book().items():
        if name != but:
            for step, side, terms in taught(solved.words, solved.phonemes):
                gathered[(step, side)].add(terms)
    return {key: tuple(sorted(classes, key=sorted)) for key, classes in gathered.items()}


def analysed(words: Sequence[str], asked: Sequence[Collection[str]] | None = None, known: Lessons | None = None) -> Analysis:
    """The contrasts, the rules and the phonemes that a language's words show. With ``asked``, groups of sounds a
    question names, only those sounds are looked at and no odds are asked of them: two of a group are one phoneme
    when they never contrast, never share a place, and some class tells the surroundings of one from the other's.
    ``known`` are the lessons of solved problems by which a change may have its reason (the package's book when none
    are given)."""
    known = lessons() if known is None else known
    spoken = sorted({heard(word) for word in words})
    around: dict[str, set[tuple[str, str]]] = defaultdict(set)
    met: dict[str, int] = defaultdict(int)
    frames: dict[tuple[int, tuple[str, ...]], list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    wide: dict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
    for word in spoken:
        padded = (EDGE, EDGE, *word, EDGE, EDGE)
        for at, sound in enumerate(word):
            around[sound].add((padded[at + 1], padded[at + 3]))
            wide[sound].add((padded[at], padded[at + 1], padded[at + 3], padded[at + 4]))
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

    def owed(root: str, others: set[str]) -> set[tuple[str, str]]:
        """A phoneme's surroundings, a neighbour that is itself a confined way written as its phoneme wherever it is
        confined on account of this very sound: it would not be so beside any of ``others``. Two sounds cannot each be
        the reason for the other."""
        out = set()
        for sound in members[root]:
            for far_before, before, after, far_after in wide[sound]:
                if before in stated and not any(stated[before].holds(far_before, other) for other in others):
                    before = home[before]
                if after in stated and not any(stated[after].holds(other, far_after) for other in others):
                    after = home[after]
                out.add((before, after))
        return out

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
                    key = (-min(apart(there, sound) for sound in members[root]), natural(rule, around[there], known), -10 * ((shape[0] is not None) + (shape[1] is not None) - shape[2]) - len(shape[0] or ())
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
            if stated and owed(home[a], members[home[b]]) & owed(home[b], members[home[a]]):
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

                def order(pair: _Pair) -> tuple[float, bool, int]:
                    """Of the phonemes a sound may be a way of, the nearest; of those as near, one whose change has its reason here."""
                    return far(pair), not natural(Rule(pair.root, pair.there, *shape), set(pair.mine), known), -pair.ways

                nearest = {pair.there: min(order(other) for other in told if other.there == pair.there) for pair in told}
                told = [pair for pair in told if pair is seed or order(pair) == nearest[pair.there]]
                reasoned = natural(Rule(seed.root, seed.there, *shape), set(seed.mine), known)
                if not reasoned and not seed.free():
                    continue

                def fits(pair: _Pair) -> bool:
                    """Beside a change with a reason stand those with a reason; beside one without, those that change exactly so."""
                    if reasoned:
                        return natural(Rule(pair.root, pair.there, *shape), set(pair.mine), known)
                    return pair.free() and pair.change() == seed.change()

                def taken_in(group: list[_Pair], pair: _Pair) -> bool:
                    """A sound is confined once, a phoneme has one way in one place, and one that takes a sound in is not itself taken in."""
                    return all(pair.there not in (taken.there, taken.root) and pair.root not in (taken.there, taken.root) for taken in group)

                group = [seed]
                for pair in sorted((pair for pair in told if pair is not seed and pair.judged() and pair.steps() & seed.steps() and fits(pair)),
                                   key=lambda pair: (far(pair), -pair.ways)):
                    if taken_in(group, pair):
                        group.append(pair)
                changes, confined = {pair.change() for pair in group}, {pair.there for pair in group} | {pair.root for pair in group}
                kind = frozenset.intersection(*(_of(pair.root) for pair in group))  # what the rule's phonemes have in common
                holds = Rule("", "", *shape).holds
                if any(not holds(*place) for one, other in combinations(sounds, 2) for a, b in ((one, other), (other, one))
                       if b not in confined and a not in confined and kind <= _of(a)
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
