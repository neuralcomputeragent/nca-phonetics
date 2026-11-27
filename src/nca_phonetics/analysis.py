"""Which sounds of a language contrast and which are one phoneme said two ways, from its words in transcription.

Two sounds contrast where two words differ in them alone. Two sounds that are near each other by what the alphabet
says of them, never contrast, and never stand in the same surroundings may be one phoneme: then one of them is found
only where its neighbour is of some class the alphabet can name (before a close front vowel, after a nasal, between
vowels, at the end of a word), and the other everywhere else. The class is the smallest set of terms that every such
neighbour shares and no neighbour of the other sound has.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import comb

from . import alphabet

EDGE = "#"
NEAR = 1.5
"""Two sounds may be one phoneme when they are at most this far apart: one for a different voicing, manner, place,
height, backness or rounding (a half where the place is of the same part of the mouth, or the height or backness is
the next one), and three quarters for each mark said of one and not of the other."""
MOTIVES = {"postalveolar": "front", "palatal": "front", "alveolo-palatal": "front", "palatalized": "front", "nasalized": "nasal",
           "labialized": "rounded", "rounded": "labial", "velarized": "back", "pharyngealized": "back"}
"""What a sound may take from a neighbour of another kind: a consonant made further forward on the palate beside a
front vowel, a vowel nasalized beside a nasal, and so on. Beside these a sound takes on what is said of the neighbour
itself (a velar before a velar, a voiced sound after a voiced one, a continuant between continuants)."""
LEAST = 2
"""A sound is judged only when it was met at least this often."""
SURE = 20
"""Two sounds are joined only when keeping apart so cleanly would happen by chance less than once in this many times,
for each class that was tried: with ``n`` meetings of the confined sound among ``N`` of both, the ways of dealing
them out are ``N`` choose ``n``, and one of them is the clean one."""


@dataclass(frozen=True)
class Rule:
    """One phoneme said two ways: ``there`` where the sound before, the sound after, or both are of the classes given
    (the edge of a word is the class ``edge``), ``elsewhere`` in every other place."""

    elsewhere: str
    there: str
    before: frozenset[str] | None
    after: frozenset[str] | None

    def __str__(self) -> str:
        def named(terms: frozenset[str]) -> str:
            kind = "vowel" if terms & (frozenset(alphabet.HEIGHTS) | frozenset(alphabet.BACKNESSES) | {"vowel", "high", "low", "nonhigh", "nonlow"}) \
                else "consonant" if terms & (frozenset(alphabet.PLACES) | frozenset(alphabet.MANNERS) | {"consonant"}) else "sound"
            return " ".join([*sorted(terms - {"vowel", "consonant"}), kind])

        if self.before is not None and self.after is not None:
            place = f"between a {named(self.before)} and a {named(self.after)}"
        elif self.after is not None:
            place = "at the end of a word" if self.after == {"edge"} else f"before a {named(self.after)}"
        else:
            place = "at the beginning of a word" if self.before == {"edge"} else f"after a {named(self.before)}"
        return f"/{self.elsewhere}/ is [{self.there}] {place}"

    def holds(self, before: str, after: str) -> bool:
        """Whether the phoneme is said the second way between these two neighbours."""
        return all(wanted is None or wanted <= _of(neighbour) for wanted, neighbour in ((self.before, before), (self.after, after)))


@dataclass(frozen=True)
class Analysis:
    """The sounds met, a pair of words for every two sounds found to contrast, the rules, and the phonemes: each as the
    ways it is said, the one found elsewhere first."""

    sounds: tuple[str, ...]
    contrasts: dict[frozenset[str], tuple[str, str]]
    rules: tuple[Rule, ...]
    phonemes: tuple[tuple[str, ...], ...]


def _of(sound: str) -> frozenset[str]:
    """What is said of a neighbour, its broader classes among it."""
    if sound == EDGE:
        return frozenset({"edge"})
    terms = alphabet.described(sound)
    height = frozenset()
    if alphabet.is_vowel(terms):  # the chart's open front vowel patterns with the low vowels, so height is also said coarsely
        height = frozenset({"high" if terms & {"close", "near-close"} else "nonhigh", "low" if terms & {"open", "near-open"} else "nonlow"})
    voiced = frozenset({"voiced"}) if "sonorant" in alphabet.broader(terms) else frozenset()
    return terms | alphabet.broader(terms) | height | voiced


def apart(first: str, second: str) -> float:
    """How far apart two sounds are by what the alphabet says of them."""
    a, b = alphabet.described(first), alphabet.described(second)
    if alphabet.is_vowel(a) != alphabet.is_vowel(b):
        return 9.0
    total = 0.0
    for scale in ((alphabet.HEIGHTS, alphabet.BACKNESSES) if alphabet.is_vowel(a) else ()):
        mine, theirs = [k for k, term in enumerate(scale) if term in a], [k for k, term in enumerate(scale) if term in b]
        if mine != theirs:
            total += 0.5 if mine and theirs and abs(mine[0] - theirs[0]) == 1 else 1.0
    for kinds in (alphabet.ROUNDINGS, alphabet.VOICINGS, (*alphabet.MANNERS, "lateral")):
        total += float((a & frozenset(kinds)) != (b & frozenset(kinds)))
    places = frozenset(alphabet.PLACES)
    if (a & places) != (b & places):
        parts = frozenset({"labial", "coronal", "dorsal", "laryngeal"})
        total += 0.5 if alphabet.broader(a) & parts == alphabet.broader(b) & parts else 1.0
    scaled = frozenset(alphabet.HEIGHTS) | frozenset(alphabet.BACKNESSES) | frozenset(alphabet.ROUNDINGS) | frozenset(alphabet.VOICINGS) \
        | frozenset(alphabet.MANNERS) | places | {"lateral"}
    return total + 0.75 * len((a ^ b) - scaled)


def natural(rule: Rule, mine: set[tuple[str, str]]) -> bool:
    """Whether the confined sound has a reason to be as it is where it is: it stands at the edge of a word, or what it
    has and the other way of saying the phoneme lacks is said of its neighbours there, or follows from them."""
    if {"edge"} in (rule.before, rule.after):
        return True
    there, elsewhere = alphabet.described(rule.there), alphabet.described(rule.elsewhere)
    gained = set(there - elsewhere)
    gained |= {MOTIVES[term] for term in gained if term in MOTIVES}
    if elsewhere & {"plosive", "affricate"} and there & {"fricative", "approximant", "tap"}:
        gained.add("continuant")  # a stop let through where the sounds around it let the air through
    sides = [{a for a, _ in mine}] * (rule.before is not None) + [{b for _, b in mine}] * (rule.after is not None)
    return any(gained & frozenset.intersection(*(_of(sound) for sound in side)) for side in sides)


def heard(word: str) -> tuple[str, ...]:
    """A transcribed word as its sounds, each as the alphabet writes it; stress, tones and breaks are set aside."""
    return tuple(alphabet.symbol(token.terms) for token in alphabet.parsed(word) if token.kind == "sound")


def _class(mine: set[str], others: set[str]) -> tuple[frozenset[str] | None, int]:
    """The fewest terms said of every neighbour in ``mine`` and of no neighbour in ``others`` all at once, and how
    many classes were tried on the way."""
    common = frozenset.intersection(*(_of(sound) for sound in mine))
    theirs = [_of(sound) for sound in others]
    tried = 0
    for size in (1, 2, 3):
        each = [frozenset(terms) for terms in combinations(sorted(common), size)]
        tried += len(each)
        fitting = [terms for terms in each if not any(terms <= has for has in theirs)]
        if fitting:
            return min(fitting, key=lambda terms: (sum(term in alphabet.CLASSES or term == "edge" for term in terms) == 0, sorted(terms))), tried
    return None, tried


def _rule(there: str, elsewhere: str, mine: set[tuple[str, str]], other: set[tuple[str, str]]) -> tuple[Rule | None, int]:
    """How ``there`` is confined against ``elsewhere``, given the surroundings of each: by what follows, by what goes
    before, or by both; and how many classes were tried."""
    after, tried = _class({b for _, b in mine}, {b for _, b in other})
    if after is not None:
        return Rule(elsewhere, there, None, after), tried
    before, more = _class({a for a, _ in mine}, {a for a, _ in other})
    tried += more
    if before is not None:
        return Rule(elsewhere, there, before, None), tried
    left = frozenset.intersection(*(_of(a) for a, _ in mine))
    right = frozenset.intersection(*(_of(b) for _, b in mine))
    for a_terms in sorted(left, key=lambda term: (term not in alphabet.CLASSES, term)):
        for b_terms in sorted(right, key=lambda term: (term not in alphabet.CLASSES, term)):
            tried += 1
            if not any(a_terms in _of(a) and b_terms in _of(b) for a, b in other):
                return Rule(elsewhere, there, frozenset({a_terms}), frozenset({b_terms})), tried
    return None, tried


def analysed(words: Sequence[str]) -> Analysis:
    """The contrasts, the rules and the phonemes that a language's words show."""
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
    rules: list[Rule] = []
    home = {sound: sound for sound in sounds}

    def phoneme(sound: str) -> str:
        while home[sound] != sound:
            sound = home[sound]
        return sound

    members: dict[str, set[str]] = {sound: {sound} for sound in sounds}

    def places(root: str) -> set[tuple[str, str]]:
        return set().union(*(around[sound] for sound in members[root]))

    for _, a, b in near:
        if met[a] < LEAST or met[b] < LEAST or phoneme(a) == phoneme(b) or places(phoneme(a)) & places(phoneme(b)):
            continue
        if any(frozenset({x, y}) in contrasts for x in members[phoneme(a)] for y in members[phoneme(b)]):
            continue
        found = []
        for there, elsewhere in ((a, b), (b, a)):
            if home[there] != there or len(members[there]) > 1:
                continue  # a sound is the confined way of one phoneme only, and is not then the home of another
            rule, tried = _rule(there, elsewhere, around[there], places(phoneme(elsewhere)))
            rest = sum(met[sound] for sound in members[phoneme(elsewhere)])
            if rule is not None and comb(met[there] + rest, met[there]) >= SURE * tried and natural(rule, around[there]):
                found.append(rule)
        if not found:
            continue
        rule = min(found, key=lambda r: (len(around[r.there]) > len(around[r.elsewhere]), (r.before is not None) + (r.after is not None),
                                         len(r.before or ()) + len(r.after or ())))
        rules.append(rule)
        root = phoneme(rule.elsewhere)
        home[rule.there] = root
        members[root] |= members.pop(rule.there)
    phonemes = tuple((root, *sorted(members[root] - {root})) for root in sorted(members))
    return Analysis(tuple(sounds), contrasts, tuple(rules), phonemes)
