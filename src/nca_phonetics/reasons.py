"""Whether a change has a reason in its surroundings: by rules that hold whatever the change, or because a solved
problem has shown that step of it in such surroundings. The solved problems are a book the package holds."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Collection, Iterable
from functools import lru_cache
from importlib.resources import files
from typing import NamedTuple

from . import alphabet
from .surroundings import _SCALED, EDGE, Rule, Wide, _classes, _of, heard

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


@lru_cache(maxsize=None)
def _akin(sound: str) -> frozenset[str]:
    """What is said of a neighbour, and what its kin across vowels and consonants would be called."""
    terms = _of(sound)
    return terms.union(*(theirs for pair in KIN for mine, theirs in (pair, pair[::-1]) if terms & mine))


def _general(rule: Rule, mine: set[tuple[str, str]], placed: bool = True) -> bool:
    """A reason by the rules that hold whatever the change: every step of it is what is said of the neighbours
    there or of their kin (a velar before a velar, a voiced sound after a voiced one, a palatal before a front
    vowel), a stop or a trill is let through after sounds that let the air through, a sound gains what sounds gain
    for standing first or last in a word, a sonorant is syllabic with no vowel beside it, and of two liquids, or two
    sounds that differ by a mark, one is the way before a vowel. That last is a reason for two sounds to be one
    phoneme and none for either to be the one it is written with: without ``placed`` it is left out."""
    there, elsewhere = alphabet.described(rule.there), alphabet.described(rule.elsewhere)
    gained = set(there - elsewhere)
    if rule.either:
        beside = [_akin(sound) for a, b in mine for sound in (a, b) if rule.after <= _of(sound)]
        return bool(gained & frozenset.intersection(*beside)) if beside else False
    if rule.before is None and rule.after == {"edge"}:
        return bool(gained & AT_END)
    if rule.after is None and rule.before == {"edge"}:
        return bool(gained & AT_START)
    if placed and rule.before is None and rule.after == {"vowel"}:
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
        # Next to a class is before it or after it: what a solved problem has shown on one side of such neighbours
        # is a reason beside them.
        beside = [_of(sound) for place in mine for sound in place if rule.after <= _of(sound)]
        common = frozenset.intersection(*beside) if beside else frozenset()
        return all(any(terms <= common for name in ("beside", "before", "after") for terms in known.get((step, name), ())) for step in steps)
    common = {name: frozenset.intersection(*(_of(place[side]) for place in mine))
              for side, name, wanted in ((0, "before", rule.before), (1, "after", rule.after)) if wanted is not None}
    return all(any(terms <= has for name, has in common.items() for terms in known.get((step, name), ())) for step in steps)


def natural(rule: Rule, mine: set[tuple[str, str]], known: Lessons | None = None) -> bool:
    """Whether the confined sound has a reason to be as it is where it is: by the rules that hold whatever the change,
    or by what solved problems have shown (those of the package's own book when none are given)."""
    return _general(rule, mine) or _met(rule, mine, lessons() if known is None else known)


def written_as_confined(rule: Rule, back: Rule, mine: set[tuple[str, str]]) -> bool:
    """Whether a phoneme said two ways is written with the sound ``rule`` confines, where the other sound's place
    can be stated as well (``back``) and so the surroundings do not decide. The sound written with fewer marks is the
    phoneme, a mark being what a sound gains in its place. Of two written as plainly, one confined to before a vowel
    is the phoneme, since a consonant is said in full before a vowel and weakens where none follows, unless it differs
    from the other only by what the vowels after it are. ``mine`` are the surroundings of the confined sound."""
    marks = [sum(char in alphabet.MARKS for char in alphabet.plain(sound)) for sound in (rule.there, rule.elsewhere)]
    if marks[0] != marks[1]:
        return marks[0] < marks[1]

    def before_a_vowel(stated: Rule) -> bool:
        return stated.before is None and stated.after == {"vowel"} and not stated.either

    return before_a_vowel(rule) and not before_a_vowel(back) and not _general(rule, mine, placed=False)


def stated_by_reason(rule: Rule) -> int:
    """How many terms of a rule's classes are what the confined sound gains, or kin to it: of two rules that fit the
    words as well, the one that names the reason says more (labialized before a rounded vowel, not before a back
    one where every rounded vowel met is back)."""
    gained = alphabet.described(rule.there) - alphabet.described(rule.elsewhere)
    reason = gained.union(*(theirs for pair in KIN for mine, theirs in (pair, pair[::-1]) if gained & mine))
    return sum(len(wanted & reason) for part in (rule, rule.also) if part is not None
               for wanted in (part.before, part.after, part.behind, part.beyond, part.last) if wanted is not None)


def natural_wider(rule: Rule, mine: set[Wide], known: Lessons | None = None) -> bool:
    """Whether a rule beyond the neighbours, or of two places, has its reason. Each of its places must have one: a
    place the neighbours state by ``natural``; a place stated by a sound beyond a neighbour when the confined
    sound is a vowel, every such farther sound is a vowel, and a height, a backness or a rounding that the
    confined sound gains is said of them all (a vowel taking after the next vowel across a consonant)."""
    of_vowels = frozenset({*alphabet.HEIGHTS, *alphabet.BACKNESSES, *alphabet.ROUNDINGS})
    gained = (_of(rule.there) - _of(rule.elsewhere)) & of_vowels
    for part in (rule, rule.also):
        if part is None:
            continue
        alone = Rule(rule.elsewhere, rule.there, part.before, part.after, part.either, part.behind, part.beyond)
        here = {place for place in mine if alone.holds(place[1], place[2], place[0], place[3])}
        if not here:
            return False
        if part.behind is None and part.beyond is None:
            if not natural(alone, {(place[1], place[2]) for place in here}, known):
                return False
            continue
        far = [_of(place[at]) for place in here for at, wanted in ((0, part.behind), (3, part.beyond)) if wanted is not None]
        if not all("vowel" in terms for terms in far) or not gained & frozenset.intersection(*far):
            return False
    return True


def _steps(there: str, root: str) -> frozenset[Step]:
    """A change as its steps: on each scale of the chart what is lost and what gained, and each mark gained or lost."""
    a, b = alphabet.described(there), alphabet.described(root)
    scales = [frozenset(scale) for scale in (alphabet.VOICINGS, alphabet.PLACES, (*alphabet.MANNERS, "lateral"), alphabet.HEIGHTS,
                                             alphabet.BACKNESSES, alphabet.ROUNDINGS)]
    out = {(b & scale - a, a & scale - b) for scale in scales if (b ^ a) & scale}
    out |= {(frozenset(), frozenset({term})) for term in a - b - _SCALED} | {(frozenset({term}), frozenset()) for term in b - a - _SCALED}
    return frozenset(out)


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
