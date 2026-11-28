"""Sounds as the alphabet describes them, the classes their neighbours fall into, and rules over surroundings: where
one phoneme is said a second way, by the sounds beside it, the sounds beyond those, or two such places."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

from . import alphabet

EDGE = "#"
NEAR = 1.5
"""Two sounds may be one phoneme when they are at most this far apart: one for a different voicing, manner, place,
or rounding (a half where the place is of the same part of the mouth, where one is a plosive and the other an
affricate, or one a fricative and the other an approximant),
a half for each step of the chart between
two heights or two backnesses, and three quarters for each mark said of one and not of the other."""
KIN = ((frozenset({"front", "near-front"}), frozenset({"palatal", "alveolo-palatal", "labial-palatal", "palatalized", "advanced"})),
       (frozenset({"back", "near-back"}), frozenset({"velar", "labial-velar", "uvular", "pharyngeal", "velarized", "pharyngealized",
                                                     "velarized or pharyngealized", "retracted"})),
       (frozenset({"rounded"}), frozenset({"bilabial", "labiodental", "labial-velar", "labial-palatal", "labialized"})),
       (frozenset({"nasalized"}), frozenset({"nasal"})))
"""A vowel's frontness, backness and rounding are the gestures of a consonant's palatal, velar and labial places, and
its nasality that of a nasal consonant: what is said of a neighbour in a vowel's words is a reason for what a sound
gains in a consonant's, and the other way."""
MOST = 8
"""So many classes on either side, and so many pairs of classes on both, are considered for one pair of sounds."""

SAME = "the same"
"""The class of a neighbour that is the very sound a rule is of: a sound dropped after the same sound."""


@dataclass(frozen=True)
class Rule:
    """One phoneme said two ways: ``there`` where the sound before, the sound after, or both are of the classes given
    (the edge of a word is the class ``edge``), ``elsewhere`` in every other place. With ``either`` the two classes
    are one and the same, and it is enough that the sound before or the sound after is of it. ``behind`` and
    ``beyond`` are classes of the sound before the one before and of the sound after the one after, ``also`` is a
    second place where the phoneme is said the same way, and ``last`` is a class of the last sound before that is of
    the kind ``tier`` names (the vowel before, the liquid before), whatever stands between; with ``onward`` it is the
    next such sound after. With ``under`` the surroundings are the sounds of the word before any rule, where words
    have such a line underneath. With ``joint`` the neighbour the rule names belongs to another part of the word
    than the sound, where words are given in their parts. The class ``SAME`` alone is of a neighbour that is the
    phoneme's own sound."""

    elsewhere: str
    there: str
    before: frozenset[str] | None
    after: frozenset[str] | None
    either: bool = False
    behind: frozenset[str] | None = None
    beyond: frozenset[str] | None = None
    also: Rule | None = None
    last: frozenset[str] | None = None
    tier: str = "vowel"
    onward: bool = False
    under: bool = False
    joint: bool = False

    def __str__(self) -> str:
        return f"/{self.elsewhere}/ is [{self.there}] {self.place()}"

    def place(self) -> str:
        """Where the phoneme is said the second way, in words."""
        def named(terms: frozenset[str]) -> str:
            kind = "vowel" if terms & (frozenset(alphabet.HEIGHTS) | frozenset(alphabet.BACKNESSES) | frozenset(alphabet.ROUNDINGS)
                                       | {"vowel", "high", "low", "nonhigh", "nonlow", "nonfront", "nonback", "oral", "tense", "lax"}) \
                else "consonant" if terms & (frozenset(alphabet.PLACES) | frozenset(alphabet.MANNERS) | {"consonant", "plain", "nonnasal"}) else "sound"
            if terms == {SAME}:
                return "the same sound"
            words = " ".join([*sorted(terms - {"vowel", "consonant"}), kind])
            return f"an {words}" if words[0] in "aeiou" else f"a {words}"

        if self.either:
            place = f"next to {named(self.after)}"
        elif self.before is not None and self.after == {"edge"}:
            place = f"after {named(self.before)} at the end of a word"
        elif self.after is not None and self.before == {"edge"}:
            place = f"before {named(self.after)} at the beginning of a word"
        elif self.before is not None and self.after is not None:
            place = f"between two {named(self.before).split(' ', 1)[1]}s" if self.before == self.after and len(self.before) > 1 \
                else f"between {named(self.before)} and {named(self.after)}"
        elif self.after is not None:
            place = "at the end of a word" if self.after == {"edge"} else f"before {named(self.after)}"
        elif self.before is not None:
            place = "at the beginning of a word" if self.before == {"edge"} else f"after {named(self.before)}"
        else:
            place = ""
        if self.beyond is not None:
            place += (" where " if place else "where ") + ("the sound after ends the word" if self.beyond == {"edge"} else f"{named(self.beyond)} follows the sound after")
        if self.behind is not None:
            place += (" where " if place else "where ") + ("the sound before begins the word" if self.behind == {"edge"} else f"{named(self.behind)} stands before the sound before")
        if self.last is not None:
            place += (" where " if place else "where ") + (
                f"{named(self.last)} stands {'later' if self.onward else 'earlier'} in the word" if self.last == {self.tier}
                else f"the {self.tier} {'after' if self.onward else 'before'} is {named(self.last)}")
        place = place if self.also is None else f"{place}, or {self.also.place()}"
        place = f"{place}, where two parts meet" if self.joint else place
        return f"{place}, by the sounds underneath" if self.under else place

    def terms(self) -> int:
        """How much the rule says of its place: the terms of its classes, those of a second place among them."""
        mine = sum(len(wanted) for wanted in (self.before, self.after, self.behind, self.beyond, self.last) if wanted is not None)
        return mine + (self.also.terms() if self.also is not None else 0)

    def holds(self, before: str, after: str, behind: str | None = None, beyond: str | None = None,
              last: str | Sequence[str] | None = None, coming: Sequence[str] | None = None,
              joint: tuple[bool, bool] | None = None) -> bool:
        """Whether the phoneme is said the second way between these two neighbours. The sounds beyond them and the
        last sound of the rule's kind before count where the rule names them and they are given; one not given is
        taken to fit. ``last`` is that sound, or the sounds before the place, the nearest first, for the rule to
        find it among (the edge of the word where there is none); ``coming`` is the sounds after the place, the
        nearest first, for a rule of the next sound of its kind. ``joint`` says whether the sound before and the
        sound after belong to another part of the word than this one."""
        if self.onward:
            last = coming
        if self.last is not None and last is not None and not isinstance(last, str):
            last = next((sound for sound in last if self.tier in _of(sound)), EDGE)
        fits = [wanted is None or (neighbour == self.elsewhere if wanted == {SAME} else wanted <= _of(neighbour))
                for wanted, neighbour in ((self.before, before), (self.after, after))]
        far = all(wanted is None or neighbour is None or wanted <= _of(neighbour)
                  for wanted, neighbour in ((self.behind, behind), (self.beyond, beyond), (self.last, last)))
        met = not self.joint or joint is None or ((self.before is None or joint[0]) and (self.after is None or joint[1]))
        return ((any(fits) if self.either else all(fits)) and far and met) or (self.also is not None and self.also.holds(before, after, behind, beyond))


@lru_cache(maxsize=None)
def _of(sound: str) -> frozenset[str]:
    """What is said of a neighbour, its broader classes among it. Height and backness are also said coarsely, a vowel
    that is not nasalized is oral, a close or close-mid vowel is tense and a near-close or open-mid one lax (the two
    sets a language with tongue-root harmony keeps apart), and a consonant with no second place is plain. The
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
        coarse |= {"tense"} if terms & {"close", "close-mid"} else {"lax"} if terms & {"near-close", "open-mid"} else set()
    else:
        if not terms & {"palatalized", "velarized", "labialized", "pharyngealized", "velarized or pharyngealized"}:
            coarse.add("plain")  # a consonant with no second place of its own
        if not terms & {"nasal", "prenasalized", "nasalized"}:
            coarse.add("nonnasal")  # no air through the nose: the voiced consonants that are no nasals are a class
    voiced = frozenset({"voiced"}) if "sonorant" in alphabet.broader(terms) else frozenset()
    return terms | alphabet.broader(terms) | coarse | voiced


_SCALED = (frozenset(alphabet.HEIGHTS) | frozenset(alphabet.BACKNESSES) | frozenset(alphabet.ROUNDINGS) | frozenset(alphabet.VOICINGS)
           | frozenset(alphabet.MANNERS) | frozenset(alphabet.PLACES) | {"lateral"})
_COARSE = frozenset({"high", "nonhigh", "low", "nonlow", "nonfront", "nonback", "oral", "plain", "tense", "lax", "nonnasal"})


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
    if (a & manners) != (b & manners):  # an affricate is a plosive let go slowly, an approximant a fricative made wider
        total += 0.5 if (a ^ b) & manners in ({"plosive", "affricate"}, {"fricative", "approximant"}) else 1.0
    places = frozenset(alphabet.PLACES)
    if (a & places) != (b & places):
        parts = frozenset({"labial", "coronal", "dorsal", "laryngeal"})
        total += 0.5 if alphabet.broader(a) & parts == alphabet.broader(b) & parts else 1.0
    return total + 0.75 * len((a ^ b) - _SCALED)


def heard(word: str) -> tuple[str, ...]:
    """A transcribed word as its sounds, each as the alphabet writes it; stress, tones and breaks are set aside."""
    return tuple(alphabet.symbol(token.terms) for token in alphabet.parsed(word) if token.kind == "sound")


def _rank(terms: frozenset[str]) -> tuple[int, list[str]]:
    """Classes are stated by the plainest words that fit: vowel, consonant and the edge first, then the broader
    classes, then the chart's own terms, and the coarse ones last."""
    return (sum(0 if term in ("edge", "vowel", "consonant") else 1 if term in alphabet.CLASSES else 4 if term == "nonnasal" else 3 if term in _COARSE else 2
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


def _rules(mine: set[tuple[str, str]], other: set[tuple[str, str]], twice: bool = False) -> Iterator[tuple[Shape, int]]:
    """The ways one sound's surroundings can be told from another's: by what follows, by what goes before, by one
    class on either side, or by a class on each; each with how many classes had been tried when it was found. With
    ``twice``, where none of these does, by one class of two terms said of both neighbours."""
    after, tried = _classes({b for _, b in mine}, {b for _, b in other})
    for terms in after:
        yield (None, terms, False), tried
    before, more = _classes({a for a, _ in mine}, {a for a, _ in other})
    tried += more
    for terms in before:
        yield (terms, None, False), tried
    found = len(after) + len(before)
    if not after and not before:
        beside = sorted(frozenset.intersection(*(_of(a) | _of(b) for a, b in mine)) - {"edge"}, key=lambda term: (_rank(frozenset({term})), term))
        tried += len(beside)
        one = [term for term in beside if not any(term in _of(a) | _of(b) for a, b in other)][:MOST]
        for term in one:
            found += 1
            yield (frozenset({term}), frozenset({term}), True), tried
        if not one:  # no one term on either side: a class of two terms said of one and the same neighbour
            def beside_all(terms: frozenset[str], places: set[tuple[str, str]]) -> list[bool]:
                return [terms <= _of(a) or terms <= _of(b) for a, b in places]

            two = [terms for terms in map(frozenset, combinations(beside, 2)) if all(beside_all(terms, mine))]
            tried += len(two)
            for terms in sorted((terms for terms in two if not any(beside_all(terms, other))), key=_rank)[:MOST]:
                found += 1
                yield (terms, terms, True), tried
    left = sorted(frozenset.intersection(*(_of(a) for a, _ in mine)), key=lambda term: (_rank(frozenset({term})), term))
    right = sorted(frozenset.intersection(*(_of(b) for _, b in mine)), key=lambda term: (_rank(frozenset({term})), term))
    each = 0
    for a_term in left:
        for b_term in right:
            tried += 1
            if each < MOST and not any(a_term in _of(a) and b_term in _of(b) for a, b in other):
                each += 1
                yield (frozenset({a_term}), frozenset({b_term}), False), tried
    if twice and not found and not each:
        pairs = sorted((terms for terms in map(frozenset, combinations([term for term in left if term in right], 2))
                        if not any(terms <= _of(a) and terms <= _of(b) for a, b in other)), key=_rank)
        for terms in pairs[:MOST]:
            yield (terms, terms, False), tried + len(pairs)


Wide = tuple[str, str, str, str]
"""A place with the sounds beyond its neighbours: the sound before the one before, the one before, the one after, the
one after that."""


def _far(root: str, there: str, mine: set[Wide], other: set[Wide], both: bool = False) -> Rule | None:
    """A rule that tells ``mine`` from ``other`` by one term of a sound beyond a neighbour, alone or with one term of
    a neighbour: the plainest found, the sound after before the sound before. With ``both``, where none does, by one
    term of each neighbour and one of a sound beyond. Either sound may be nothing (a sound dropped or put in)."""
    # A term the sound itself gains is the likelier reason, and is tried first.
    gained = alphabet.described(there) - alphabet.described(root) if root and there else frozenset()
    gained = gained.union(*(theirs for pair in KIN for mine, theirs in (pair, pair[::-1]) if gained & mine))  # or kin to what it gains
    lost = alphabet.described(root) - alphabet.described(there) if root and there else frozenset()  # then what it loses: a sound made unlike another
    common = [sorted(frozenset.intersection(*(_of(place[at]) for place in mine)), key=lambda term: (term not in gained, term not in lost, _rank(frozenset({term})), term))
              for at in range(4)]
    theirs = [[_of(place[at]) for at in range(4)] for place in other]
    for far in (3, 0):
        for term in common[far]:
            if not any(term in has[far] for has in theirs):
                return Rule(root, there, None, None, False, *((frozenset({term}), None) if far == 0 else (None, frozenset({term}))))
    for far in (3, 0):
        for near in ((2, 1) if far == 3 else (1, 2)):
            for close in common[near]:
                for term in common[far]:
                    if not any(close in has[near] and term in has[far] for has in theirs):
                        sides = (frozenset({close}), None) if near == 1 else (None, frozenset({close}))
                        return Rule(root, there, *sides, False, *((frozenset({term}), None) if far == 0 else (None, frozenset({term}))))
    for far in (3, 0) if both else ():
        for before in common[1]:
            for after in common[2]:
                for term in common[far]:
                    if not any(before in has[1] and after in has[2] and term in has[far] for has in theirs):
                        return Rule(root, there, frozenset({before}), frozenset({after}), False,
                                    *((frozenset({term}), None) if far == 0 else (None, frozenset({term}))))
    return None


def _wider(root: str, there: str, mine: set[Wide], other: set[Wide], both: bool = False) -> Rule | None:
    """A rule for a pair that no one class of the neighbours tells apart: by a sound beyond a neighbour, or as two
    places joined by "or", the first of them holding in as many of the sound's places as can be. ``both`` as in
    ``_far``."""
    def told(some: set[Wide]) -> Rule | None:
        near = {(place[1], place[2]) for place in some}
        shape = next((shape for shape, _ in _rules(near, {(place[1], place[2]) for place in other})), None) if not near & {(p[1], p[2]) for p in other} else None
        return Rule(root, there, *shape) if shape is not None else _far(root, there, some, other, both)

    whole = told(mine)
    if whole is not None:
        return whole
    best: tuple[int, Rule] | None = None
    for seed in sorted(mine):
        first = told({seed})
        if first is None:
            continue
        rest = {place for place in mine if not first.holds(place[1], place[2], place[0], place[3])}
        second = told(rest) if rest else None
        if second is not None and (best is None or len(mine) - len(rest) > best[0]):
            best = len(mine) - len(rest), Rule(root, there, first.before, first.after, first.either, first.behind, first.beyond, second)
    return best[1] if best else None
