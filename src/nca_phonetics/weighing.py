"""What the rules of an account weigh, and the further sounds they are carried to.

An account of alternations is a set of rules, and of two accounts that both give the words back the one kept is the
one that says less and says it more plainly. Here is what is counted of a rule for that: the places it states, whether
it has a reason, how strained it is, what it tells of the sound and how far its words are from the plainest. And here
a rule found for the sounds that alternate is carried to the sounds of their class that the words do not show
alternating, since a rule is of a class of sounds and not of the sounds that happened to be asked about.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from functools import lru_cache

from . import alphabet
from .reasons import Lessons, _steps, natural, natural_wider, stated_by_reason
from .surroundings import EDGE, KIN, Rule, _of, _rank, apart

Place = tuple[str, str, str, str, tuple[str, ...], tuple[str, ...], tuple[bool, bool]]
"""A place in a word: the sound before the one before, the one before, the one after, the one after that, all the
sounds before, the nearest first, all the sounds after, the nearest first, and whether the sound before and the
sound after belong to another part of the word."""
ZERO = ""
"""Nothing, where a part said one way has a sound and said another way has none."""
NEXT = "\u2192"
"""In place of the sound a rule gives: the same as the sound after."""
AGAIN = "\u2190"
"""In place of the sound a rule puts in: the vowel before, said again."""


def _holds(rule: Rule, place: Place) -> bool:
    return rule.holds(place[1], place[2], place[0], place[3], place[4], place[5], place[6])


def _sort(sound: str | None) -> str:
    """A neighbour as the plainest sorting has it: none, the edge of a word, a vowel or a consonant."""
    return "none" if sound is None else "edge" if sound == EDGE else "vowel" if "vowel" in _of(sound) else "consonant"


def _weak(rule: Rule) -> bool:
    """Whether a rule has a consonant said its other way just before a vowel, so that the way it is underneath is met
    only where no vowel follows: a consonant is said in full before a vowel and weakens elsewhere, not the reverse."""
    return (bool(rule.elsewhere) and bool(rule.there) and rule.there != NEXT and "consonant" in _of(rule.elsewhere) and rule.before is None
            and rule.after is not None and "vowel" in rule.after and rule.also is None and rule.behind is None and rule.beyond is None
            and rule.last is None and not rule.under and not rule.joint)


def _wordiness(rule: Rule) -> int:
    """How far a rule's classes are from the plainest words (vowel, consonant, the edge of a word)."""
    mine = sum(_rank(wanted)[0] for wanted in (rule.before, rule.after, rule.behind, rule.beyond, rule.last) if wanted is not None)
    return mine + (_wordiness(rule.also) if rule.also is not None else 0)


def _told(rule: Rule) -> tuple[int, int]:
    """How many terms of a rule's classes name its reason: what the sound gains there, and what it loses there (a
    sound made unlike its neighbour loses what the neighbour has)."""
    if ZERO in (rule.elsewhere, rule.there) or rule.there in (NEXT, AGAIN):
        return 0, 0
    lost = alphabet.described(rule.elsewhere) - alphabet.described(rule.there)
    return stated_by_reason(rule), sum(len(wanted & lost) for part in (rule, rule.also) if part is not None
                                       for wanted in (part.before, part.after, part.behind, part.beyond, part.last) if wanted is not None)


@lru_cache(maxsize=65536)
def _where(rule: Rule) -> str:
    return rule.place()


def _syllable(rule: Rule) -> int:
    """Whether two places joined are the edge of a syllable, which the classes have no one word for: alike but that
    one names the edge of a word and the other a consonant. 1 where that is the neighbour itself (at the end of a
    word, or before a consonant), 2 where it is the sound beyond a neighbour (before a nasal that ends a syllable),
    0 where the two places are not so."""
    if rule.also is None or any(part.last is not None or part.either for part in (rule, rule.also)):
        return 0
    apart = [slot for slot in ("behind", "before", "after", "beyond") if getattr(rule, slot) != getattr(rule.also, slot)]
    if len(apart) != 1 or {frozenset(getattr(part, apart[0]) or ()) for part in (rule, rule.also)} != {frozenset({"edge"}), frozenset({"consonant"})}:
        return 0
    return 1 if apart[0] in ("before", "after") else 2


CLUSTERS = ((None, "edge", "consonant", "consonant"), (None, "consonant", "consonant", "edge"), ("consonant", "consonant", "edge", None))
"""Where two consonants would stand together at the edge of a word, as the classes of the sound before the one
before, the one before, the one after and the one after that: before the two at the beginning of a word, between
them at its end, and after them there."""


def _cluster(rule: Rule) -> bool:
    """Whether a rule puts a vowel in where two consonants would else stand together at the edge of a word. That is
    one place and a reason both: a word begins and ends with at most one consonant where the vowel is put in."""
    if rule.elsewhere or rule.there in (ZERO, NEXT) or (rule.there != AGAIN and "vowel" not in _of(rule.there)) or rule.also is not None or rule.last is not None or rule.either:
        return False
    return tuple(None if wanted is None else "/".join(sorted(wanted)) for wanted in (rule.behind, rule.before, rule.after, rule.beyond)) in CLUSTERS


def _places(rule: Rule) -> int:
    """How many places a rule states: two where two are joined, but for the edge of a syllable, which is one."""
    return 1 if rule.also is None or _syllable(rule) else 2


def _strain(rule: Rule) -> int:
    """How far a rule is from the plainest kind, in the order of trust: one class of what is said; one class where
    two parts meet, or of what is underneath, or a neighbour that ends a syllable; a statement with a sound beyond a
    neighbour, of what is said and then of what is underneath; two places joined, likewise."""
    far = 1 if _syllable(rule) == 2 else 2 if (rule.behind is not None or rule.beyond is not None) and not _cluster(rule) else 0
    return (4 if _places(rule) > 1 else far) + (rule.under or rule.joint)


def _reasoned(rule: Rule, mine: set[Place], known: Lessons) -> bool:
    if rule.there in (NEXT, AGAIN):  # a sound wholly like its neighbour, or the vowel before said again
        return True
    if _cluster(rule):  # a vowel put in where two consonants would stand together at the edge of a word
        return True
    if not rule.elsewhere and rule.there:  # a sound put in next to its kin: a glide after the vowel of its own gesture
        named, has = (rule.before or frozenset()) | (rule.after or frozenset()), _of(rule.there)
        shared = has & named & (frozenset(alphabet.PLACES) | {"labial", "coronal", "dorsal"})  # a stop put in at its neighbour's place
        return bool(shared) or any((has & one and named & other) or (has & other and named & one) for one, other in KIN)
    if ZERO in (rule.elsewhere, rule.there):
        return False
    if rule.last is not None:  # a sound takes after the last of its kind before in what it gains, or loses what that one has
        return bool(((_of(rule.there) - _of(rule.elsewhere)) | (_of(rule.elsewhere) - _of(rule.there))) & (rule.last | {rule.tier}))
    if rule.also is None and rule.behind is None and rule.beyond is None:
        return natural(rule, {(place[1], place[2]) for place in mine}, known)
    if rule.also is None and (rule.before is not None or rule.after is not None):  # a natural place, narrowed by a sound beyond
        return natural(replace(rule, behind=None, beyond=None), {(place[1], place[2]) for place in mine}, known)
    return natural_wider(rule, {place[:4] for place in mine}, known)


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
    met: with ``t``, ``s`` and ``z`` said farther back before a front vowel, ``d`` is too. So is a sound of the
    plainest class none of which stands there unchanged, where what it gains is borne by a sound of its manner that
    the words hold: with ``a``, ``o`` and ``u`` long in a place and other long vowels met, ``e`` is long there too. ``deep`` has each
    sound's places among the sounds underneath, which a rule of those is held against."""
    alike: dict[tuple[str, object], list[Rule]] = defaultdict(list)
    beside: dict[str, list[Rule]] = defaultdict(list)
    for rule in rules:
        if rule.elsewhere != ZERO and rule.there not in (NEXT, AGAIN):
            alike[(_where(rule), ZERO if rule.there == ZERO else _steps(rule.there, rule.elsewhere))].append(rule)
            beside[_where(rule)].append(rule)
    have = {rule.elsewhere for rule in rules}
    out: list[Rule] = []

    def kept(shape: Rule, sound: str) -> bool:
        """Whether the sound stands unchanged somewhere in the rule's place."""
        return any(_holds(replace(shape, elsewhere=sound), place) for place in (deep if shape.under else around).get(sound, ()))

    for (_, change), some in alike.items():
        if len(some) < 2:
            continue
        common = frozenset.intersection(*(_of(rule.elsewhere) for rule in some))
        for term in sorted(common, key=lambda term: (_rank(frozenset({term})), term)):
            more = [sound for sound in around if sound and sound not in have and term in _of(sound) and _changed(sound, change) in around.keys() - {sound}]
            if not any(kept(some[0], sound) for sound in more):
                out += [replace(some[0], elsewhere=sound, there=_changed(sound, change) or ZERO) for sound in more]
                break
    for some in beside.values():
        if len(some) < 2 or any(rule.there == ZERO for rule in some):
            continue
        common = frozenset.intersection(*(_of(rule.elsewhere) for rule in some))
        manners = frozenset({*alphabet.MANNERS, "lateral"})

        def image(sound: str) -> str | None:
            """The sound as the nearest of the changed sounds is changed, where that can be made in it."""
            near = sorted(some, key=lambda rule: (alphabet.described(rule.elsewhere) & manners != alphabet.described(sound) & manners, apart(rule.elsewhere, sound)))
            return next((there for there in (_changed(sound, _steps(rule.there, rule.elsewhere)) for rule in near) if there), None)

        able = {sound: there for sound in around if sound and sound not in have and (there := image(sound)) not in (None, sound)}
        plainest = next((term for term in sorted(common, key=lambda term: (_rank(frozenset({term})), term))  # the plainest class none of which stands there unchanged
                         if not any(kept(some[0], sound) for sound in able if term in _of(sound))), None)

        def borne(sound: str, there: str) -> bool:
            """Whether what the sound would gain is borne by a sound of its manner that the words hold: long vowels
            where a vowel would be long, and no voiceless nasal where a nasal would be voiceless."""
            gained, manner = alphabet.described(there) - alphabet.described(sound), alphabet.described(sound) & manners
            return any(gained <= alphabet.described(other) and alphabet.described(other) & manners == manner for other in around if other)

        for sound, there in able.items():
            wide = common <= _of(sound) or (plainest in _of(sound) and borne(sound, there))
            if sound not in {rule.elsewhere for rule in out} and wide and not kept(some[0], sound):
                out.append(replace(some[0], elsewhere=sound, there=there))
    return out
