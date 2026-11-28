"""Where the stress of a word falls, from words given with their stress marked.

A course gives words such as ``paˈlata`` and asks for the rule. The answers a first course knows are few: a
syllable counted from one edge of the word (the first, the last, the one before the last); or the weight of
syllables, a heavy one drawing the stress within some reach of an edge and a counted syllable taking it where none
is heavy. A syllable is heavy by a long vowel, or by a long vowel or a consonant that closes it; a last consonant
of the word may not count. Where no such statement fits every word, stress is not told by the shape of a word and
belongs to each word as its sounds do.

Syllables are cut by the words themselves: every vowel is one, and of the consonants between two vowels as many go
with the second as some word of those given begins with, the rest closing the first. The statements are tried from
the plainest, and the first that places the stress of every word given is the answer.

Where some word is marked with a second stress as well, the statements tried first are of feet: every second
syllable counted from one edge of the word, beginning with the first or the second from it, a syllable left alone at
the far edge stressed or not, and the main stress the first or the last of them.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from . import alphabet

Syllable = tuple[tuple[str, ...], str, tuple[str, ...]]
"""The consonants a syllable begins with, its vowel, and the consonants that close it."""
PRIMARY, SECOND = "ˈ", "ˌ"
HEAVY = ("with a long vowel", "with a long vowel or closed by a consonant", "closed by a consonant")


def _sounds(word: str) -> tuple[list[str], int | None, tuple[int, ...]]:
    """A word as its sounds, the number of the sound its stress mark stands before (none where it has no mark), and
    the numbers of the sounds its marks of second stress stand before."""
    sounds, mark, seconds = [], None, []
    for token in alphabet.parsed(word):
        if token.kind == "sound":
            sounds.append(alphabet.symbol(token.terms))
        elif "primary stress" in token.terms:
            mark = len(sounds)
        elif "secondary stress" in token.terms:
            seconds.append(len(sounds))
    return sounds, mark, tuple(seconds)


def _peak(sound: str) -> bool:
    terms = alphabet.described(sound)
    return alphabet.is_vowel(terms) or "syllabic" in terms


def _begun(words: Sequence[Sequence[str]]) -> set[tuple[str, ...]]:
    """The runs of consonants that some word begins with: what may begin a syllable."""
    out: set[tuple[str, ...]] = set()
    for sounds in words:
        ahead = next((at for at, sound in enumerate(sounds) if _peak(sound)), len(sounds))
        out |= {tuple(sounds[k:ahead]) for k in range(ahead)}
    return out


def syllables(sounds: Sequence[str], begun: set[tuple[str, ...]]) -> list[Syllable]:
    """A word's syllables: of the consonants between two vowels the second takes the longest run that may begin a
    syllable (one consonant always may), and the first is closed by the rest."""
    peaks = [at for at, sound in enumerate(sounds) if _peak(sound)]
    starts = [0]
    for last, here in zip(peaks, peaks[1:]):
        between = here - last - 1
        taken = next((k for k in range(between, 1, -1) if tuple(sounds[here - k:here]) in begun), min(between, 1))
        starts.append(here - taken)
    ends = [*starts[1:], len(sounds)]
    return [(tuple(sounds[start:peak]), sounds[peak], tuple(sounds[peak + 1:end])) for start, peak, end in zip(starts, peaks, ends)]


def _heavy(kind: str, last_counts: bool) -> Callable[[Syllable, bool], bool]:
    def heavy(syllable: Syllable, last: bool) -> bool:
        long = "long" in alphabet.described(syllable[1])
        closed = len(syllable[2]) > (1 if last and not last_counts else 0)
        return {HEAVY[0]: long, HEAVY[1]: long or closed, HEAVY[2]: closed}[kind]
    return heavy


def _statements(kinds: Sequence[str]) -> Iterator[tuple[str, Callable[[list[Syllable]], int]]]:
    """The statements a first course knows, the plainest first: each in words, and the syllable it stresses. Weight
    is tried in the ``kinds`` given."""
    def counted(number: int, back: bool) -> Callable[[list[Syllable]], int]:
        return lambda word: max(len(word) - 1 - number, 0) if back else min(number, len(word) - 1)

    names = {(0, False): "the first syllable", (0, True): "the last syllable", (1, True): "the syllable before the last",
             (1, False): "the second syllable", (2, True): "the third syllable from the end", (2, False): "the third syllable"}
    for key, name in names.items():
        yield f"on {name}", counted(*key)
    for kind in kinds:
        for last_counts in (True, False) if kind != HEAVY[0] else (True,):
            heavy = _heavy(kind, last_counts)
            said = f"heavy ({kind}{'' if last_counts else ', a last consonant of the word not counted'})"

            def weighed(reach: tuple[int, ...], back: bool, other: Callable[[list[Syllable]], int]) -> Callable[[list[Syllable]], int]:
                """The first heavy syllable among those reached, counted from one edge in the order given; else the other."""
                def placed(word: list[Syllable]) -> int:
                    for number in reach:
                        at = len(word) - 1 - number if back else number
                        if 0 <= at < len(word) and heavy(word[at], at == len(word) - 1):
                            return at
                    return other(word)
                return placed

            everywhere = tuple(range(64))
            yield f"on the last syllable if it is {said}, else on the one before", weighed((0,), True, counted(1, True))
            yield f"on the syllable before the last if it is {said}, else on the one before that", weighed((1,), True, counted(2, True))
            yield (f"on the last syllable if it is {said}, else on the one before if that is, else on the third from the end",
                   weighed((0, 1), True, counted(2, True)))
            for back, edge in ((True, "last"), (False, "first")):
                for (number, behind), name in names.items():
                    yield f"on the {edge} syllable that is {said}, and on {name} where none is", weighed(everywhere, back, counted(number, behind))


def _feet() -> Iterator[tuple[str, Callable[[list[Syllable]], int], Callable[[list[Syllable]], set[int]]]]:
    """The statements of stress on every second syllable: each in words, the syllable of the main stress, and the
    syllables of the second stresses."""
    for back in (False, True):
        for skip in (0, 1):
            for alone in (False, True):
                def all_of(word: list[Syllable], back: bool = back, skip: int = skip, alone: bool = alone) -> list[int]:
                    """The stressed syllables, in order: every second one counted from the edge, the syllable at the far
                    edge only if another follows it in the count or one left alone is stressed."""
                    count = len(word)
                    numbers = [number for number in range(skip, count, 2) if alone or count == 1 or number + 1 < count or skip == 1]
                    numbers = numbers or [min(skip, count - 1)]
                    return sorted(count - 1 - number if back else number for number in numbers)

                for last in (False, True):
                    def main(word: list[Syllable], last: bool = last, all_of: Callable[[list[Syllable]], list[int]] = all_of) -> int:
                        return all_of(word)[-1 if last else 0]

                    def seconds(word: list[Syllable], main: Callable[[list[Syllable]], int] = main,
                                all_of: Callable[[list[Syllable]], list[int]] = all_of) -> set[int]:
                        return set(all_of(word)) - {main(word)}

                    yield (f"on every second syllable counted from the {'end' if back else 'beginning'} of the word, beginning with the "
                           f"{'second' if skip else 'first'} from it{'' if skip else ', a syllable left alone at the far edge ' + ('stressed too' if alone else 'not stressed')}"
                           f"; the main stress is the {'last' if last else 'first'} of them", main, seconds)


@dataclass(frozen=True)
class Placement:
    """Where stress falls in the words of a language: the statement in words, the syllable it picks, and the
    syllables of second stress where the statement is of those too. ``rule`` is empty where no statement places the
    stress of every word given: stress then belongs to each word."""

    rule: str
    begun: frozenset[tuple[str, ...]]
    pick: Callable[[list[Syllable]], int] | None = None
    seconds: Callable[[list[Syllable]], set[int]] | None = None

    def marked(self, word: str) -> str:
        """A word with its stress marked where the statement puts it; as it was given where there is no statement."""
        sounds, *_ = _sounds(word)
        if self.pick is None or not any(map(_peak, sounds)):
            return word
        cut = syllables(sounds, set(self.begun))
        marks = {at: SECOND for at in (self.seconds(cut) if self.seconds is not None else ())} | {self.pick(cut): PRIMARY}
        return "".join(marks.get(at, "") + "".join((*onset, vowel, *coda)) for at, (onset, vowel, coda) in enumerate(cut))


def placed(words: Sequence[str]) -> Placement:
    """The plainest statement that puts the stress of every word where it is marked. Words with no mark, and words
    of one syllable, say what may begin a syllable and nothing more."""
    given = [_sounds(word) for word in words]
    begun = _begun([sounds for sounds, *_ in given])
    asked: list[tuple[list[Syllable], int, set[int]]] = []
    for sounds, mark, others in given:
        cut = syllables(sounds, begun)
        if mark is None or len(cut) < 2:
            continue
        starts = [sum(len(onset) + 1 + len(coda) for onset, _, coda in cut[:at]) for at in range(len(cut))]
        stressed, *second = (max((at for at, start in enumerate(starts) if start <= one), default=0) for one in (mark, *others))
        asked.append((cut, stressed, set(second)))
    for rule, pick, seconds in _feet() if any(second for *_, second in asked) else ():  # some word has a second stress: by feet
        if all(pick(cut) == stressed and seconds(cut) == second for cut, stressed, second in asked):
            return Placement(rule, frozenset(begun), pick, seconds)
    long = any("long" in alphabet.described(vowel) for cut, *_ in asked for _, vowel, _ in cut)
    closed = any(coda for cut, *_ in asked for *_, coda in cut)
    kinds = HEAVY[:2] if long and closed else HEAVY[:1] if long else HEAVY[2:] if closed else ()  # weight only as the words show it
    for rule, pick in _statements(kinds) if asked else ():
        if all(pick(cut) == stressed for cut, stressed, _ in asked):
            return Placement(rule, frozenset(begun), pick)
    return Placement("", frozenset(begun))
