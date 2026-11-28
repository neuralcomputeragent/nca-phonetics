"""What a syllable of a language may be, from its words, and whether a new word could be one of them.

A course gives a list of words and asks for the shape of the syllable (``(C)V(C)``), for what may begin and end one,
and which of some made-up words the language could have. The answer here goes by the edges of words, as a student is
taught to: a run of consonants may begin a syllable if some word begins with it, and may end one if some word ends
with it. One consonant between two vowels begins a syllable in every language, so that is evidence as well, and a
consonant that begins or ends a run of two at an edge may stand there alone. Where
two consonants begin or end a syllable and the first and the second are each a class among the language's
consonants, any two of those classes may. A word could be the language's if it begins and ends so, and if every run
of consonants between two of its vowels can be cut into an end and a beginning.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from . import alphabet
from .stress import _peak, _sounds

Run = tuple[str, ...]


def _edges(sounds: Sequence[str]) -> tuple[Run, Run, list[Run]]:
    """The consonants a word begins with, those it ends with, and each run of them between two of its vowels."""
    peaks = [at for at, sound in enumerate(sounds) if _peak(sound)]
    if not peaks:
        return tuple(sounds), (), []
    return (tuple(sounds[:peaks[0]]), tuple(sounds[peaks[-1] + 1:]), [tuple(sounds[a + 1:b]) for a, b in zip(peaks, peaks[1:])])


@dataclass(frozen=True)
class Shape:
    """The syllable of a language as its words show it: the runs of consonants that begin a word and those that end
    one (the empty run among them where a word begins or ends with a vowel), and all its consonants."""

    begins: frozenset[Run]
    ends: frozenset[Run]
    consonants: frozenset[str]

    def _pairs(self, runs: frozenset[Run]) -> tuple[frozenset[str], ...] | None:
        """The classes of the first and of the second of two consonants at one edge, where each is a class."""
        pairs = [run for run in runs if len(run) == 2]
        classes = [alphabet.class_of({run[at] for run in pairs}, self.consonants) for at in (0, 1)] if pairs else [None]
        return None if None in classes else tuple(classes)

    def _may(self, run: Run, runs: frozenset[Run]) -> bool:
        """Whether a run may stand at an edge: it does in some word, or it is two consonants of the classes that do."""
        classes = self._pairs(runs) if len(run) == 2 else None
        return run in runs or (classes is not None and all(
            terms <= alphabet.described(sound) | alphabet.broader(alphabet.described(sound)) for sound, terms in zip(run, classes)))

    def template(self) -> str:
        """The shape in a course's letters: ``C`` a consonant, ``V`` a vowel, brackets round what may be absent."""
        def side(runs: frozenset[Run]) -> str:
            most, least = max(map(len, runs), default=0), min(map(len, runs), default=0)
            return "C" * least + "(C)" * (most - least)
        return f"{side(self.begins)}V{side(self.ends)}"

    def could_be(self, word: str) -> bool:
        """Whether a word could be one of the language's: its sounds are the language's, it begins and ends as some
        word does, and each run of consonants between two vowels is an end followed by a beginning."""
        sounds, *_ = _sounds(word)
        first, last, between = _edges(sounds)
        if not any(map(_peak, sounds)) or any(sound not in self.consonants for sound in sounds if not _peak(sound)):
            return False
        return self._may(first, self.begins) and self._may(last, self.ends) and all(
            any(self._may(run[:cut], self.ends) and self._may(run[cut:], self.begins) for cut in range(len(run) + 1)) for run in between)

    def said(self) -> list[str]:
        """The shape in words: the template, and of two consonants that begin or end a syllable what each is."""
        out = [f"a syllable is {self.template()}"]
        for runs, where in ((self.begins, "begin"), (self.ends, "end")):
            pairs = [run for run in runs if len(run) == 2]
            if pairs:
                classes = [alphabet.class_of({run[at] for run in pairs}, self.consonants) for at in (0, 1)]
                names = [alphabet.class_label(terms) if terms is not None else "/".join(sorted({run[at] for run in pairs}))
                         for at, terms in enumerate(classes)]
                out.append(f"two consonants {where} a syllable as {names[0]} and then {names[1]}")
        return out


def shape(words: Sequence[str]) -> Shape:
    """The syllable of a language as these words show it."""
    begins, ends, consonants = set(), set(), set()
    for word in words:
        sounds, *_ = _sounds(word)
        first, last, between = _edges(sounds)
        if any(map(_peak, sounds)):
            begins.add(first)
            ends.add(last)
            begins |= {run for run in between if len(run) == 1}  # one consonant between two vowels begins a syllable
            ends |= {() for run in between if len(run) < 2}  # and the syllable before it ends with its vowel
            begins |= {(sound,) for sound in first}  # what stands in a run at an edge may stand there alone
            ends |= {(sound,) for sound in last}
        consonants |= {sound for sound in sounds if not _peak(sound)}
    return Shape(frozenset(begins), frozenset(ends), frozenset(consonants))
