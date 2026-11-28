"""From a waveform to the sounds said in it, written in the alphabet.

A reader passes over the whole stretch both ways, given what the two listeners keep of the sound and the bands beside
it, and scores every 20 ms "nothing" and each term the alphabet says of sounds (voiced, velar, plosive, long). A
symbol's score is the sum of the scores of its terms, so the symbols to choose among may be any the alphabet can
describe: those the reader was fitted on, or the sounds of one language. What is written is the best-scoring choice
at each step, with equal neighbours run together and "nothing" left out.

A language one has been taught is written down better. ``Known`` counts, in transcribed texts of a language, each
sound after the sounds before it; with it, what is written is found by a search over whole writings, in which a
sound also counts for how often the language has it after those written before it. The texts teach which sounds,
syllables and words the language has; no speech is needed for that.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from functools import lru_cache
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

import numpy as np

from . import alphabet
from .hearing import Level, _convolved, _near, _swept, _swept_long, _unit, _whole, bands, samples


HISTORY = 7
"""A sound is counted after so many sounds before it (and after fewer, for histories the texts do not have)."""
WEIGHT = 0.6
"""How much the log of a sound's chance after those before it counts beside the reader's log chance of it."""
BONUS = 2.5
"""Added for every sound written: the reader alone leaves out far more sounds than it puts in."""
KEPT = 16
"""So many writings are carried from one step of the search to the next."""


READER = "sha256:551d877073b69476ba4ee8ce957daab125fab9296a8f3974ac85f9552a1b3c5e"
"""A reader too large for the distribution, fitted on more speech: read where the agent holds it."""


def _larger() -> Path | None:
    """The larger reader among the agent's files, or nothing where the agent has no such file."""
    try:
        from nca import agents

        return agents.blob(READER.removeprefix("sha256:"))
    except (ImportError, AttributeError, LookupError):
        return None


@lru_cache
def _reader() -> tuple[dict[str, np.ndarray], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """The reader's arrays, the terms it scores in order, the symbols it was fitted to write as the fitting speech
    names them, and each of those as the alphabet writes it."""
    with as_file(files(__package__).joinpath("reader.npz")) as packaged, np.load(_larger() or packaged) as kept:
        arrays = {name: kept[name].astype(np.float32) for name in kept.files if name not in ("terms", "symbols", "shown")}
        return arrays, *(tuple(str(item) for item in kept[name]) for name in ("terms", "symbols", "shown"))


def fitted() -> tuple[str, ...]:
    """The symbols the reader was fitted to write, each as the alphabet writes it."""
    return _reader()[3]


def scored(frames: np.ndarray) -> np.ndarray:
    """Bands every 10 ms to one row every 20 ms: the score for nothing, then for each term the reader knows."""
    return _scored(frames, _reader()[0])


def _scored(frames: np.ndarray, kept: dict[str, np.ndarray]) -> np.ndarray:
    """``scored`` by a reader's arrays. A reader whose first step takes as many numbers a frame as there are bands
    reads the bands alone; another reads what the two listeners keep with the bands beside it. A reader whose
    recurrent steps have four gates keeps a memory beside its state."""
    alone = kept["front0"].shape[1] == 5 * frames.shape[1]
    given = frames if alone else np.concatenate([_unit(_whole(frames)), _unit(_near(frames)), frames], 1)
    given = _convolved(given, kept["front0"], kept["front0_bias"])
    given = _convolved(given, kept["front1"], kept["front1_bias"])[::2]
    sweep = _swept_long if len(kept["along0.forth.state"]) == 4 * kept["along0.forth.state"].shape[1] else _swept
    layer = 0
    while f"along{layer}.forth.in" in kept:
        given = np.concatenate([sweep(given, kept, f"along{layer}.forth", False), sweep(given, kept, f"along{layer}.back", True)], 1)
        layer += 1
    return given @ kept["names"].T + kept["names_bias"]


@lru_cache(maxsize=64)
def _said(symbols: tuple[str, ...]) -> np.ndarray:
    """One row a symbol, one column a term the reader scores: 1 where the term is said of the symbol. A unit of the
    fitting speech that is a run of two sounds says what its first sound says and one term of its own."""
    terms = _reader()[1]
    rows = np.zeros((len(symbols), len(terms)), np.float32)
    for row, symbol in zip(rows, symbols):
        try:
            has = set(alphabet.described(symbol))
        except alphabet.Unknown:
            sounds = [token for token in alphabet.parsed(symbol) if token.kind == "sound"]
            if not sounds:
                raise
            has = set(sounds[0].terms) | {"unit " + symbol}
        row[[at for at, term in enumerate(terms) if term in has]] = 1.0
    return rows


def written(waveform: Any, symbols: Sequence[str] | None = None, level: Level | None = None) -> tuple[str, ...]:
    """The sounds heard in a waveform at 16 kHz, in order, each as one of ``symbols`` (those the reader was fitted on
    when none are given). A term the reader was never fitted on counts for nothing, so two symbols that differ only
    in such a term are not told apart: the first of them is written. A stretch of a second or so is heard by the
    ``level`` of more of its speaker's speech (``hearing.level``) where that is given, and by its own otherwise."""
    choices = tuple(symbols) if symbols is not None else fitted()
    if not choices:
        raise ValueError("expected at least one symbol to choose among")
    scores = scored(bands(samples(waveform), level))
    best = np.concatenate([scores[:, :1], scores[:, 1:] @ _said(choices if symbols is not None else _reader()[2]).T], 1).argmax(1)
    return tuple(choices[k - 1] for at, k in enumerate(best) if k and (at == 0 or best[at - 1] != k))


def _sounds(text: str) -> list[str]:
    """A transcribed text as its sounds. What stands between two spaces is one sound where the alphabet reads it as
    one (``ts`` set apart is the affricate, ``ts`` inside a word a plosive and a fricative), a unit where the reader
    was fitted on it as one (a diphthong of the fitting speech), and otherwise each sound in it."""
    out: list[str] = []
    for chunk in text.split():
        try:
            out.append(alphabet.symbol(alphabet.described(chunk)))
        except alphabet.Unknown:
            if "unit " + chunk in _reader()[1]:
                out.append(chunk)
            else:
                out.extend(alphabet.symbol(token.terms) for token in alphabet.parsed(chunk) if token.kind == "sound")
    return out


class Known:
    """What transcribed texts of one language show: its sounds, and how often each follows those before it."""

    def __init__(self, texts: Iterable[str], history: int = HISTORY) -> None:
        heard = [_sounds(text) for text in texts]
        self.sounds: tuple[str, ...] = tuple(sorted({sound for text in heard for sound in text}))
        if not 0 < len(self.sounds) < 255 or not 0 <= history <= 7:
            raise ValueError("expected texts with 1 to 254 different sounds and a history of 0 to 7 sounds")
        self.history = history
        number = {sound: at for at, sound in enumerate(self.sounds)}
        begun = [len(self.sounds)] * history  # before a text's first sound stands its beginning
        rows = [np.lib.stride_tricks.sliding_window_view(np.array(begun + [number[sound] for sound in text], np.uint64), history + 1)
                for text in heard if text]
        windows = np.concatenate(rows)
        self._levels: list[tuple[np.ndarray, np.ndarray]] = []  # for each length of history: histories with a sound after, and how often
        for back in range(history + 1):
            packed = np.zeros(len(windows), np.uint64)
            for column in range(history - back, history + 1):
                packed = packed << np.uint64(8) | windows[:, column]
            self._levels.append(np.unique(packed, return_counts=True))
        self._kept: dict[tuple[int, ...], np.ndarray] = {}

    def after(self, before: Sequence[int]) -> np.ndarray:
        """The log chance of each of ``sounds`` after the sounds numbered in ``before``: the share of the times the
        longest history met was followed by it, mixed with the same for each shorter history by how many different
        sounds were met after the longer one (Witten and Bell)."""
        size = len(self.sounds)
        padded = ((size,) * self.history + tuple(before))[-self.history:] if self.history else ()
        kept = self._kept.get(padded)
        if kept is None:
            chance = np.full(size, 1.0 / size)
            for back, (histories, counts) in enumerate(self._levels):
                code = 0
                for item in padded[len(padded) - back:]:
                    code = code << 8 | item
                low, high = np.searchsorted(histories, np.array([code << 8, (code << 8) + 255], np.uint64), side="left")
                if high == low:
                    break  # a history never met: no longer one was met either
                counted = np.zeros(size)
                counted[(histories[low:high] & np.uint64(255)).astype(np.int64)] = counts[low:high]
                chance = (counted + (high - low) * chance) / (counts[low:high].sum() + (high - low))
            kept = np.log(chance)
            if len(self._kept) > 100_000:
                self._kept.clear()
            self._kept[padded] = kept
        return kept


def _either(a: float, b: float) -> float:
    """The log of the sum of two chances given by their logs."""
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def _searched(chances: np.ndarray, known: Known) -> tuple[int, ...]:
    """The likeliest writing given each step's log chances of nothing and of each of the language's sounds: a search
    over what is written (a prefix search, as for any reader fitted over every way of laying sounds along steps)."""
    never = -1e9
    writings: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, never)}  # ending in nothing, ending in the last sound
    for row in chances[chances[:, 0] < math.log(0.999)].tolist():  # a step all but surely nothing changes no order
        top = max(row)
        likely = sorted((k for k in range(1, len(row)) if row[k] > top - 7.0), key=row.__getitem__)[-5:]
        grown: dict[tuple[int, ...], list[float]] = {}
        for writing, (silent, sounding) in writings.items():
            whole = _either(silent, sounding)
            same = grown.setdefault(writing, [never, never])
            same[0] = _either(same[0], whole + row[0])
            if writing:
                same[1] = _either(same[1], sounding + row[writing[-1] + 1])
            after = known.after(writing)
            for k in likely:
                gain = row[k] + BONUS + WEIGHT * float(after[k - 1])
                longer = grown.setdefault((*writing, k - 1), [never, never])
                longer[1] = _either(longer[1], gain + (silent if writing and writing[-1] == k - 1 else whole))
        ranked = sorted(grown.items(), key=lambda item: -_either(*item[1]))[:KEPT]
        writings = {writing: (silent, sounding) for writing, (silent, sounding) in ranked}
    return max(writings.items(), key=lambda item: _either(*item[1]))[0]


def written_knowing(waveform: Any, known: Known, level: Level | None = None) -> tuple[str, ...]:
    """The sounds heard in a waveform at 16 kHz, in order, each one of the sounds of a language known by its texts;
    heard by the ``level`` of more of its speaker's speech where that is given."""
    scores = scored(bands(samples(waveform), level))
    scores = np.concatenate([scores[:, :1], scores[:, 1:] @ _said(known.sounds).T], 1).astype(np.float64)
    scores -= scores.max(1, keepdims=True)
    chances = scores - np.log(np.exp(scores).sum(1, keepdims=True))
    return tuple(known.sounds[k] for k in _searched(chances, known))
