"""Writing down what is heard: the registered operations, and the arithmetic of choosing among symbols by their terms."""
from __future__ import annotations

import numpy as np
import pytest
from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import IPA, KNOWN, LEVEL, SOUNDS, WAVE, alphabet, hearing, writing
from nca_phonetics.hearing import bands


def kernel() -> Kernel:
    store = Store()
    return Kernel(install(store, discover(store).resolve("nca.phonetics")))


def made(seed: int = 0) -> np.ndarray:
    """A second of sound that changes: stretches of buzz at different pitches and of hiss, so that something is written."""
    rng, parts = np.random.default_rng(seed), []
    for k in range(8):
        at = np.arange(2000) / 16000.0
        if k % 2:
            parts.append(0.1 * rng.standard_normal(2000))
        else:
            pitch = 110.0 + 20.0 * k
            parts.append(0.2 * sum(np.sin(2 * np.pi * pitch * n * at) / n for n in range(1, 14 + k)) / 1.6)
    return np.clip(np.concatenate(parts) + 0.005 * rng.standard_normal(16000), -1.0, 1.0).astype(np.float32)


def test_a_score_for_nothing_and_for_each_term_every_twenty_milliseconds() -> None:
    frames = bands(made())
    scores = writing.scored(frames)
    arrays, terms, symbols, shown = writing._reader()
    assert scores.shape == ((len(frames) + 1) // 2, 1 + len(terms))
    assert len(symbols) == len(shown) == len(set(symbols)) and np.isfinite(scores).all()
    np.testing.assert_array_equal(scores, writing.scored(frames.copy()))


def test_every_term_scored_is_said_of_a_fitted_symbol_and_every_fitted_symbol_has_terms() -> None:
    _, terms, symbols, _ = writing._reader()
    said = writing._said(symbols)
    assert said.shape == (len(symbols), len(terms))
    assert said.sum(0).min() >= 1 and said.sum(1).min() >= 2
    assert len({row.tobytes() for row in said}) == len(symbols)  # no two fitted symbols say the same


def test_fitted_symbols_are_shown_as_the_alphabet_writes_them() -> None:
    for symbol in writing.fitted():
        try:
            assert alphabet.symbol(alphabet.described(symbol)) == symbol
        except alphabet.Unknown:  # a run of two sounds the fitting speech names as one
            assert len([token for token in alphabet.parsed(symbol) if token.kind == "sound"]) == 2


def test_what_is_written_is_the_best_choice_at_each_step_with_neighbours_run_together() -> None:
    wave = made(1)
    scores = writing.scored(bands(wave))
    _, _, symbols, shown = writing._reader()
    each = np.concatenate([scores[:, :1], scores[:, 1:] @ writing._said(symbols).T], 1)
    expected, before = [], 0
    for best in each.argmax(1):
        if best and best != before:
            expected.append(shown[best - 1])
        before = best
    assert writing.written(wave) == tuple(expected) and expected


def test_only_the_symbols_given_are_written_and_they_need_not_have_been_fitted() -> None:
    wave = made(2)
    never = "ʈ"  # a retroflex: not among the fitted symbols, written by the terms it shares with them
    assert never not in writing.fitted()
    assert writing._said((never,)).sum() >= 2  # voiceless and plosive are terms it was fitted on
    for choices in (("a", "s"), ("i", "u", "m", never), (never,)):
        assert set(writing.written(wave, choices)) <= set(choices)
    scores = writing.scored(bands(wave))
    heard = (scores[:, 1:] @ writing._said((never,)).T)[:, 0] > scores[:, 0]
    assert len(writing.written(wave, (never,))) == int(heard[0]) + int((heard[1:] & ~heard[:-1]).sum())


def test_a_symbol_outside_the_alphabet_and_an_empty_choice_are_refused() -> None:
    with pytest.raises(alphabet.Unknown):
        writing.written(made(), ("a", "7"))
    with pytest.raises(ValueError):
        writing.written(made(), ())


def test_a_stretch_is_heard_by_its_own_level_or_by_the_level_of_more_speech() -> None:
    wave, more = made(), [made(seed) for seed in (1, 2, 3)]
    mean, spread = hearing.level([wave])
    assert mean.shape == spread.shape == (40,)
    assert np.allclose(hearing.bands(wave, hearing.level([wave])), hearing.bands(wave), atol=1e-5)
    assert writing.written(wave, level=hearing.level([wave])) == writing.written(wave)
    by_more = hearing.bands(wave, hearing.level([wave, *more]))
    assert by_more.shape == hearing.bands(wave).shape and not np.allclose(by_more, hearing.bands(wave), atol=1e-3)
    assert np.allclose(np.concatenate([hearing.bands(each, hearing.level([wave, *more])) for each in (wave, *more)]).mean(0), 0.0, atol=1e-3)
    with pytest.raises(ValueError):
        hearing.level([])


def test_the_kernel_takes_a_speakers_level_and_writes_a_stretch_down_by_it() -> None:
    wave, more = made(), tuple(made(seed) for seed in (1, 2))
    heard_by = through(kernel(), Workspace(), budget=4)(Request(LEVEL.type(), ((seq_type(WAVE.type()), (wave, *more)),), required=frozenset({0}))).value
    request = Request(IPA.type(), ((WAVE.type(), wave), (seq_type(IPA.type()), ("a", "s", "m")), (LEVEL.type(), heard_by)), required=frozenset({0, 1, 2}))
    text = through(kernel(), Workspace(), budget=4)(request).value
    assert text == " ".join(writing.written(wave, ("a", "s", "m"), hearing.level((wave, *more)))) and set(text.split()) <= {"a", "s", "m"}


def test_writing_down_through_the_kernel() -> None:
    wave = made(3)
    text = through(kernel(), Workspace(), budget=4)(Request(IPA.type(), ((WAVE.type(), wave),), required=frozenset({0}))).value
    assert text == " ".join(writing.written(wave)) and set(text.split()) <= set(writing.fitted())


def test_writing_down_among_given_symbols_through_the_kernel() -> None:
    wave, choices = made(4), ("a", "i", "s", "t", "n")
    request = Request(IPA.type(), ((WAVE.type(), wave), (seq_type(IPA.type()), choices)), required=frozenset({0, 1}))
    text = through(kernel(), Workspace(), budget=4)(request).value
    assert text == " ".join(writing.written(wave, choices)) and set(text.split()) <= set(choices)


def test_the_kernel_goes_from_a_waveform_to_its_sounds_with_what_is_said_of_each() -> None:
    wave = made(5)
    tokens = through(kernel(), Workspace(), budget=6)(Request(SOUNDS.type(), ((WAVE.type(), wave),), required=frozenset({0}))).value
    assert [token.text for token in tokens if token.kind == "sound"] == [token.text for token in alphabet.parsed(" ".join(writing.written(wave))) if token.kind == "sound"]
    assert tokens and all(token.terms for token in tokens if token.kind == "sound")


TEXTS = ("pata", "tapa", "pata tapa", "tata", "papa", "apa", "tapa")


def test_a_known_language_gives_each_sound_its_chance_after_those_before_it() -> None:
    known = writing.Known(TEXTS)
    assert known.sounds == ("a", "p", "t")
    start = np.exp(known.after(()))
    assert start.sum() == pytest.approx(1.0) and start[0] < min(start[1], start[2])  # most texts begin with a consonant
    after_p = np.exp(known.after((known.sounds.index("p"),)))
    assert after_p.sum() == pytest.approx(1.0) and after_p.argmax() == 0  # a is what follows p
    unmet = np.exp(known.after((1, 1, 1, 2, 2, 1)))  # a history never met falls back on the longest part of it that was
    assert unmet == pytest.approx(np.exp(known.after((2, 2, 1)))) and unmet.argmax() == 0


def test_a_sound_set_apart_in_a_text_is_one_sound_where_the_alphabet_reads_it_as_one() -> None:
    assert writing.Known(("k a ts", "ts a k")).sounds == ("a", "k", "t͡s")
    assert writing.Known(("kats", "taka sa")).sounds == ("a", "k", "s", "t")
    assert writing.Known(("m aj n", "n a j")).sounds == ("a", "aj", "j", "m", "n")  # a diphthong the reader was fitted on as a unit


def test_a_known_language_asks_for_sounds_and_a_history_it_can_hold() -> None:
    with pytest.raises(ValueError):
        writing.Known(("",))
    with pytest.raises(ValueError):
        writing.Known(TEXTS, history=8)


def test_the_search_writes_what_the_steps_say_and_the_language_settles_what_they_leave_open() -> None:
    known = writing.Known(TEXTS)
    sure, open_ = np.log(np.array([0.02, 0.02, 0.94, 0.02])), np.log(np.array([0.04, 0.02, 0.47, 0.47]))
    quiet = np.log(np.array([0.9, 0.04, 0.03, 0.03]))
    said_a = np.log(np.array([0.02, 0.94, 0.02, 0.02]))
    # p, a, then a step that is as much p as t, then a: the texts have "pata" and "papa", never a sound doubled
    assert writing._searched(np.stack([sure, quiet, said_a, quiet, open_, quiet, said_a]), known) in ((1, 0, 1, 0), (1, 0, 2, 0))
    twice = np.stack([sure, sure, said_a, said_a])
    assert writing._searched(twice, known) == (1, 0)  # equal neighbours are one sound


def test_the_kernel_writes_speech_down_in_a_language_known_by_its_texts() -> None:
    wave = made()
    texts = ("a t a", "t a", "a t")
    known = through(kernel(), Workspace(), budget=4)(Request(KNOWN.type(), ((seq_type(IPA.type()), texts),), required=frozenset({0}))).value
    assert known.sounds == ("a", "t")
    text = through(kernel(), Workspace(), budget=4)(Request(IPA.type(), ((WAVE.type(), wave), (KNOWN.type(), known)), required=frozenset({0, 1}))).value
    assert set(text.split()) <= {"a", "t"}
    assert tuple(text.split()) == writing.written_knowing(wave, known)
