"""Telling two sounds apart from a few tokens, and asking another installed expert to say one again while unsure."""
from __future__ import annotations

import numpy as np
import pytest
from nca.abi import Contract, Manifest, Request
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import AGAIN, MARKED, TOKENS, TOLD, Tokens, Told, named, told
from nca_phonetics.telling import BASE, FIRST, FRESH, RISE, SECOND, SURE, wanted


def buzz(pitch: float, seed: int, seconds: float) -> np.ndarray:
    at = np.arange(int(16000 * seconds)) / 16000.0
    wave = sum(np.sin(2 * np.pi * pitch * k * at) / k for k in range(1, 12))
    return (0.2 * wave / np.abs(wave).max() + 0.01 * np.random.default_rng(seed).standard_normal(len(at))).astype(np.float32)


def hiss(seed: int, seconds: float) -> np.ndarray:
    noise = np.random.default_rng(seed).standard_normal(int(16000 * seconds))
    return (0.05 * np.diff(noise, prepend=0.0)).clip(-1, 1).astype(np.float32)


def said(kind: int, seed: int, pitch: float = 120.0) -> np.ndarray:
    """Two sounds that differ in their order alone: a buzz then a hiss, or the hiss first."""
    parts = [buzz(pitch, seed, 0.2), hiss(seed, 0.2)]
    return np.concatenate(parts if kind == FIRST else parts[::-1])


class Speaker:
    """Stands for whoever can say a sound again: gives the next token of the kind asked for, marked as a whole."""

    manifest = Manifest("telling-test/say-again", "1", Contract((AGAIN.type(),), MARKED.type()))

    def __init__(self) -> None:
        self.asked: list[tuple[int, int]] = []

    def invoke(self, asked: tuple[int, int]) -> tuple[np.ndarray, float, float]:
        self.asked.append(asked)
        which, count = asked
        wave = said(FIRST if which == FRESH else which, 100 * which + count, 170.0 if which == FRESH else 120.0)
        return wave, 0.0, len(wave) / 16000.0


def through_the_kernel(tokens: Tokens) -> tuple[Told, list[tuple[int, int]]]:
    store, speaker = Store(), Speaker()
    kernel = Kernel([*install(store, discover(store).resolve("nca.phonetics")), speaker])
    request = Request(TOLD.type(), ((TOKENS.type(), tokens),), required=frozenset({0}))
    return through(kernel, Workspace(), budget=16)(request).value, speaker.asked


def test_the_nearer_kind_is_chosen_and_more_tokens_make_the_same_lead_surer() -> None:
    first, second = [named(said(FIRST, k)) for k in range(3)], [named(said(SECOND, k)) for k in range(3)]
    for kind in (FIRST, SECOND):
        fresh = named(said(kind, 9, 170.0))
        one, three = told(first[:1], second[:1], [fresh]), told(first, second, [fresh])
        assert one.choice == three.choice == kind
        assert one.heard == (1, 1, 1) and three.heard == (3, 3, 1)
        assert 0.5 <= one.chance <= 1.0 and three.chance == pytest.approx(1.0 / (1.0 + np.exp(-(RISE * 4 + BASE) * three.lead)))
    with pytest.raises(ValueError):
        told(first, [], [fresh])


def test_the_fresh_sound_is_asked_for_first_then_one_of_each_kind_in_turn() -> None:
    heard_so_far, order = (1, 1, 1), []
    while (which := wanted(heard_so_far, (9, 9, 9))) is not None:
        order.append(which)
        heard_so_far = tuple(count + (kind == which) for kind, count in enumerate(heard_so_far))
    assert order == [FRESH, FIRST, SECOND, FRESH, FIRST, SECOND] and heard_so_far == (3, 3, 3)
    assert wanted((1, 1, 1), (2, 2, 0)) == FIRST and wanted((1, 1, 1), (0, 2, 2)) == FRESH
    assert wanted((1, 1, 2), (0, 2, 1)) == FRESH and wanted((2, 1, 1), (1, 0, 0)) is None


def test_one_request_answers_at_once_when_sure_and_asks_the_speaker_when_not() -> None:
    first, second = (named(said(FIRST, 0)),), (named(said(SECOND, 0)),)
    clear = named(said(FIRST, 9, 170.0))
    sure, asked = through_the_kernel(Tokens(first, second, (clear,), (2, 2, 2)))
    assert sure == told(first, second, [clear]) and sure.chance >= SURE and asked == []
    murky = named((0.5 * said(FIRST, 9, 170.0) + 0.5 * said(SECOND, 9, 170.0)).astype(np.float32))
    alone = told(first, second, [murky])
    assert alone.chance < SURE
    kept, asked = through_the_kernel(Tokens(first, second, (murky,), (0, 0, 0)))
    assert kept == alone and asked == []  # nobody may be asked: the answer stands as it is
    helped, asked = through_the_kernel(Tokens(first, second, (murky,), (2, 2, 2)))
    assert asked[0] == (FRESH, 1) and helped.heard[FRESH] > 1 and sum(helped.heard) == 3 + len(asked)
    assert helped.choice == FIRST and helped.chance > alone.chance
    heard_again = [named(Speaker().invoke(ask)[0]) for ask in asked]
    kinds = [list(first), list(second), [murky]]
    for (which, _), token in zip(asked, heard_again):
        kinds[which].append(token)
    assert helped == told(*kinds)  # the request heard exactly what the speaker said, through ``name-in``
    assert through_the_kernel(Tokens(first, second, (murky,), (0, 0, 2)))[0].heard[:2] == (1, 1)
