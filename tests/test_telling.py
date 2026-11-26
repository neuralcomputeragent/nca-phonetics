"""Telling two sounds apart from a few tokens, and asking another installed expert to say one again while unsure."""
from __future__ import annotations

import numpy as np
import pytest
from nca.abi import Contract, Manifest, Request
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.asking import Askings, Sureness
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import AGAIN, MARKED, TOKENS, TOLD, Tell, Tokens, Told, named, told
from nca_phonetics.telling import FIRST, FRESH, SECOND, SHARP, SHRINK, Measured, fit, fitted, read, worth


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


def through_the_kernel(tokens: Tokens, teller: Tell | None = None) -> tuple[Told, list[tuple[int, int]]]:
    """One request to a kernel holding the installed package and a speaker; ``teller`` takes the installed one's place."""
    store, speaker = Store(), Speaker()
    installed = install(store, discover(store).resolve("nca.phonetics"))
    if teller is not None:
        installed = [module for module in installed if module.manifest.module_id != Tell.manifest.module_id] + [teller]
    kernel = Kernel([*installed, speaker])
    request = Request(TOLD.type(), ((TOKENS.type(), tokens),), required=frozenset({0}))
    return through(kernel, Workspace(), budget=16)(request).value, speaker.asked


def test_the_nearer_kind_is_chosen_and_the_chance_is_the_kernels_calibrated_reading() -> None:
    first, second = [named(said(FIRST, k)) for k in range(3)], [named(said(SECOND, k)) for k in range(3)]
    for kind in (FIRST, SECOND):
        fresh = named(said(kind, 9, 170.0))
        one, three = told(first[:1], second[:1], [fresh]), told(first, second, [fresh])
        assert one.choice == three.choice == kind
        assert one.heard == (1, 1, 1) and three.heard == (3, 3, 1)
        assert 0.5 <= one.chance <= 1.0 and 0.5 <= three.chance <= 1.0
    with pytest.raises(ValueError):
        told(first, [], [fresh])
    reader = fitted()[0]
    for heard in ((1, 1, 1), (2, 1, 3), (3, 3, 3)):
        for near, far in ((0.30, 0.34), (0.50, 0.44), (0.45, 0.45)):
            apart = Measured(near, far, heard)
            temperature = reader.readers[reader.group(apart)].rung.temperature()
            assert read(apart).chance == pytest.approx(1.0 / (1.0 + np.exp(-SHARP * abs(apart.lead) / temperature)))
            assert read(apart).choice == int(far < near)
    # the same lead is surer from more tokens, and surer between distant sounds than between near ones
    assert read(Measured(0.40, 0.44, (3, 3, 3))).chance > read(Measured(0.40, 0.44, (1, 1, 1))).chance
    assert read(Measured(0.50, 0.55, (1, 1, 1))).chance > read(Measured(0.30, 0.33, (1, 1, 1))).chance
    assert 0.5 <= read(Measured(0.40, 0.44, (4, 4, 4))).chance < 1.0  # counts no rung was fitted for: read by the bare scores


def test_a_dearer_asking_is_made_less_often_and_never_where_nothing_was_recorded() -> None:
    unsure, places = [0.55, 0.65, 0.75, 0.85, 0.95], [(1, 1, 1), (2, 1, 1), (1, 1, 2), (2, 2, 2), (3, 3, 2)]
    made = []
    for charge in (0.0, 0.02, 0.1, 1.0):
        table = worth(charge)
        made.append(sum(value > chance for place in places for chance in unsure for which in (FIRST, SECOND, FRESH)
                        if (value := table.of(place, chance, which)) is not None))
    assert made[0] > made[1] > made[2] > made[3] == 0
    assert all(worth(0.0).of((3, 3, 3), chance, which) is None for chance in unsure for which in (FIRST, SECOND, FRESH))
    assert worth(0.02).of((1, 1, 1), 0.6, FRESH) > 0.6  # an unsure answer from one token of each: hearing again is worth more


def test_fitting_gives_temperatures_and_a_record_the_kernel_can_read() -> None:
    rng = np.random.default_rng(0)
    near, far = rng.uniform(0.25, 0.5, (400, 3, 3)), rng.uniform(0.3, 0.6, (400, 3, 3))
    kept = fit(np.stack([near, far]), levels=2, bands=20, each=200)
    assert kept["cuts"].shape == (1,) and kept["temperatures"].shape == (3, 3, 3, 2) and (kept["temperatures"] > 0).all()
    assert kept["counts"].shape == (3, 3, 3, 3, 20, 20) and kept["counts"].sum() == 400 * 54
    assert not kept["counts"][2, 0, 0, FIRST].any() and kept["counts"][0, 0, 0, FRESH].sum() == 400
    record = Askings(20, {((1, 1, 1), FRESH, (1, 1, 2)): kept["counts"][0, 0, 0, FRESH]})
    assert record.worth(0.0).of((1, 1, 1), 0.52, FRESH) is not None


def test_one_request_answers_at_once_when_sure_and_asks_the_speaker_when_not() -> None:
    first, second = (named(said(FIRST, 0)),), (named(said(SECOND, 0)),)
    clear = named(said(FIRST, 9, 170.0))
    murky = named((0.5 * said(FIRST, 9, 170.0) + 0.5 * said(SECOND, 9, 170.0)).astype(np.float32))
    alone = told(first, second, [murky])
    assert alone.chance < told(first, second, [clear]).chance
    kept, asked = through_the_kernel(Tokens(first, second, (murky,), (0, 0, 0)))
    assert kept == alone and asked == []  # nobody may be asked: the answer stands as it is
    dear, asked = through_the_kernel(Tokens(first, second, (murky,), (2, 2, 2), charge=1.0))
    assert dear == alone and asked == []  # an asking that costs all a right answer is worth is never made
    helped, asked = through_the_kernel(Tokens(first, second, (murky,), (2, 2, 2), charge=0.0))
    assert asked and sum(helped.heard) == 3 + len(asked)
    assert all(count == 1 + sum(which == kind for kind, _ in asked[:place])
               for place, (which, count) in enumerate(asked))  # each asking says how many of that sound were heard
    heard_again = [named(Speaker().invoke(ask)[0]) for ask in asked]
    kinds = [list(first), list(second), [murky]]
    for (which, _), token in zip(asked, heard_again):
        kinds[which].append(token)
    assert helped == told(*kinds)  # the request heard exactly what the speaker said, through ``name-in``
    fewer, asked_dearer = through_the_kernel(Tokens(first, second, (murky,), (2, 2, 2), charge=0.1))
    assert len(asked_dearer) <= len(asked) and sum(fewer.heard) == 3 + len(asked_dearer)
    only_fresh, asked = through_the_kernel(Tokens(first, second, (murky,), (0, 0, 2), charge=0.0))
    assert only_fresh.heard[:2] == (1, 1) and all(which == FRESH for which, _ in asked)
    with pytest.raises(ValueError):
        worth(1.5)


def test_a_teller_handed_a_sureness_learns_from_its_own_askings_how_sure_to_be() -> None:
    first, second = (named(said(FIRST, 0)),), (named(said(SECOND, 0)),)
    murky = named((0.5 * said(FIRST, 9, 170.0) + 0.5 * said(SECOND, 9, 170.0)).astype(np.float32))
    shipped, _ = through_the_kernel(Tokens(first, second, (murky,), (0, 0, 0)))
    fresh = Sureness(SHRINK)
    same, _ = through_the_kernel(Tokens(first, second, (murky,), (0, 0, 0)), Tell(fresh))
    assert same == shipped  # nothing asked yet, nothing learned: it states what the shipped teller states
    helped, asked = through_the_kernel(Tokens(first, second, (murky,), (2, 2, 2), charge=0.0), Tell(fresh))
    assert asked and len(fresh.before) == len(asked)  # each asking served is kept: the chance of the answer held, before and after
    modest = Sureness(SHRINK, errors=0.0)  # held against no error, so that six askings suffice
    # a true chance of 0.75 that an asking takes to 0.95 two times in three and to 0.35 otherwise, stated with its
    # odds to the power 0.625: too modest, and the stated chance of the answer held rises in the mean
    for before, after in ((0.665, 0.863), (0.665, 0.863), (0.665, 0.404)) * 2:
        modest.note(before, after)
    assert modest.power() == pytest.approx(0.625, abs=0.02)
    surer, _ = through_the_kernel(Tokens(first, second, (murky,), (0, 0, 0)), Tell(modest))
    assert surer.choice == shipped.choice and surer.chance > shipped.chance
