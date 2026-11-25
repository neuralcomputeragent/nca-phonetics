"""The listener and the comparison as registered operations, and the arithmetic they rest on."""
from __future__ import annotations

import numpy as np
import pytest
from nca.abi import Request
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import APART, HEARD, PAIR, WAVE, heard, sounding, unlikeness, warped


def voiced(seconds: float, pitch: float, seed: int = 0) -> np.ndarray:
    """A buzz with a little noise: enough for every band to vary."""
    at = np.arange(int(16000 * seconds)) / 16000.0
    wave = sum(np.sin(2 * np.pi * pitch * k * at) / k for k in range(1, 12))
    return (0.2 * wave / np.abs(wave).max() + 0.01 * np.random.default_rng(seed).standard_normal(len(at))).astype(np.float32)


def kernel() -> Kernel:
    store = Store()
    return Kernel(install(store, discover(store).resolve("nca.phonetics")))


def reference(a: np.ndarray, b: np.ndarray) -> float:
    cost = 1.0 - a @ b.T
    total = np.full((len(a) + 1, len(b) + 1), np.inf)
    steps = np.zeros((len(a) + 1, len(b) + 1), int)
    total[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            before = min((total[i - 1, j - 1], steps[i - 1, j - 1]), (total[i - 1, j], steps[i - 1, j]),
                         (total[i, j - 1], steps[i, j - 1]))
            total[i, j], steps[i, j] = before[0] + cost[i - 1, j - 1], before[1] + 1
    return float(total[-1, -1] / steps[-1, -1])


def test_listening_through_the_kernel_gives_a_unit_row_every_ten_milliseconds() -> None:
    wave = voiced(0.5, 120.0)
    request = Request(HEARD.type(), ((WAVE.type(), wave),), required=frozenset({0}))
    rows = through(kernel(), Workspace(), budget=4)(request).value
    assert rows.shape == (1 + (len(wave) - 400) // 160, 64)
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(rows, heard(wave))


def test_comparing_through_the_kernel_agrees_with_the_library() -> None:
    first, second = heard(voiced(0.3, 110.0)), heard(voiced(0.4, 210.0, seed=1))
    request = Request(APART.type(), ((PAIR.type(), (first, second)),), required=frozenset({0}))
    apart = through(kernel(), Workspace(), budget=4)(request).value
    assert apart == unlikeness((first, second)) == unlikeness((second, first))
    assert unlikeness((first, first)) < 1e-6 < apart


def test_many_pairs_at_once_match_one_pair_at_a_time() -> None:
    rng = np.random.default_rng(3)
    tracks = [rng.standard_normal((n, 8)).astype(np.float32) for n in (5, 9, 14, 7, 11, 3)]
    tracks = [t / np.linalg.norm(t, axis=1, keepdims=True) for t in tracks]
    first, second = tracks[:3] + tracks[3:], tracks[3:] + tracks[:3]
    together = warped(first, second)
    for k, (a, b) in enumerate(zip(first, second)):
        assert together[k] == pytest.approx(reference(a, b), abs=1e-5)


def test_the_same_sound_heard_twice_is_the_same() -> None:
    wave = voiced(0.4, 150.0)
    np.testing.assert_array_equal(heard(wave), heard(wave.copy()))


def test_a_padded_clip_is_cut_to_its_sound() -> None:
    wave = voiced(0.3, 130.0)
    padded = np.concatenate([np.zeros(4000, np.float32), wave, np.zeros(6000, np.float32)])
    cut = sounding(padded)
    assert len(wave) <= len(cut) <= len(wave) + 5 * 160
    np.testing.assert_array_equal(sounding(np.zeros(1600, np.float32)), np.zeros(1600, np.float32))


def test_a_sound_shorter_than_one_window_still_gives_a_row() -> None:
    assert heard(voiced(0.01, 140.0)).shape == (1, 64)


@pytest.mark.parametrize("bad", [[], [np.nan, 0.0], [[0.0, 0.1]], [2.0, 0.0]])
def test_what_is_not_a_waveform_is_refused(bad: list) -> None:
    with pytest.raises(ValueError):
        heard(bad)
