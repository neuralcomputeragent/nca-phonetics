"""The listener, the comparison, the reader and the next step as registered operations, and the arithmetic they rest on."""
from __future__ import annotations

import numpy as np
import pytest
from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import (APART, HEARD, MELODY, PAIR, PLACE, POINTED, READING, SITUATION, SOUGHT, STEP, TAUGHT, WAVE,
                           Reader, Reading, Situation, between, find, heard, melody, sounding, stressed, sung, unlikeness,
                           warped)
from nca_phonetics.comparing import aligned, parted


def voiced(seconds: float, pitch: float, seed: int = 0) -> np.ndarray:
    """A buzz with a little noise: enough for every band to vary."""
    at = np.arange(int(16000 * seconds)) / 16000.0
    wave = sum(np.sin(2 * np.pi * pitch * k * at) / k for k in range(1, 12))
    return (0.2 * wave / np.abs(wave).max() + 0.01 * np.random.default_rng(seed).standard_normal(len(at))).astype(np.float32)


def gliding(low: float, high: float, seconds: float = 0.4) -> np.ndarray:
    """A voice whose pitch moves evenly, in octaves, from ``low`` to ``high`` hertz."""
    at = np.arange(int(16000 * seconds)) / (16000.0 * seconds)
    phase = 2 * np.pi * np.cumsum(low * (high / low) ** at) / 16000.0
    return (0.3 * sum(np.sin(k * phase) / k for k in range(1, 6))).astype(np.float32)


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
    assert rows.shape == (1 + (len(wave) - 400) // 160, 320)
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(rows[:, :64], axis=1), np.sqrt(0.5), atol=1e-5)  # each listener weighs the same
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
    assert heard(voiced(0.01, 140.0)).shape == (1, 320)


@pytest.mark.parametrize("bad", [[], [np.nan, 0.0], [[0.0, 0.1]], [2.0, 0.0]])
def test_what_is_not_a_waveform_is_refused(bad: list) -> None:
    with pytest.raises(ValueError):
        heard(bad)


def syllable(parts: tuple[np.ndarray, np.ndarray], frames: int, rng: np.random.Generator) -> np.ndarray:
    """A made-up heard stretch: one direction for its early part, another for its late part, with noise."""
    rows = np.concatenate([np.tile(parts[0], (frames, 1)), np.tile(parts[1], (frames, 1))]) + 0.3 * rng.standard_normal((2 * frames, 8))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def crossed(rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """Four kinds of stretch crossing two early parts with two late parts: (a, x), (b, x), (a, y), (b, y)."""
    a, b, x, y = rng.standard_normal((4, 8))
    return [(a, x), (b, x), (a, y), (b, y)]


def test_two_opposite_kinds_leave_the_other_two_open_and_teaching_them_closes_it() -> None:
    rng = np.random.default_rng(0)
    kinds = crossed(rng)
    reader = Reader(2)
    for k in range(6):
        reader.teach(syllable(kinds[0], 5 + k % 3, rng), 0)
        reader.teach(syllable(kinds[3], 5 + k % 2, rng), 1)
    first = [reader.read([syllable(kind, 6, rng)]) for kind in kinds]
    assert [r.choice for r in (first[0], first[3])] == [0, 1]
    assert [r.open for r in first] == [False, True, True, False]
    for _ in range(6):  # the early part decides: (b, x) goes with (b, y), (a, y) with (a, x)
        reader.teach(syllable(kinds[1], 6, rng), 1)
        reader.teach(syllable(kinds[2], 6, rng), 0)
    after = [reader.read([syllable(kind, 6, rng)]) for kind in kinds]
    assert [r.choice for r in after] == [0, 1, 0, 1]
    assert not any(r.open for r in after)


def test_reading_through_the_kernel_agrees_with_the_reader() -> None:
    rng = np.random.default_rng(1)
    kinds = crossed(rng)
    reader = Reader(2)
    for k in range(12):
        reader.teach(syllable(kinds[k % 4], 5, rng), (0, 1, 0, 1)[k % 4])
    hearings = (syllable(kinds[1], 6, rng), syllable(kinds[1], 4, rng))
    request = Request(READING.type(), ((POINTED.type(), (reader, hearings)),), required=frozenset({0}))
    got = through(kernel(), Workspace(), budget=4)(request).value
    assert got == reader.read(list(hearings))
    assert got.choice == 1 and got.margin > 0.0


def test_a_reader_refuses_to_read_before_two_things_were_pointed_at() -> None:
    reader = Reader(2)
    reader.teach(np.eye(8, dtype=np.float32)[:3], 0)
    with pytest.raises(ValueError):
        reader.read([np.eye(8, dtype=np.float32)[:3]])
    with pytest.raises(ValueError):
        reader.teach(np.eye(8, dtype=np.float32)[:3], 2)


def test_the_path_of_an_alignment_accounts_for_its_distance() -> None:
    rng = np.random.default_rng(2)
    first = [rng.standard_normal((n, 8)).astype(np.float32) for n in (5, 9, 14)]
    second = [rng.standard_normal((n, 8)).astype(np.float32) for n in (7, 4, 11)]
    first, second = ([t / np.linalg.norm(t, axis=1, keepdims=True) for t in side] for side in (first, second))
    apart, left, right, used = aligned(first, second)
    whole, early, late, pace, tune, weight = parted(first, second)
    assert not tune.any() and not weight.any()
    for k, (a, b) in enumerate(zip(first, second)):
        steps = [(left[k, s], right[k, s]) for s in range(used.shape[1]) if used[k, s]]
        assert steps[0] == (len(a) - 1, len(b) - 1) and steps[-1] == (0, 0)
        cost = [1.0 - float(a[i] @ b[j]) for i, j in steps]
        assert np.mean(cost) == pytest.approx(apart[k], abs=1e-5) == pytest.approx(whole[k], abs=1e-5)
        half = (len(steps) + 1) // 2
        assert np.mean(cost[:half]) == pytest.approx(late[k], abs=1e-5)
        assert np.mean(cost[half:]) == pytest.approx(early[k], abs=1e-5)
        assert pace[k] == pytest.approx(abs(np.log(len(a) / len(b))), abs=1e-6)


def test_a_distinction_of_length_alone_is_read_once_it_is_pointed_at() -> None:
    rng = np.random.default_rng(4)
    kind = crossed(rng)[0]
    reader = Reader(2)
    for k in range(8):
        reader.teach(syllable(kind, 4 + k % 2, rng), 0)
        reader.teach(syllable(kind, 8 + k % 2, rng), 1)
    assert [reader.read([syllable(kind, frames, rng)]).choice for frames in (4, 5, 8, 9)] == [0, 0, 1, 1]


def test_the_next_step_weighs_what_is_gained_against_what_it_costs() -> None:
    def step(margin: float, open_: bool, to_come: int = 20, left: int = 2, hearing: float = 0.03, question: float = 0.15) -> str:
        situation = Situation(Reading(0, margin, open_), left, to_come, hearing, question)
        request = Request(STEP.type(), ((SITUATION.type(), situation),), required=frozenset({0}))
        return through(kernel(), Workspace(), budget=4)(request).value

    assert step(0.9, False) == "answer"
    assert step(0.2, False) == "hear again"
    assert step(0.2, False, left=0) == "answer"
    assert step(0.2, False, hearing=0.3) == "answer"
    assert step(0.9, True) == "ask"
    assert step(0.9, True, to_come=3) == "answer"
    assert step(0.2, True, to_come=3) == "hear again"
    assert step(0.9, True, question=5.0) == "answer"


def test_rows_are_cut_by_the_time_of_their_centres() -> None:
    rows = np.arange(20, dtype=np.float32)[:, None]
    np.testing.assert_array_equal(between(rows, 0.03, 0.06)[:, 0], [2.0, 3.0, 4.0])  # centred at 12.5 ms, then every 10 ms


def test_a_sound_is_found_where_it_was_put_in_a_longer_stretch() -> None:
    rng = np.random.default_rng(4)
    kinds = crossed(rng)
    filler = rng.standard_normal((60, 8)).astype(np.float32)
    filler /= np.linalg.norm(filler, axis=1, keepdims=True)
    hidden = syllable(kinds[2], 6, rng)
    longer = np.concatenate([filler[:25], hidden, filler[25:]])
    examples = tuple(syllable(kinds[2], 5 + k % 3, rng) for k in range(6))
    request = Request(PLACE.type(), ((SOUGHT.type(), (examples, longer)),), required=frozenset({0}))
    place = through(kernel(), Workspace(), budget=4)(request).value
    assert place == find((examples, longer))
    assert 25 <= (place.first + place.last - 1) / 2 < 37  # the middle of what was found lies in what was hidden
    assert place.starts[0] <= place.first <= place.starts[1] and place.ends[0] <= place.last <= place.ends[1]
    assert place.starts[0] <= 27 and place.ends[1] >= 35  # the stated spreads come within two rows of its true edges
    with pytest.raises(ValueError):
        find(((), longer))


def test_melody_follows_a_rising_and_a_falling_voice() -> None:
    rising, falling = melody(gliding(120.0, 180.0)), melody(gliding(180.0, 120.0))
    assert len(rising) == len(heard(gliding(120.0, 180.0)))
    for tune, moved in ((rising, np.log2(1.5)), (falling, -np.log2(1.5))):
        pitch = tune[tune[:, 1] > 0, 0]
        assert len(pitch) > 0.8 * len(tune)
        assert np.median(pitch[-5:]) - np.median(pitch[:5]) == pytest.approx(0.85 * moved, abs=0.1)
    elsewhere = melody(gliding(200.0, 300.0, 0.3))  # the same rise by a higher and quicker voice
    assert sung([rising], [elsewhere])[0] < 0.05 < 0.2 < sung([rising], [falling])[0]
    assert sung([rising], [None])[0] == 0.0
    assert not melody(np.zeros(4000, np.float32))[:, :2].any()
    swelling = melody(gliding(150.0, 150.0) * np.linspace(0.05, 1.0, 6400, dtype=np.float32))
    fading = melody(gliding(150.0, 150.0) * np.linspace(1.0, 0.05, 6400, dtype=np.float32))
    assert swelling[2, 2] < swelling[-3, 2] and swelling[:, 2].max() == 0.0
    assert stressed([swelling], [fading])[0] > 0.5 > 0.1 > stressed([swelling], [swelling[::2]])[0]


def test_intoning_through_the_kernel_agrees_with_the_library() -> None:
    wave = gliding(140.0, 100.0)
    request = Request(MELODY.type(), ((WAVE.type(), wave),), required=frozenset({0}))
    np.testing.assert_array_equal(through(kernel(), Workspace(), budget=4)(request).value, melody(wave))


def test_a_distinction_of_melody_alone_is_read_once_it_is_pointed_at() -> None:
    rng = np.random.default_rng(5)
    kind = crossed(rng)[0]
    reader = Reader(2)
    for k in range(6):
        low = 100.0 + 15.0 * k
        reader.teach(syllable(kind, 5, rng), 0, melody(gliding(low, 1.5 * low)))
        reader.teach(syllable(kind, 5, rng), 1, melody(gliding(1.5 * low, low)))
    fresh = syllable(kind, 5, rng)
    assert reader.read([fresh], [melody(gliding(130.0, 195.0, 0.3))]).choice == 0
    assert reader.read([fresh], [melody(gliding(195.0, 130.0, 0.3))]).choice == 1
    request = Request(READING.type(), ((POINTED.type(), (reader, (fresh,), (melody(gliding(195.0, 130.0, 0.3)),))),), required=frozenset({0}))
    assert through(kernel(), Workspace(), budget=4)(request).value.choice == 1


def test_the_kernel_plans_from_a_waveform_to_what_a_taught_word_stands_for() -> None:
    reader = Reader(2)
    for point, pitch in enumerate((110.0, 220.0)):
        for seed in range(2):
            reader.teach(heard(voiced(0.3, pitch, seed)), point)
    things = ("the first thing", "the second thing")
    fresh = voiced(0.3, 220.0, seed=7)
    request = Request("made.thing", ((WAVE.type(), fresh), (TAUGHT.type(), reader), (seq_type("made.thing"), things)),
                      required=frozenset({0, 1, 2}))
    assert through(kernel(), Workspace(), budget=6)(request).value == things[reader.read([heard(fresh)]).choice]
    reading = through(kernel(), Workspace(), budget=6)(Request(READING.type(), ((WAVE.type(), fresh), (TAUGHT.type(), reader)),
                                                               required=frozenset({0, 1}))).value
    assert reading == reader.read([heard(fresh)])


def test_what_is_overheard_counts_beside_what_was_pointed_at() -> None:
    rng = np.random.default_rng(11)
    kinds = rng.standard_normal((2, 8))

    def said(kind: int, noise: float) -> np.ndarray:
        rows = np.tile(kinds[kind], (10, 1)) + noise * rng.standard_normal((10, 8))
        return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)

    reader = Reader(2)
    reader.overhear(said(0, 0.4))  # nothing can be read before two things have been pointed at
    with pytest.raises(ValueError):
        reader.read([said(0, 0.4)])
    for kind in (0, 1):
        reader.teach(said(kind, 0.4), kind)
    told = [reader.read([said(kind, 1.5)]) for kind in (0, 1) for _ in range(20)]
    for kind in (0, 1) * 6:
        reader.overhear(said(kind, 0.4))
    before = (len(reader.heard), list(reader.points))
    with_more = [reader.read([said(kind, 1.5)]) for kind in (0, 1) for _ in range(20)]
    assert (len(reader.heard), list(reader.points)) == before  # reading leaves the reader as it was
    truth = [kind for kind in (0, 1) for _ in range(20)]
    right = [sum(got.choice == kind for got, kind in zip(readings, truth)) for readings in (told, with_more)]
    assert right[1] >= right[0] and right[1] >= 36
