"""The reader's pass by its arrays: a reader of the bands alone, and one whose recurrent steps keep a memory."""
from __future__ import annotations

import numpy as np

from nca_phonetics import writing
from nca_phonetics.hearing import _swept_long


def _gate(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def test_a_pass_with_a_memory_follows_its_four_gates() -> None:
    lot = np.random.default_rng(0)
    wide, given = 3, lot.normal(size=(5, 2)).astype(np.float32)
    kept = {"a.in": lot.normal(size=(4 * wide, 2)).astype(np.float32), "a.in_bias": lot.normal(size=4 * wide).astype(np.float32),
            "a.state": lot.normal(size=(4 * wide, wide)).astype(np.float32), "a.state_bias": lot.normal(size=4 * wide).astype(np.float32)}
    state, memory, wanted = np.zeros(wide), np.zeros(wide), []
    for frame in given:  # the steps written out: let in, keep, what is new, let out
        total = kept["a.in"] @ frame + kept["a.in_bias"] + kept["a.state"] @ state + kept["a.state_bias"]
        memory = _gate(total[wide:2 * wide]) * memory + _gate(total[:wide]) * np.tanh(total[2 * wide:3 * wide])
        state = _gate(total[3 * wide:]) * np.tanh(memory)
        wanted.append(state)
    assert np.allclose(_swept_long(given, kept, "a", False), np.array(wanted), atol=1e-5)
    assert np.allclose(_swept_long(given[::-1], kept, "a", True)[::-1], np.array(wanted), atol=1e-5)  # backwards is the same pass from the end


def test_a_reader_of_the_bands_alone_is_known_by_its_first_step() -> None:
    lot = np.random.default_rng(1)
    bands, wide, terms = 4, 3, 2
    kept = {"front0": lot.normal(size=(wide, 5 * bands)), "front0_bias": np.zeros(wide), "front1": lot.normal(size=(wide, 5 * wide)),
            "front1_bias": np.zeros(wide), "names": lot.normal(size=(1 + terms, 2 * wide)), "names_bias": np.zeros(1 + terms)}
    for way in ("forth", "back"):
        kept |= {f"along0.{way}.in": lot.normal(size=(4 * wide, wide)), f"along0.{way}.in_bias": np.zeros(4 * wide),
                 f"along0.{way}.state": lot.normal(size=(4 * wide, wide)), f"along0.{way}.state_bias": np.zeros(4 * wide)}
    kept = {name: value.astype(np.float32) for name, value in kept.items()}
    scores = writing._scored(lot.normal(size=(10, bands)).astype(np.float32), kept)
    assert scores.shape == (5, 1 + terms) and np.isfinite(scores).all()  # a row every other frame: nothing, then each term
