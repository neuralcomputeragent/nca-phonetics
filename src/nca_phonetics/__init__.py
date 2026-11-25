"""A listener for speech sounds: frames that keep a phone alike across speakers, and how unlike two stretches are."""
from __future__ import annotations

from typing import Any

import numpy as np
from nca.abi import Contract, Manifest
from nca.objects import Composite, Constructor, Primitive, Ref, Store

from .comparing import unlikeness, warped
from .hearing import heard, sounding

__all__ = ["APART", "COMPARE", "HEARD", "LISTEN", "PAIR", "WAVE", "Compare", "Listen", "contribute", "heard", "sounding",
           "unlikeness", "warped"]

WAVE = Constructor("phonetics.waveform-16k", "1", 0, "Finite mono samples at 16 kHz, between -1 and 1.")
HEARD = Constructor("phonetics.heard-frames", "1", 0,
                    "One unit-length row of 64 numbers every 10 ms: what the listener keeps of the sound.")
PAIR = Constructor("phonetics.heard-pair", "1", 0, "Two heard stretches to compare.")
APART = Constructor("phonetics.unlikeness", "1", 0,
                    "Mean cosine distance along the best alignment of two heard stretches: 0 alike, 2 opposite.")
LISTEN = Manifest("phonetics/listen", "1", Contract((WAVE.type(),), HEARD.type()))
COMPARE = Manifest("phonetics/compare", "1", Contract((PAIR.type(),), APART.type()))


class Listen:
    manifest = LISTEN

    def invoke(self, waveform: Any) -> np.ndarray:
        return heard(waveform)


class Compare:
    manifest = COMPARE

    def invoke(self, pair: tuple[np.ndarray, np.ndarray]) -> float:
        return unlikeness(pair)


def contribute(store: Store) -> Ref:
    items = (WAVE, HEARD, PAIR, APART, Primitive(LISTEN, f"{__name__}:Listen", {}), Primitive(COMPARE, f"{__name__}:Compare", {}))
    return store.put(Composite("phonetics", "1", tuple(store.put(item) for item in items)))
