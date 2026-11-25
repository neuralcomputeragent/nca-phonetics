"""A listener for speech sounds: frames that keep a phone alike across speakers, how unlike two stretches are, how a
fresh stretch reads given a few that someone pointed at, and what to do when the reading is unsure."""
from __future__ import annotations

from typing import Any

import numpy as np
from nca.abi import Contract, Manifest
from nca.objects import Composite, Constructor, Primitive, Ref, Store

from .acting import Situation, choose
from .comparing import unlikeness, warped
from .hearing import between, heard, sounding
from .reading import Reader, Reading

__all__ = ["ACT", "APART", "COMPARE", "HEARD", "LISTEN", "PAIR", "POINTED", "READ", "READING", "SITUATION", "STEP", "WAVE",
           "Act", "Compare", "Listen", "Read", "Reader", "Reading", "Situation", "between", "choose", "contribute", "heard",
           "sounding", "unlikeness", "warped"]

WAVE = Constructor("phonetics.waveform-16k", "1", 0, "Finite mono samples at 16 kHz, between -1 and 1.")
HEARD = Constructor("phonetics.heard-frames", "1", 0,
                    "One unit-length row of 64 numbers every 10 ms: what the listener keeps of the sound.")
PAIR = Constructor("phonetics.heard-pair", "1", 0, "Two heard stretches to compare.")
APART = Constructor("phonetics.unlikeness", "1", 0,
                    "Mean cosine distance along the best alignment of two heard stretches: 0 alike, 2 opposite.")
POINTED = Constructor("phonetics.pointed-and-fresh", "1", 0,
                      "A reader holding the heard stretches pointed at so far, and one or more hearings of a fresh "
                      "utterance.")
READING = Constructor("phonetics.reading", "1", 0,
                      "The thing chosen, the margin of its score over the runner-up, and whether two readings still fit.")
SITUATION = Constructor("phonetics.situation", "1", 0,
                        "A reading, the hearings still to be had, the utterances still to come, and what a hearing "
                        "and a question cost.")
STEP = Constructor("phonetics.next-step", "1", 0, "One of: answer, hear again, ask.")
LISTEN = Manifest("phonetics/listen", "1", Contract((WAVE.type(),), HEARD.type()))
COMPARE = Manifest("phonetics/compare", "1", Contract((PAIR.type(),), APART.type()))
READ = Manifest("phonetics/read", "1", Contract((POINTED.type(),), READING.type()))
ACT = Manifest("phonetics/act", "1", Contract((SITUATION.type(),), STEP.type()))


class Listen:
    manifest = LISTEN

    def invoke(self, waveform: Any) -> np.ndarray:
        return heard(waveform)


class Compare:
    manifest = COMPARE

    def invoke(self, pair: tuple[np.ndarray, np.ndarray]) -> float:
        return unlikeness(pair)


class Read:
    manifest = READ

    def invoke(self, given: tuple[Reader, tuple[np.ndarray, ...]]) -> Reading:
        reader, hearings = given
        return reader.read(list(hearings))


class Act:
    manifest = ACT

    def invoke(self, situation: Situation) -> str:
        return choose(situation)


def contribute(store: Store) -> Ref:
    items = (WAVE, HEARD, PAIR, APART, POINTED, READING, SITUATION, STEP,
             *(Primitive(kind.manifest, f"{__name__}:{kind.__name__}", {}) for kind in (Listen, Compare, Read, Act)))
    return store.put(Composite("phonetics", "2", tuple(store.put(item) for item in items)))
