"""A listener for speech sounds: frames that keep a phone alike across speakers, how unlike two stretches are, how a
fresh stretch reads given a few that someone pointed at, and what to do when the reading is unsure."""
from __future__ import annotations

from typing import Any

import numpy as np
from nca.abi import Contract, Manifest
from nca.objects import Composite, Constructor, Primitive, Ref, Store

from .acting import Situation, choose
from .comparing import stressed, sung, unlikeness, warped
from .finding import Found, find
from .hearing import between, heard, melody, sounding
from .reading import Reader, Reading

__all__ = ["ACT", "APART", "COMPARE", "FIND", "HEARD", "INTONE", "LISTEN", "MELODY", "PAIR", "PLACE", "POINTED", "READ",
           "READING", "SITUATION", "SOUGHT", "STEP", "WAVE", "Act", "Compare", "Find", "Found", "Intone", "Listen", "Read",
           "Reader", "Reading", "Situation", "between", "choose", "contribute", "find", "heard", "melody", "sounding", "stressed",
           "sung", "unlikeness", "warped"]

WAVE = Constructor("phonetics.waveform-16k", "1", 0, "Finite mono samples at 16 kHz, between -1 and 1.")
HEARD = Constructor("phonetics.heard-frames", "2", 0,
                    "One unit-length row of 320 numbers every 10 ms: what two listeners keep of the sound, side by side.")
MELODY = Constructor("phonetics.melody", "1", 0,
                     "Three numbers every 10 ms, in step with the heard rows: the pitch of the voice in octaves above "
                     "the median of the stretch, 1 where a pitch was found, and the loudness in bels below the loudest "
                     "frame.")
PAIR = Constructor("phonetics.heard-pair", "1", 0, "Two heard stretches to compare.")
APART = Constructor("phonetics.unlikeness", "1", 0,
                    "Mean cosine distance along the best alignment of two heard stretches: 0 alike, 2 opposite.")
POINTED = Constructor("phonetics.pointed-and-fresh", "1", 0,
                      "A reader holding the heard stretches pointed at so far, one or more hearings of a fresh "
                      "utterance, and optionally the melody of each hearing.")
READING = Constructor("phonetics.reading", "1", 0,
                      "The thing chosen, the margin of its score over the runner-up, and whether two readings still fit.")
SITUATION = Constructor("phonetics.situation", "1", 0,
                        "A reading, the hearings still to be had, the utterances still to come, and what a hearing "
                        "and a question cost.")
STEP = Constructor("phonetics.next-step", "1", 0, "One of: answer, hear again, ask.")
SOUGHT = Constructor("phonetics.examples-and-longer-stretch", "1", 0,
                     "Heard examples of one sound, and a longer heard stretch to look for it in.")
PLACE = Constructor("phonetics.found-place", "1", 0,
                    "The rows that hold the sound, how unlike the nearest example they are, and the spread of the "
                    "start and of the end over the examples that agree on the place.")
LISTEN = Manifest("phonetics/listen", "1", Contract((WAVE.type(),), HEARD.type()))
INTONE = Manifest("phonetics/intone", "1", Contract((WAVE.type(),), MELODY.type()))
COMPARE = Manifest("phonetics/compare", "1", Contract((PAIR.type(),), APART.type()))
READ = Manifest("phonetics/read", "1", Contract((POINTED.type(),), READING.type()))
ACT = Manifest("phonetics/act", "1", Contract((SITUATION.type(),), STEP.type()))
FIND = Manifest("phonetics/find", "1", Contract((SOUGHT.type(),), PLACE.type()))


class Listen:
    manifest = LISTEN

    def invoke(self, waveform: Any) -> np.ndarray:
        return heard(waveform)


class Intone:
    manifest = INTONE

    def invoke(self, waveform: Any) -> np.ndarray:
        return melody(waveform)


class Compare:
    manifest = COMPARE

    def invoke(self, pair: tuple[np.ndarray, np.ndarray]) -> float:
        return unlikeness(pair)


class Read:
    manifest = READ

    def invoke(self, given: tuple[Any, ...]) -> Reading:
        reader, hearings, *tunes = given
        return reader.read(list(hearings), list(tunes[0]) if tunes else None)


class Act:
    manifest = ACT

    def invoke(self, situation: Situation) -> str:
        return choose(situation)


class Find:
    manifest = FIND

    def invoke(self, given: tuple[tuple[np.ndarray, ...], np.ndarray]) -> Found:
        return find(given)


def contribute(store: Store) -> Ref:
    items = (WAVE, HEARD, MELODY, PAIR, APART, POINTED, READING, SITUATION, STEP, SOUGHT, PLACE,
             *(Primitive(kind.manifest, f"{__name__}:{kind.__name__}", {}) for kind in (Listen, Intone, Compare, Read, Act, Find)))
    return store.put(Composite("phonetics", "7", tuple(store.put(item) for item in items)))
