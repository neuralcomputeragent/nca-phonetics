"""From a waveform to the frames the listener keeps: one unit-length row every 10 ms."""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import as_file, files
from collections.abc import Iterable
from typing import Any

import numpy as np

RATE, WINDOW, HOP, FFT, BANDS = 16000, 400, 160, 512, 40


def _filters() -> np.ndarray:
    edges = 700.0 * (10.0 ** (np.linspace(2595.0 * np.log10(1.0 + 60.0 / 700.0),
                                          2595.0 * np.log10(1.0 + 7600.0 / 700.0), BANDS + 2) / 2595.0) - 1.0)
    bins = np.fft.rfftfreq(FFT, 1.0 / RATE)
    bank = np.zeros((BANDS, len(bins)), np.float32)
    for k in range(BANDS):
        low, mid, high = edges[k:k + 3]
        bank[k] = np.clip(np.minimum((bins - low) / (mid - low), (high - bins) / (high - mid)), 0.0, None)
    return bank


BANK, HANN = _filters(), np.hanning(WINDOW).astype(np.float32)


def samples(waveform: Any) -> np.ndarray:
    wave = np.asarray(waveform, dtype=np.float32)
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all() or np.max(np.abs(wave)) > 1.0:
        raise ValueError("expected nonempty finite mono samples between -1 and 1")
    return wave


Level = tuple[np.ndarray, np.ndarray]
"""The mean and the spread of each of the forty bands over some speech."""


def _logged(wave: np.ndarray) -> np.ndarray:
    """Forty log-mel bands every 10 ms (25 ms Hann window, pre-emphasis 0.97). A stretch shorter than one window is
    padded with silence."""
    wave = np.pad(wave, (0, max(0, WINDOW - len(wave))))
    wave = np.append(wave[0], wave[1:] - 0.97 * wave[:-1])
    count = 1 + (len(wave) - WINDOW) // HOP
    at = np.arange(WINDOW)[None, :] + HOP * np.arange(count)[:, None]
    power = np.abs(np.fft.rfft(wave[at] * HANN, FFT)) ** 2
    return np.log(power @ BANK.T + 1e-6)


def level(waveforms: Iterable[Any]) -> Level:
    """The level of a speaker in a room: each band's mean and spread over all the stretches given. A stretch of a
    second or so, such as one word, is better heard by the level of all that the speaker said than by its own, which
    takes out part of what the word itself is."""
    logged = [_logged(samples(waveform)) for waveform in waveforms]
    if not logged:
        raise ValueError("expected at least one stretch of speech to take the level from")
    together = np.concatenate(logged)
    return together.mean(0), together.std(0)


def bands(wave: np.ndarray, level: Level | None = None) -> np.ndarray:
    """The forty log-mel bands every 10 ms, each given zero mean and unit variance: over the stretch itself, or by
    the ``level`` given."""
    logged = _logged(wave)
    mean, spread = (logged.mean(0), logged.std(0)) if level is None else level
    return ((logged - mean) / (spread + 1e-5)).astype(np.float32)


def sounding(waveform: Any, below: float = 50.0, margin: int = 2) -> np.ndarray:
    """The stretch of a padded clip that holds sound: from the first to the last 10 ms step within ``below`` decibels
    of the loudest, with ``margin`` steps kept on either side. A clip with no sound is returned whole."""
    wave = samples(waveform)
    count = len(wave) // HOP
    loud = np.sqrt((wave[:count * HOP].reshape(count, HOP) ** 2).mean(1)) if count else np.zeros(0)
    if not count or loud.max() == 0.0:
        return wave
    heard = np.flatnonzero(loud > loud.max() * 10.0 ** (-below / 20.0))
    return wave[max(0, heard[0] - margin) * HOP:min(count, heard[-1] + 1 + margin) * HOP]


LOWEST, HIGHEST, SPAN, CLEAR, QUIET, HIGHER, FAINTEST = 60.0, 400.0, 640, 0.5, 1e-3, 0.03, -4.0
LAGS = np.arange(int(RATE / HIGHEST), int(RATE / LOWEST) + 1)
TAPER = np.hanning(SPAN).astype(np.float32)
TAPERED = np.correlate(TAPER, TAPER, "full")[SPAN - 1:][LAGS] / float(TAPER @ TAPER)


def melody(waveform: Any) -> np.ndarray:
    """The pitch and loudness of the voice every 10 ms, in step with the heard rows: three columns, the fundamental
    frequency in octaves above the median of the stretch given, 1 where a pitch was found (0 and 0 where not), and
    the frame's power in bels below the loudest frame, no lower than -4. The frequency is the best peak, from 60 to
    400 Hz and within an octave of the median, of the autocorrelation of a 40 ms window with the window's own
    autocorrelation divided out; a frame has a pitch when that peak is at least half the frame's power and the
    frame is within 30 dB of the loudest."""
    wave = samples(waveform)
    wave = np.pad(wave, (0, max(0, WINDOW - len(wave))))
    count = 1 + (len(wave) - WINDOW) // HOP
    padded = np.pad(wave, ((SPAN - WINDOW) // 2, SPAN))
    cut = padded[np.arange(SPAN)[None, :] + HOP * np.arange(count)[:, None]]
    cut = (cut - cut.mean(1, keepdims=True)) * TAPER
    own = np.fft.irfft(np.abs(np.fft.rfft(cut, 2 * SPAN)) ** 2)[:, :SPAN]
    strength = own[:, LAGS] / (own[:, :1] * TAPERED + 1e-12)
    favoured = strength - HIGHER * np.log2(LAGS / LAGS[0])  # of two equal peaks the shorter period is the pitch
    voiced = (strength.max(1) >= CLEAR) & (own[:, 0] > QUIET * own[:, 0].max())
    out = np.zeros((count, 3), np.float32)
    out[:, 2] = np.maximum(np.log10(own[:, 0] / max(float(own[:, 0].max()), 1e-12) + 1e-12), FAINTEST)
    if not voiced.any():
        return out
    middle = np.median(np.log2(RATE / LAGS[favoured[voiced].argmax(1)]))
    near = np.abs(np.log2(RATE / LAGS) - middle) < 0.95
    best = np.where(near, favoured, -np.inf).argmax(1)
    voiced &= strength[np.arange(count), best] >= CLEAR
    if not voiced.any():
        return out
    octaves = np.log2(RATE / LAGS[best])
    out[voiced, 0] = octaves[voiced] - np.median(octaves[voiced])
    out[voiced, 1] = 1.0
    return out


def between(rows: np.ndarray, start: float, end: float) -> np.ndarray:
    """The heard rows whose windows are centred from ``start`` up to ``end`` seconds into the waveform."""
    centre = (np.arange(len(rows)) * HOP + WINDOW / 2) / RATE
    return rows[(centre >= start) & (centre < end)]


APART = (1, 2, 4, 1, 1)  # frames between the five taps of each of the near listener's convolutions


@lru_cache
def weights(name: str = "listener") -> dict[str, np.ndarray]:
    """The arrays of one of the two listeners kept here: ``listener``, which sweeps over the whole stretch in both
    directions, or ``near``, which looks 180 ms to either side of each frame."""
    with as_file(files(__package__).joinpath(name + ".npz")) as path, np.load(path) as kept:
        return {array: kept[array].astype(np.float32) for array in kept.files}


def _convolved(frames: np.ndarray, weight: np.ndarray, bias: np.ndarray, apart: int = 1) -> np.ndarray:
    """Five frames at a time, ``apart`` frames from one to the next, to each unit, then a threshold at zero; the edges
    see silence."""
    padded = np.pad(frames, ((2 * apart, 2 * apart), (0, 0)))
    windows = np.stack([padded[tap * apart:tap * apart + len(frames)] for tap in range(5)], 2)
    return np.maximum(windows.reshape(len(frames), -1) @ weight.T + bias, 0.0)


def _swept(frames: np.ndarray, kept: dict[str, np.ndarray], name: str, backwards: bool) -> np.ndarray:
    """One gated recurrent pass over the whole stretch, forwards or backwards."""
    given = frames @ kept[name + ".in"].T + kept[name + ".in_bias"]
    recur, bias, wide = kept[name + ".state"], kept[name + ".state_bias"], given.shape[1] // 3
    state, out = np.zeros(wide, np.float32), np.empty((len(frames), wide), np.float32)
    for t in range(len(frames) - 1, -1, -1) if backwards else range(len(frames)):
        own = recur @ state + bias
        gates = 1.0 / (1.0 + np.exp(np.minimum(-(given[t, :2 * wide] + own[:2 * wide]), 80.0)))  # a shut gate, without overflow
        fresh = np.tanh(given[t, 2 * wide:] + gates[:wide] * own[2 * wide:])
        state = (1.0 - gates[wide:]) * fresh + gates[wide:] * state
        out[t] = state
    return out


def _swept_long(frames: np.ndarray, kept: dict[str, np.ndarray], name: str, backwards: bool) -> np.ndarray:
    """One recurrent pass with a memory kept beside the state (four gates where ``_swept`` has three), over the whole
    stretch, forwards or backwards."""
    given = frames @ kept[name + ".in"].T + kept[name + ".in_bias"]
    recur, bias, wide = kept[name + ".state"], kept[name + ".state_bias"], given.shape[1] // 4
    state, memory, out = np.zeros(wide, np.float32), np.zeros(wide, np.float32), np.empty((len(frames), wide), np.float32)
    for t in range(len(frames) - 1, -1, -1) if backwards else range(len(frames)):
        total = given[t] + recur @ state + bias
        gates = 1.0 / (1.0 + np.exp(np.minimum(-total, 80.0)))  # a shut gate, without overflow
        memory = gates[wide:2 * wide] * memory + gates[:wide] * np.tanh(total[2 * wide:3 * wide])
        state = gates[3 * wide:] * np.tanh(memory)
        out[t] = state
    return out


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-8)


def _whole(frames: np.ndarray) -> np.ndarray:
    """What the listener that sweeps over the whole stretch keeps: 64 numbers a frame."""
    kept = weights()
    for name in ("front0", "front1"):
        frames = _convolved(frames, kept[name], kept[name + "_bias"])
    for layer in ("along0", "along1"):
        frames = np.concatenate([_swept(frames, kept, layer + ".forth", False), _swept(frames, kept, layer + ".back", True)], 1)
    return frames @ kept["neck"].T + kept["neck_bias"]


def _near(frames: np.ndarray) -> np.ndarray:
    """What the listener that looks 180 ms to either side of a frame keeps: 256 numbers a frame, none below zero."""
    kept = weights("near")
    for step, apart in enumerate(APART):
        frames = _convolved(frames, kept[f"step{step}"], kept[f"step{step}_bias"], apart)
    return np.maximum(frames @ kept["last"].T + kept["last_bias"], 0.0)


def heard(waveform: Any) -> np.ndarray:
    """A waveform at 16 kHz to one unit-length row of 320 numbers every 10 ms: what each of two listeners keeps, 64 and
    256 numbers, each brought to the same length, so that the cosine of two rows is the mean of the two listeners'."""
    frames = bands(samples(waveform))
    return np.concatenate([_unit(_whole(frames)), _unit(_near(frames))], 1) / np.sqrt(np.float32(2.0))


def _chances(scores: np.ndarray) -> np.ndarray:
    """The root of each row's chances over the symbols scored: a row of unit length."""
    chances = np.exp(scores - scores.max(1, keepdims=True))
    return np.sqrt(chances / chances.sum(1, keepdims=True))


def named(waveform: Any) -> np.ndarray:
    """A waveform at 16 kHz to one unit-length row every 10 ms of what the two listeners take the sound to be: the
    root of each one's chances over the phone symbols it was fitted to name (84 and 133), side by side. It keeps
    what the listeners can name and drops the rest of the sound, which tells two phones apart across voices better
    than the heard rows and teaches a new word worse."""
    frames = bands(samples(waveform))
    first, second = weights(), weights("near")
    whole = np.maximum(np.maximum(_whole(frames), 0.0) @ first["names0"].T + first["names0_bias"], 0.0) @ first["names1"].T + first["names1_bias"]
    near = _near(frames) @ second["names"].T + second["names_bias"]
    return np.concatenate([_chances(whole), _chances(near)], 1) / np.sqrt(np.float32(2.0))
