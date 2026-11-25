"""From a waveform to the frames the listener keeps: one unit-length row every 10 ms."""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import as_file, files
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


def bands(wave: np.ndarray) -> np.ndarray:
    """Forty log-mel bands every 10 ms (25 ms Hann window, pre-emphasis 0.97), each band given zero mean and unit
    variance over the stretch. A stretch shorter than one window is padded with silence."""
    wave = np.pad(wave, (0, max(0, WINDOW - len(wave))))
    wave = np.append(wave[0], wave[1:] - 0.97 * wave[:-1])
    count = 1 + (len(wave) - WINDOW) // HOP
    at = np.arange(WINDOW)[None, :] + HOP * np.arange(count)[:, None]
    power = np.abs(np.fft.rfft(wave[at] * HANN, FFT)) ** 2
    logged = np.log(power @ BANK.T + 1e-6)
    return ((logged - logged.mean(0)) / (logged.std(0) + 1e-5)).astype(np.float32)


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


def between(rows: np.ndarray, start: float, end: float) -> np.ndarray:
    """The heard rows whose windows are centred from ``start`` up to ``end`` seconds into the waveform."""
    centre = (np.arange(len(rows)) * HOP + WINDOW / 2) / RATE
    return rows[(centre >= start) & (centre < end)]


@lru_cache
def weights() -> dict[str, np.ndarray]:
    with as_file(files(__package__).joinpath("listener.npz")) as path, np.load(path) as kept:
        return {name: kept[name].astype(np.float32) for name in kept.files}


def _convolved(frames: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Five frames at a time to each unit, then a threshold at zero; the edges see silence."""
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(frames, ((2, 2), (0, 0))), 5, axis=0)
    return np.maximum(windows.reshape(len(frames), -1) @ weight.T + bias, 0.0)


def _swept(frames: np.ndarray, kept: dict[str, np.ndarray], name: str, backwards: bool) -> np.ndarray:
    """One gated recurrent pass over the whole stretch, forwards or backwards."""
    given = frames @ kept[name + ".in"].T + kept[name + ".in_bias"]
    recur, bias, wide = kept[name + ".state"], kept[name + ".state_bias"], given.shape[1] // 3
    state, out = np.zeros(wide, np.float32), np.empty((len(frames), wide), np.float32)
    for t in range(len(frames) - 1, -1, -1) if backwards else range(len(frames)):
        own = recur @ state + bias
        gates = 1.0 / (1.0 + np.exp(-(given[t, :2 * wide] + own[:2 * wide])))
        fresh = np.tanh(given[t, 2 * wide:] + gates[:wide] * own[2 * wide:])
        state = (1.0 - gates[wide:]) * fresh + gates[wide:] * state
        out[t] = state
    return out


def heard(waveform: Any) -> np.ndarray:
    """A waveform at 16 kHz to one unit-length row of 64 numbers every 10 ms."""
    kept = weights()
    frames = bands(samples(waveform))
    for name in ("front0", "front1"):
        frames = _convolved(frames, kept[name], kept[name + "_bias"])
    for layer in ("along0", "along1"):
        frames = np.concatenate([_swept(frames, kept, layer + ".forth", False), _swept(frames, kept, layer + ".back", True)], 1)
    rows = frames @ kept["neck"].T + kept["neck_bias"]
    return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-8)
