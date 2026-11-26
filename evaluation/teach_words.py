"""Teach eight spoken words of a language the listener has not heard, through the installed expert.
args: folder deployment
``folder`` holds, for each deployment, ``<deployment>-plan.json`` (clips with their word and group: 128 to teach
from, and blocks A and B of 160 from people the teaching never used), ``<deployment>-audio/``,
``<deployment>-decisions.json`` (sixteen balanced teaching orders) and ``contrast/<deployment>-dist.npz`` (distances
among the same clips under six other ways of hearing, the control). Every clip is heard by a request to the kernel.
After every eighth pointed-at example a reader answers both blocks; the words are learned at the first count where
both reach 85%. Each reader is run twice: by pointing only, and also hearing the rest of the teaching clips with no
meaning given, reading each with what it knows so far and taking its own readings as if they had been pointed at.
Prints, as one JSON object, the examples each reader needs, a digest of everything heard, the time a clip takes and
the memory used."""
from __future__ import annotations

import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from nca.abi import Request
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import APART, HEARD, PAIR, WAVE, sounding, warped

OTHERS = ("frame", "universal", "phones", "cepstra", "voicing", "spectral")
STEP, PASS, RIDGE, WEIGHT = 8, 0.85, 0.1, 3.0


def decoded(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-threads", "1", "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def likeness(views: list[tuple[np.ndarray, np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Distances to one pooled likeness among the teaching clips and from each test clip to them: every view scaled by
    its median over the pool, the views averaged by weight, and the result made positive semi-definite."""
    among = [np.exp(-teach / np.median(teach[teach > 0])) for teach, _, _ in views]
    across = [np.exp(-test / np.median(teach[teach > 0])) for teach, test, _ in views]
    weight = [w for _, _, w in views]
    pooled, crossed = np.average(among, 0, weight), np.average(across, 0, weight)
    values, vectors = np.linalg.eigh(pooled)
    if values.min() <= 1e-10:
        vectors = vectors[:, values > 1e-10]
        pooled, crossed = (vectors * values[values > 1e-10]) @ vectors.T, (crossed @ vectors) @ vectors.T
    return pooled, crossed


def scored(pooled: np.ndarray, given: list[int], said: np.ndarray, of: np.ndarray, words: int) -> np.ndarray:
    """A ridge fit from likeness to the word each given clip stands for; the score of every word for the rows of ``of``."""
    target = (said[:, None] == np.arange(words)[None, :]).astype(float)
    prior = target.mean(0)
    return of[:, given] @ np.linalg.solve(pooled[np.ix_(given, given)] + RIDGE * np.eye(len(given)), target - prior) + prior


def needed(pooled: np.ndarray, crossed: np.ndarray, orders: list[list[int]], word: np.ndarray, truth: np.ndarray,
           blocks: list[np.ndarray], words: int, overhearing: bool = False) -> list[int | None]:
    """For each teaching order, the first count of examples at which a ridge fit from likeness to the word pointed at
    answers every block at the pass mark; None where it never does. With ``overhearing`` the clips of the pool not
    pointed at yet are read by that fit and join it under their own readings before the blocks are answered."""
    out: list[int | None] = []
    for order in orders:
        out.append(None)
        for count in range(STEP, len(order) + 1, STEP):
            taught, said = order[:count], word[order[:count]]
            rest = order[count:]
            if overhearing and rest:
                said = np.concatenate([said, scored(pooled, taught, said, pooled[rest], words).argmax(1)])
                taught = [*taught, *rest]
            score = scored(pooled, taught, said, crossed, words)
            chosen = np.where((score == score.max(1, keepdims=True)).sum(1) == 1, score.argmax(1), -1)
            if all((chosen == truth)[block].mean() >= PASS for block in blocks):
                out[-1] = count
                break
    return out


def main(folder: Path, deployment: str) -> None:
    plan = json.loads((folder / f"{deployment}-plan.json").read_text())
    rows, words = plan["rows"], plan["words"]
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    ask = through(kernel, Workspace(), budget=4)
    seen, took = [], []
    for row in rows:
        wave = sounding(decoded(folder / f"{deployment}-audio" / f"{row['parent']}.opus"))
        began = time.perf_counter()
        seen.append(ask(Request(HEARD.type(), ((WAVE.type(), wave),), required=frozenset({0}))).value)
        took.append(time.perf_counter() - began)
    teach = [i for i, row in enumerate(rows) if row["group"] == "teach"]
    test = [i for i, row in enumerate(rows) if row["group"] != "teach"]
    pairs = [(a, b) for k, a in enumerate(teach) for b in teach[:k]] + [(a, b) for a in test for b in teach]
    apart = np.concatenate([warped([seen[a] for a, _ in pairs[at:at + 400]], [seen[b] for _, b in pairs[at:at + 400]])
                            for at in range(0, len(pairs), 400)])
    for k in range(0, len(pairs), len(pairs) // 40):  # the registered comparison gives what the library gives
        a, b = pairs[k]
        one = ask(Request(APART.type(), ((PAIR.type(), (seen[a], seen[b])),), required=frozenset({0}))).value
        assert abs(one - apart[k]) < 1e-5, (one, apart[k])
    among, below = np.zeros((len(teach), len(teach))), len(teach) * (len(teach) - 1) // 2
    for (a, b), d in zip(pairs[:below], apart[:below]):
        among[teach.index(a), teach.index(b)] = among[teach.index(b), teach.index(a)] = d
    across = apart[below:].reshape(len(test), len(teach)).astype(float)
    kept = np.load(folder / "contrast" / f"{deployment}-dist.npz")
    control = [(kept[view], kept[view + "-test"], 1.0) for view in OTHERS]
    word = np.array([words.index(rows[i]["word"]) for i in teach])
    truth = np.array([words.index(rows[i]["word"]) for i in test])
    blocks = [np.array([rows[i]["group"] == g for i in test]) for g in ("A", "B")]
    orders = [[teach.index(i) for i in r["bank"]] for r in sorted(json.loads((folder / f"{deployment}-decisions.json").read_text()),
                                                                 key=lambda r: r["seed"]) if len(r["bank"]) == len(teach)]
    readers = {"control": control, "listener": [(among, across, 1.0)], "control with listener": [*control, (among, across, WEIGHT)]}
    counts = {name: needed(*likeness(views), orders, word, truth, blocks, len(words)) for name, views in readers.items()}
    hearing = {name: needed(*likeness(views), orders, word, truth, blocks, len(words), True) for name, views in readers.items()}
    never = len(teach) + STEP
    mean = {name: float(np.mean([c or never for c in got])) for name, got in counts.items()}
    also = {name: float(np.mean([c or never for c in got])) for name, got in hearing.items()}
    digest = hashlib.sha256(b"".join(np.ascontiguousarray(s).tobytes() for s in seen)).hexdigest()
    print(json.dumps({"deployment": deployment, "needed": counts, "mean needed": mean,
                      "saving": 1.0 - mean["control with listener"] / mean["control"],
                      "needed, also hearing the rest": hearing, "mean needed, also hearing the rest": also,
                      "saving, both hearing the rest": 1.0 - also["control with listener"] / also["control"], "heard": digest,
                      "milliseconds a clip": [float(np.median(took) * 1e3), float(np.percentile(took, 95) * 1e3)],
                      "seconds heard": float(sum(len(s) for s in seen) / 100.0),
                      "peak megabytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
