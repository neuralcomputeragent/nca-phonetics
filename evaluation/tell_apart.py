"""Telling two sounds apart across two voices as one request to the kernel, with and without leave to ask again.
args: plan.json audio-folder [seconds] [charges] [kept.npz]
``plan.json`` lists trials: a family and a pair of sounds, and for each of the kind the fresh sound is, of the other
kind and of the fresh sound, several stretches as an utterance and its start and end in seconds; ``audio-folder``
holds ``<utterance>.mp3``. For every trial the first stretch of each is named through the kernel within its whole
utterance. One request then answers from those three alone, and one for each charge (``charges``, joined by commas;
by default the package's own) answers with leave to hear up to two more of each, an asking costing that share of
what a right answer is worth. The further stretches are given by an expert defined here, standing for the two
speakers; it is installed beside the package and the package never names it. It counts every stretch it is asked for
as one unit of the speakers' effort and its length as time. Which kind is put first changes from trial to trial.
Prints one JSON object: the share right by family (the mean over pairs of the mean of the two directions), the
stretches asked for and how the chance stated stands to the share right (over ten bands of the chance stated, the
gaps weighted by their trials; the mean chance stated less the share right; and what the first would be by chance
alone on as many trials; all in points), for each charge;
the time a request takes and the memory used. Stops taking up new trials after ``seconds`` (default 240); trials are
taken a pair and direction in turn, so what is finished is even over them. Every trial has its own working memory,
as its own conversation with the kernel would.

With ``kept.npz`` the teller in the kernel is one that learns how sure to be from the askings its requests make
(``Tell`` handed the kernel's ``Sureness`` with this package's shrink), with no word on what was right. The chances
it has followed are read from that file where it exists and written to it at the end, so a plan too long for one run
is answered in parts, each going on from the last; the power it has found is printed."""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from nca.abi import Contract, Manifest, Request
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.asking import Sureness
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import AGAIN, MARKED, NAMED, TOKENS, TOLD, Tell, Tokens
from nca_phonetics.telling import CHARGE, SHRINK

FAMILIES = ("voicing", "place", "manner", "vowel")


def decoded(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-threads", "1", "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


class Waves(dict):
    """Each utterance's samples, decoded when first wanted."""

    def __init__(self, audio: Path) -> None:
        super().__init__()
        self.audio = audio

    def __missing__(self, name: str) -> np.ndarray:
        self[name] = decoded(self.audio / f"{name}.mp3")
        return self[name]


class Speakers:
    """The two voices of the trial in hand: whoever is asked says the next stretch of the sound asked for."""

    manifest = Manifest("tell-apart-evaluation/say-again", "1", Contract((AGAIN.type(),), MARKED.type()))

    def __init__(self, waves: Waves) -> None:
        self.waves, self.kinds, self.asked, self.sound = waves, [], 0, 0.0

    def marked(self, stretch: list) -> tuple[np.ndarray, float, float]:
        utterance, start, end = stretch
        return self.waves[utterance], float(start), float(end)

    def invoke(self, asked: tuple[int, int]) -> tuple[np.ndarray, float, float]:
        which, count = asked
        self.asked += 1
        self.sound += self.kinds[which][count][2] - self.kinds[which][count][1]
        return self.marked(self.kinds[which][count])


def stands(right: list[bool], stated: list[float]) -> list[float]:
    """How the chance stated stands to the share right, in points: the gaps of ten bands weighted by their trials; the
    mean chance stated less the share right; and what the first would be on as many trials were every answer right
    exactly as often as stated (the mean of 200 drawings), which is what so few trials give by chance alone."""
    said = np.array(stated)
    band = np.minimum((said * 10).astype(int), 9)

    def gaps(won: np.ndarray) -> float:
        return float(sum(abs(won[band == k].mean() - said[band == k].mean()) * (band == k).sum() for k in range(10) if (band == k).any())) / len(won)

    won, rng = np.array(right, float), np.random.default_rng(0)
    floor = float(np.mean([gaps((rng.random(len(said)) < said).astype(float)) for _ in range(200)]))
    return [round(100 * gaps(won), 2), round(100 * float(said.mean() - won.mean()), 2), round(100 * floor, 2)]


def main(plan_path: Path, audio: Path, limit: float, charges: tuple[float, ...], kept: Path | None = None) -> None:
    began = time.monotonic()
    plan = json.loads(plan_path.read_text())
    trials = plan["trials"]
    store, speakers = Store(), Speakers(Waves(audio))
    installed = install(store, discover(store).resolve("nca.phonetics"))
    sure = None
    if kept is not None:  # a teller that learns how sure to be takes the installed one's place
        sure = Sureness(SHRINK)
        if kept.exists():
            with np.load(kept) as held:
                sure.before, sure.after = held["before"].tolist(), held["after"].tolist()
        installed = [module for module in installed if module.manifest.module_id != Tell.manifest.module_id] + [Tell(sure)]
    kernel = Kernel([*installed, speakers])
    names = ["one of each", *(f"asking at {charge:g}" for charge in charges)]
    right = {name: defaultdict(list) for name in names}
    won, stated, took = ({name: [] for name in names} for _ in range(3))
    further, sound = ({name: [] for name in names[1:]} for _ in range(2))
    took["hearing"], first_sound, done = [], [], 0
    for number, trial in enumerate(trials):
        if time.monotonic() - began > limit:
            break
        turned = number % 2  # which kind is put first changes from trial to trial
        speakers.kinds = [trial["other"], trial["same"], trial["fresh"]] if turned else [trial["same"], trial["other"], trial["fresh"]]
        speakers.waves.clear()  # only the trial in hand is kept in memory
        ask = through(kernel, Workspace(), budget=16)  # a working memory a trial: one kept for all holds every waveform given
        given = [[speakers.marked(stretch) for stretch in kind[:3]] for kind in speakers.kinds]  # decoded before any clock starts
        heard = []
        for kind in given:
            start = time.perf_counter()
            heard.append(ask(Request(NAMED.type(), ((MARKED.type(), kind[0]),), required=frozenset({0}))).value)
            took["hearing"].append(time.perf_counter() - start)
        key = (trial["family"], trial["pair"], trial["way"])
        left = tuple(min(2, len(kind) - 1) for kind in speakers.kinds)
        for name, more, charge in (("one of each", (0, 0, 0), CHARGE), *((name, left, charge) for name, charge in zip(names[1:], charges))):
            speakers.asked, speakers.sound = 0, 0.0
            start = time.perf_counter()
            tokens = Tokens((heard[0],), (heard[1],), (heard[2],), more, charge)
            answer = ask(Request(TOLD.type(), ((TOKENS.type(), tokens),), required=frozenset({0}))).value
            took[name].append(time.perf_counter() - start)
            if sum(answer.heard) != 3 + speakers.asked:
                raise RuntimeError("the answer does not rest on what the speakers were asked for")
            right[name][key].append(answer.choice == turned)
            won[name].append(answer.choice == turned)
            stated[name].append(answer.chance)
            if more != (0, 0, 0):
                further[name].append(speakers.asked)
                sound[name].append(speakers.sound)
        first_sound.append(sum(kind[0][2] - kind[0][1] for kind in speakers.kinds))
        done += 1

    def by_family(got: dict[tuple[str, str, str], list[bool]]) -> dict[str, float]:
        out = {}
        for family in FAMILIES:
            pairs = sorted({pair for kin, pair, _ in got if kin == family})
            if pairs:
                out[family] = round(float(np.mean([np.mean([np.mean(got[key]) for key in got if key[:2] == (family, pair)]) for pair in pairs])), 4)
        return out

    report = {"plan": plan_path.name, "language": plan["language"], "trials finished": done, "of": len(trials),
              "pairs": len({key[1] for key in right["one of each"]}),
              "seconds of sound a trial, the first three": round(float(np.mean(first_sound)), 3)}
    for name in names:
        families = by_family(right[name])
        report[name] = {"by family": families, "mean": round(float(np.mean(list(families.values()))), 4),
                        "share right over all trials": round(float(np.mean(won[name])), 4),
                        "chance stated against share right, points": stands(won[name], stated[name])}
        if name in further:
            report[name] |= {"further stretches a trial": round(float(np.mean(further[name])), 3),
                             "trials asking at all": round(float(np.mean(np.array(further[name]) > 0)), 3),
                             "seconds of further sound a trial": round(float(np.mean(sound[name])), 3)}
    if sure is not None:
        np.savez(kept, before=sure.before, after=sure.after)
        report |= {"askings followed": len(sure.before), "power found": round(sure.power(), 3)}
    report |= {"milliseconds, median and 95th percentile": {name: [round(float(np.median(v) * 1e3), 1), round(float(np.percentile(v, 95) * 1e3), 1)]
                                                           for name, v in took.items()},
               "peak megabytes": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20),
               "wall": round(time.monotonic() - began)}
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 240.0,
         tuple(float(charge) for charge in sys.argv[4].split(",")) if len(sys.argv) > 4 else (CHARGE,),
         Path(sys.argv[5]) if len(sys.argv) > 5 else None)
