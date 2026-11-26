"""Telling two sounds apart across two voices as one request to the kernel, with and without leave to ask again.
args: plan.json audio-folder [seconds]
``plan.json`` lists trials: a family and a pair of sounds, and for each of the kind the fresh sound is, of the other
kind and of the fresh sound, several stretches as an utterance and its start and end in seconds; ``audio-folder``
holds ``<utterance>.mp3``. For every trial the first stretch of each is named through the kernel within its whole
utterance, and one request answers twice: from those three alone, and with leave to hear up to two more of each. The
further stretches are given by an expert defined here, standing for the two speakers; it is installed beside the
package and the package never names it. It counts every stretch it is asked for as one unit of the speakers' effort
and its length as time. Which kind is put first changes from trial to trial. Prints one JSON object: the share right
by family (the mean over pairs of the mean of the two directions) both ways, the stretches asked for, the sound
heard, the time a request takes and the memory used. Stops taking up new trials after ``seconds`` (default 240);
trials are taken a pair and direction in turn, so what is finished is even over them. Every trial has its own working
memory, as its own conversation with the kernel would."""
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
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import AGAIN, MARKED, NAMED, TOKENS, TOLD, Tokens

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


def main(plan_path: Path, audio: Path, limit: float) -> None:
    began = time.monotonic()
    plan = json.loads(plan_path.read_text())
    trials = plan["trials"]
    store, speakers = Store(), Speakers(Waves(audio))
    kernel = Kernel([*install(store, discover(store).resolve("nca.phonetics")), speakers])
    plain, helped = defaultdict(list), defaultdict(list)
    further, sound, first_sound, took, done = [], [], [], {"hearing": [], "one of each": [], "asking": []}, 0
    for number, trial in enumerate(trials):
        if time.monotonic() - began > limit:
            break
        turned = number % 2  # which kind is put first changes from trial to trial
        speakers.kinds = [trial["other"], trial["same"], trial["fresh"]] if turned else [trial["same"], trial["other"], trial["fresh"]]
        speakers.asked, speakers.sound = 0, 0.0
        speakers.waves.clear()  # only the trial in hand is kept in memory
        ask = through(kernel, Workspace(), budget=16)  # a working memory a trial: one kept for all holds every waveform given
        given = [[speakers.marked(stretch) for stretch in kind[:3]] for kind in speakers.kinds]  # decoded before any clock starts
        heard = []
        for kind in given:
            start = time.perf_counter()
            heard.append(ask(Request(NAMED.type(), ((MARKED.type(), kind[0]),), required=frozenset({0}))).value)
            took["hearing"].append(time.perf_counter() - start)
        answers = []
        for name, more in (("one of each", (0, 0, 0)), ("asking", tuple(len(kind) - 1 for kind in speakers.kinds))):
            start = time.perf_counter()
            tokens = Tokens((heard[0],), (heard[1],), (heard[2],), tuple(min(2, left) for left in more))
            answers.append(ask(Request(TOLD.type(), ((TOKENS.type(), tokens),), required=frozenset({0}))).value)
            took[name].append(time.perf_counter() - start)
        key = (trial["family"], trial["pair"], trial["way"])
        plain[key].append(answers[0].choice == turned)
        helped[key].append(answers[1].choice == turned)
        if sum(answers[1].heard) != 3 + speakers.asked:
            raise RuntimeError("the answer does not rest on what the speakers were asked for")
        further.append(speakers.asked)
        sound.append(speakers.sound)
        first_sound.append(sum(kind[0][2] - kind[0][1] for kind in speakers.kinds))
        done += 1

    def by_family(right: dict[tuple[str, str, str], list[bool]]) -> dict[str, float]:
        out = {}
        for family in FAMILIES:
            pairs = sorted({pair for kin, pair, _ in right if kin == family})
            if pairs:
                out[family] = round(float(np.mean([np.mean([np.mean(right[key]) for key in right if key[:2] == (family, pair)]) for pair in pairs])), 4)
        return out

    one, more = by_family(plain), by_family(helped)
    print(json.dumps({"plan": plan_path.name, "language": plan["language"], "trials finished": done, "of": len(trials),
                      "pairs": len({key[1] for key in plain}), "one of each": one, "one of each, mean": round(float(np.mean(list(one.values()))), 4),
                      "asking": more, "asking, mean": round(float(np.mean(list(more.values()))), 4),
                      "further stretches asked a trial": round(float(np.mean(further)), 3), "trials asking at all": round(float(np.mean(np.array(further) > 0)), 3),
                      "seconds of sound a trial: the first three, the further ones": [round(float(np.mean(first_sound)), 3), round(float(np.mean(sound)), 3)],
                      "milliseconds, median and 95th percentile": {name: [round(float(np.median(v) * 1e3), 1), round(float(np.percentile(v, 95) * 1e3), 1)]
                                                                  for name, v in took.items()},
                      "peak megabytes": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20),
                      "wall": round(time.monotonic() - began)}, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 240.0)
