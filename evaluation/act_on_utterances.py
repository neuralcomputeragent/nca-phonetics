"""Act on streams of fresh syllables through the installed expert: answer, hear again, or ask what one means.
args: folder hear | folder act
``folder/plan.json`` names sets of four syllables that cross two distinctions. Each set has histories (for every
syllable, tokens to teach from) and a stream of fresh utterances, each with further hearings of the same syllable
from other speakers; a token is an utterance (a file under ``folder/audio``) with the start and end of the syllable
in seconds. ``hear`` listens to every utterance through the kernel and keeps the frames under ``folder/heard``; it
stops within four minutes and goes on where it stopped when called again. ``act`` runs every stream under four
teachings (the full pointing by the first or by the second distinction; and only two opposite syllables pointed at,
with the teacher holding the first or the second) and three ways of acting (answer at once; always hear thrice; the
registered next step), saving each set as it finishes. Readings and next steps are requests to the kernel."""
from __future__ import annotations

import copy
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

from nca_phonetics import HEARD, POINTED, READING, SITUATION, STEP, WAVE, Reader, Situation, between

HEARING_COST, QUESTION_COST, HEARINGS, LIMIT = 0.03, 0.15, 3, 240.0
# What each of the four syllables points at when the first, or the second, distinction decides.
POINTS = {"first": (0, 1, 0, 1), "second": (0, 0, 1, 1)}


def main(folder: Path, stage: str) -> None:
    began = time.monotonic()
    plan = json.loads((folder / "plan.json").read_text())
    store = Store()
    ask = through(Kernel(install(store, discover(store).resolve("nca.phonetics"))), Workspace(), budget=4)
    (folder / "heard").mkdir(exist_ok=True)
    if stage == "hear":
        took, waiting = [], [u for u in plan["utterances"] if not (folder / "heard" / f"{u}.npy").exists()]
        for at, name in enumerate(waiting):
            if time.monotonic() - began > LIMIT:
                break
            raw = subprocess.run(["ffmpeg", "-threads", "1", "-v", "error", "-i", str(folder / "audio" / plan["utterances"][name]),
                                  "-ar", "16000", "-ac", "1", "-f", "s16le", "-"], capture_output=True, check=True).stdout
            wave = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
            started = time.perf_counter()
            rows = ask(Request(HEARD.type(), ((WAVE.type(), wave),), required=frozenset({0}))).value
            took.append((time.perf_counter() - started) / (len(wave) / 16000.0))
            np.save(folder / "heard" / f"{name}.npy", rows.astype(np.float16))
        left = len(waiting) - len(took)
        print(json.dumps({"heard now": len(took), "left": left, "seconds of listening a second of speech":
                          [float(np.median(took)), float(np.percentile(took, 95))] if took else None,
                          "peak megabytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20}))
        return
    kept: dict[str, np.ndarray] = {}

    def cut(token: list) -> np.ndarray:
        name, start, end = token
        if name not in kept:
            kept[name] = np.load(folder / "heard" / f"{name}.npy").astype(np.float32)
        return between(kept[name], start, end)

    path = folder / "acted.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    for group in plan["sets"]:
        if group["name"] in report or time.monotonic() - began > LIMIT:
            continue
        stream, out = group["stream"], {}
        for teaching in ("full first", "full second", "open first", "open second"):
            points = POINTS[teaching.split()[1]]
            shown = (0, 1, 2, 3) if teaching.startswith("full") else (0, 3)
            # per way of acting, summed over histories and utterances: answered, right, right on the two syllables
            # not shown (later half of the stream) and their number, further hearings, questions
            tally = {way: np.zeros(6) for way in ("answer", "thrice", "step")}
            for history in group["histories"]:
                taught = Reader(2)
                for k in range(len(history[0])):
                    for s in shown:
                        taught.teach(cut(history[s][k]), points[s])
                for way in tally:
                    reader = copy.deepcopy(taught)
                    for at, item in enumerate(stream):
                        hearings = [cut(item["token"])] + ([cut(t) for t in item["others"]] if way == "thrice" else [])
                        asked = False
                        while True:
                            got = ask(Request(READING.type(), ((POINTED.type(), (reader, tuple(hearings))),), required=frozenset({0}))).value
                            if way != "step":
                                break
                            situation = Situation(got, HEARINGS - len(hearings), len(stream) - at - 1, HEARING_COST, QUESTION_COST)
                            step = ask(Request(STEP.type(), ((SITUATION.type(), situation),), required=frozenset({0}))).value
                            if step == "hear again":
                                hearings.append(cut(item["others"][len(hearings) - 1]))
                                continue
                            asked = step == "ask"
                            break
                        right = got.choice == points[item["syllable"]]
                        late_untaught = item["syllable"] not in shown and at >= len(stream) // 2
                        if asked:
                            reader.teach(hearings[0], points[item["syllable"]])
                        tally[way] += [not asked, right and not asked, right and not asked and late_untaught,
                                       late_untaught and not asked, len(hearings) - 1, asked]
            out[teaching] = {way: t.tolist() for way, t in tally.items()}
        report[group["name"]] = out
        path.write_text(json.dumps(report))
        line = []
        for teaching, by in out.items():
            for way, (answered, right, late_right, late, hearings, questions) in by.items():
                line.append(f"{teaching}/{way} {right / answered:.3f}" + (f" untaught late {late_right / max(late, 1):.3f} q {questions:.0f}" if late else ""))
        print(group["name"], "; ".join(line), flush=True)
    print(json.dumps({"sets done": len(report), "of": len(plan["sets"]), "wall": round(time.monotonic() - began),
                      "peak megabytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
