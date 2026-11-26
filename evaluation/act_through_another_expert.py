"""From a spoken word to the act of an expert in another package, in one request the kernel plans.
args: folder deployment
``folder`` holds ``<deployment>-plan.json``, ``<deployment>-audio/`` and ``<deployment>-decisions.json`` as for
``teach_words.py``. The words are taken four at a time and taught as the four headings of the orientation expert of
the grid-navigation package (``relay.orient``: a panel seen and a heading to a stride), which must be installed; this
script imports no expert and names that one only by its entry point and its three types. For every clip of those
words from people the teaching never used, one request gives the waveform, the taught reader, the headings and a
panel, wants a stride and requires every given to be used. It is right when it equals what the orientation expert
gives for the true heading. Doses of one to eight pointed-at examples a word, several teaching orders; at one and two
examples a word also with the reader overhearing the teaching speakers' other clips of those words, nothing pointed
at; then the same audio taught with the headings of two words exchanged. Prints one JSON object: the route planned,
the share right by dose, how often the exchanged teaching gives the other stride, the time a request takes and the
memory used. Stops taking up new teachings after four minutes and says how many it finished."""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import HEARD, TAUGHT, WAVE, Reader, sounding

PARTNER, PANEL, HEADING, STRIDE = "nca.grid_navigation.orientation", "panel", "heading", "stride"
DOSES, OVERHEARING, ORDERS, LIMIT = (1, 2, 4, 8), (1, 2), 4, 240.0


def decoded(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-threads", "1", "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def steps(route: Any) -> list[str]:
    """The experts of a planned route, innermost first."""
    inner = [name for arg in getattr(route, "args", ()) for name in steps(arg)]
    return [*inner, route.module.manifest.module_id] if hasattr(route, "module") else inner


def main(folder: Path, deployment: str) -> None:
    began = time.monotonic()
    plan = json.loads((folder / f"{deployment}-plan.json").read_text())
    rows, words = plan["rows"], plan["words"]
    store = Store()
    found = discover(store)
    kernel = Kernel([*install(store, found.resolve("nca.phonetics")), *install(store, found.resolve(PARTNER))])
    ask = through(kernel, Workspace(), budget=8)
    headings = tuple(bytes([k]) for k in range(4))
    waves = [sounding(decoded(folder / f"{deployment}-audio" / f"{row['parent']}.opus")) for row in rows]
    orders = [r["bank"] for r in sorted(json.loads((folder / f"{deployment}-decisions.json").read_text()), key=lambda r: r["seed"])
              if len(r["bank"]) == sum(row["group"] == "teach" for row in rows)][:ORDERS]
    rng = np.random.default_rng(0)
    panels = [bytes([int(rng.integers(4))]) for _ in rows]
    heard: dict[int, np.ndarray] = {}

    def hearing(clip: int) -> np.ndarray:
        if clip not in heard:
            heard[clip] = ask(Request(HEARD.type(), ((WAVE.type(), waves[clip]),), required=frozenset({0}))).value
        return heard[clip]

    def asked(reader: Reader, clip: int) -> Request:
        return Request(STRIDE, ((WAVE.type(), waves[clip]), (TAUGHT.type(), reader), (seq_type(HEADING), headings), (PANEL, panels[clip])),
                       required=frozenset({0, 1, 2, 3}))

    def due(clip: int, heading: int) -> bytes:
        return ask(Request(STRIDE, ((PANEL, panels[clip]), (HEADING, headings[heading])), required=frozenset({0, 1}))).value

    def taught(order: list[int], group: list[str], dose: int, exchanged: bool = False, overhearing: bool = False) -> Reader:
        reader, given = Reader(4), dict.fromkeys(group, 0)
        for clip in order:
            word = rows[clip]["word"]
            if word in given and given[word] < dose:
                given[word] += 1
                point = group.index(word)
                reader.teach(hearing(clip), (1 - point if point < 2 else point) if exchanged else point)
            elif word in given and overhearing:
                reader.overhear(hearing(clip))
        return reader

    def acted(reader: Reader, fresh: list[int], group: list[str], times: list[float]) -> list[bool]:
        got = []
        for clip in fresh:
            start = time.perf_counter()
            stride = ask(asked(reader, clip)).value
            times.append(time.perf_counter() - start)
            got.append(stride == due(clip, group.index(rows[clip]["word"])))
        return got

    route, right, took, finished = None, {dose: [] for dose in DOSES}, [], 0
    more, slower, moved = {dose: [] for dose in OVERHEARING}, [], []
    for order in orders:
        for group in (words[:4], words[4:8]):
            if time.monotonic() - began > LIMIT:
                break
            fresh = [i for i, row in enumerate(rows) if row["group"] != "teach" and row["word"] in group]
            for dose in DOSES:
                reader = taught(order, group, dose)
                route = route or steps(kernel.plan(asked(reader, fresh[0])))
                got = acted(reader, fresh, group, took)
                right[dose].append(float(np.mean(got)))
                if dose in OVERHEARING:
                    more[dose].append(float(np.mean(acted(taught(order, group, dose, overhearing=True), fresh, group, slower))))
            other = taught(order, group, DOSES[-1], exchanged=True)  # the same audio, two words' headings exchanged
            for clip, was_right in zip(fresh, got):
                point = group.index(rows[clip]["word"])
                if point < 2 and was_right:
                    moved.append(ask(asked(other, clip)).value == due(clip, 1 - point))
            finished += 1
    print(json.dumps({"deployment": deployment, "route": route, "teachings finished": finished, "of": 2 * len(orders),
                      "right by examples a word": {dose: round(float(np.mean(v)), 4) for dose, v in right.items() if v},
                      "lowest and highest teaching": {dose: [min(v), max(v)] for dose, v in right.items() if v},
                      "right, also overhearing": {dose: round(float(np.mean(v)), 4) for dose, v in more.items() if v},
                      "lowest and highest, also overhearing": {dose: [min(v), max(v)] for dose, v in more.items() if v},
                      "milliseconds a request, also overhearing": [round(float(np.median(slower) * 1e3), 1),
                                                                   round(float(np.percentile(slower, 95) * 1e3), 1)],
                      "requests": len(took), "exchanged teaching gives the other stride": round(float(np.mean(moved)), 4),
                      "exchanged cases": len(moved),
                      "milliseconds a request": [round(float(np.median(took) * 1e3), 1), round(float(np.percentile(took, 95) * 1e3), 1)],
                      "peak megabytes": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20),
                      "wall": round(time.monotonic() - began)}, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
