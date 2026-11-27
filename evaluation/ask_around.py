"""Telling two sounds apart with one asker over the speakers and a person.
args: learn <record.npz> <collection.npz>...   |   run <record.npz> <plan.json> <audio-folder> [seconds]
Which of two kinds a fresh sound is, from one stretch of each. Four things can be asked, each a request to the kernel
at its own charge, a share of what a right answer is worth: the first kind, the second or the fresh sound said again
(0.02 each; the speakers give the stretch and the installed package names it), and a person who says which kind it
is and is nearly always right (0.15). The inquiry is held here, outside every expert, and whether to answer or ask,
and whom, is settled by the kernel's thinking frame (``nca.thinking``, §76.15). The chance of the answer is the
installed teller's reading; once the person has spoken it is joined with the verdict, the person weighing what
practice trials counted, through a temperature the kernel's rungs fit.

``learn`` works on trials in which every token was heard, kept as ``telling.fit`` takes them (how unlike every two
tokens are), shuffled and cut in three. On the first third, with names, the person's weight is counted and the
temperature fitted. On the second, with no word on what was right, the record of what an asking is worth is begun
empty and learned from the askings the frame itself makes, each tried ten times where it stands. The last third is
scored: what the one asker is paid (a right answer less the charge of each asking, as shares) beside an asker left
only the speakers, only the person, or nothing to ask, and with the person or the speakers three times as dear. The
record, the weight and the temperatures are written to ``record.npz``. ``run`` answers the trials of a plan from
sound with that record, as ``tell_apart.py`` reads plans, for ``seconds`` (default 240), every asking served through
the kernel by the speakers and the package or by the person. Both print one JSON object."""
from __future__ import annotations

import json
import math
import random
import resource
import sys
import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nca.abi import Contract, Manifest, Request
from nca.evidence.grouped import Grouped, fit_groups
from nca.kernel import Kernel
from nca.ladder import Rung
from nca.memory import WorkingMemory
from nca.objects import Constructor, Store
from nca.packages import discover, install
from nca.asking import Askings, Learning, Standing, Unsure, Worth
from nca.thinking import KernelAsking, think, through
from nca.workspace import Workspace
from tell_apart import Speakers, Waves, stands

from nca_phonetics import AGAIN, MARKED, NAMED
from nca_phonetics.telling import FIRST, FRESH, SECOND, Measured, Told, read, told

VERDICT = Constructor("phonetics.verdict-by-ear", "1", 0, "Which of the two kinds a person says the fresh sound is.")
PUT = Constructor("phonetics.question-put", "1", 0, "The question which kind the fresh sound is, put to a person.")
PERSON, HEARING = "person", (FIRST, SECOND, FRESH)
CHARGE: dict[Hashable, float] = {FIRST: 0.02, SECOND: 0.02, FRESH: 0.02, PERSON: 0.15}
MOST, BANDS, TRIES = 3, 10, 10


class Person:
    """Says which kind the fresh sound of the trial in hand is, wrongly one time in fifty."""

    manifest = Manifest("ask-around-evaluation/ask-a-person", "1", Contract((PUT.type(),), VERDICT.type()))

    def __init__(self) -> None:
        self.truth, self.wrong = 0, False

    def meets(self, truth: int, trial: int) -> None:
        """Is shown the trial in hand; which trials the person gets wrong is settled by the trial, whoever asks."""
        self.truth, self.wrong = truth, random.Random(trial).random() < 0.02

    def invoke(self, put: int) -> int:
        return self.truth ^ int(self.wrong)


class Replayed:
    """Stands for the speakers and the naming where the trials are stored distances: an asking is served, and what it
    gave is already in the store."""

    manifest = Manifest("ask-around-evaluation/replay", "1", Contract((AGAIN.type(),), NAMED.type()))

    def invoke(self, asked: tuple[int, int]) -> tuple[int, int]:
        return asked


@dataclass(frozen=True)
class Joined:
    """The teller's chance that the fresh sound is the first kind, and the person's verdict where one was given."""

    first: float
    verdict: int | None


class Join:
    """Scores the two kinds by the teller's chance and the person's verdict at its weight."""

    manifest = Manifest("ask-around-evaluation/join", "1", Contract(("phonetics.joined-evidence",), "phonetics.leaning"))

    def __init__(self, weight: float) -> None:
        self.weight = weight

    def invoke(self, joined: Joined) -> tuple[float, float]:
        tilt = 0.0 if joined.verdict is None else self.weight * (0.5 - joined.verdict)
        return max(joined.first, 1e-9) * math.exp(tilt), max(1.0 - joined.first, 1e-9) * math.exp(-tilt)


def spoken(joined: Joined) -> bool:
    return joined.verdict is not None


class Around:
    """The inquiry: it stands at how many stretches of each were heard and whether the person has spoken."""

    def __init__(self, tell: Callable[[tuple[int, int, int]], Told], reader: Grouped, open_to: tuple[Hashable, ...],
                 kept: Callable[[int, object], None] = lambda which, stretch: None) -> None:
        self.tell, self.reader, self.open_to, self.kept = tell, reader, open_to, kept
        self.heard, self.verdict = [1, 1, 1], None
        self.made = dict.fromkeys(CHARGE, 0)

    def first(self) -> float:
        """The teller's chance that the fresh sound is the first kind, from what has been heard."""
        answer = self.tell(tuple(self.heard))
        return answer.chance if answer.choice == FIRST else 1.0 - answer.chance

    def asking(self) -> dict[Hashable, Request]:
        """Every asking open where the inquiry stands, as far as this asker may make it."""
        asking: dict[Hashable, Request] = {which: Request(NAMED.type(), ((AGAIN.type(), (which, self.heard[which])),), required=frozenset({0}))
                                           for which in HEARING if self.heard[which] < MOST}
        if self.verdict is None:
            asking[PERSON] = Request(VERDICT.type(), ((PUT.type(), 0),), required=frozenset({0}))
        return {name: asking[name] for name in self.open_to if name in asking}

    def standing(self) -> Standing:
        chances = self.reader.invoke(Joined(self.first(), self.verdict))
        return Standing(chances, (*self.heard, self.verdict is not None), self.asking())

    def take(self, asking: Hashable, answer: object) -> None:
        self.made[asking] += 1
        if asking == PERSON:
            self.verdict = answer
        else:
            self.kept(asking, answer)
            self.heard[asking] += 1


def decided(inquiry: Around, worth: Worth | Learning, ask: KernelAsking) -> tuple[int, float, dict[Hashable, int]]:
    thought = think([Unsure(inquiry, worth)], WorkingMemory({}), ask=ask, rounds=3 * (MOST - 1) + 1)
    return thought.out, thought.chance, inquiry.made


def summed(got: list[tuple[bool, float, dict[Hashable, int]]], charge: dict[Hashable, float]) -> dict[str, object]:
    paid = [right * math.prod((1.0 - charge[name]) ** count for name, count in made.items()) for right, _, made in got]
    return {"paid": round(float(np.mean(paid)), 4), "share right": round(float(np.mean([right for right, _, _ in got])), 4),
            "stretches asked for a trial": round(float(np.mean([sum(made[which] for which in HEARING) for _, _, made in got])), 3),
            "questions to the person a trial": round(float(np.mean([made[PERSON] for _, _, made in got])), 3),
            "chance stated against share right, points": stands([right for right, _, _ in got], [chance for _, chance, _ in got])[:2]}


def part(record: Askings, open_to: tuple[Hashable, ...]) -> Askings:
    """The record as far as it is of the askings open: an asker left some askings knows the record of those alone."""
    return Askings(record.bands, {key: table for key, table in record.counts.items() if key[1] in open_to})


ASKERS = (("one asker over the speakers and the person", (*HEARING, PERSON)), ("the speakers only", HEARING),
          ("the person only", (PERSON,)), ("nothing to ask", ()))


def tabled(collections: list[Path]) -> tuple[list[tuple[int, dict[tuple[int, int, int], Told]]], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For every stored trial which kind stands first and, for every count of stretches, the teller's answer as a
    request meets the trial; and the trials shuffled and cut in three, to practise on, to learn on and to score."""
    tables = []
    for path in collections:
        apart = np.load(path)["apart"].astype(np.float64)
        for trial in range(apart.shape[1]):
            turned, answers = trial % 2, {}
            for a in range(1, MOST + 1):
                for b in range(1, MOST + 1):
                    for x in range(1, MOST + 1):
                        true, false = (b, a) if turned else (a, b)
                        near, far = apart[0, trial, :true, :x].mean(), apart[1, trial, :false, :x].mean()
                        answers[a, b, x] = read(Measured(far, near, (a, b, x)) if turned else Measured(near, far, (a, b, x)))
            tables.append((turned, answers))
    order = np.random.default_rng(0).permutation(len(tables))
    return tables, tuple(order[k * len(order) // 3:(k + 1) * len(order) // 3] for k in range(3))


def learn(out: Path, collections: list[Path]) -> None:
    began = time.monotonic()
    tables, (practice, stream, fresh) = tabled(collections)
    person = Person()
    kernel = Kernel([Replayed(), person])

    def asking() -> KernelAsking:
        return through(kernel, Workspace(), budget=4)

    said = []
    for k in practice:
        person.meets(tables[k][0], int(k))
        said.append(asking()(Request(VERDICT.type(), ((PUT.type(), 0),), required=frozenset({0}))).value)
    agreed = sum(verdict == tables[k][0] for verdict, k in zip(said, practice))
    scorer = Join(math.log(agreed / max(1, len(practice) - agreed)))
    values, labels = [], []
    for verdict, k in zip(said, practice):
        turned, answers = tables[k]
        for place in ((1, 1, 1), (1, 1, 2), (2, 2, 2), (3, 3, 3)):
            first = answers[place].chance if answers[place].choice == FIRST else 1.0 - answers[place].chance
            values += [Joined(first, None), Joined(first, verdict)]
            labels += [turned, turned]
    rungs = fit_groups(scorer, spoken, values, labels)
    reader = Grouped(scorer, spoken, rungs)
    took: list[float] = []

    def answered(k: int, worth: Worth | Learning, open_to: tuple[Hashable, ...] = tuple(CHARGE)) -> tuple[bool, float, dict[Hashable, int]]:
        turned, answers = tables[k]
        person.meets(turned, int(k))
        start = time.perf_counter()
        out, chance, made = decided(Around(answers.__getitem__, reader, open_to), worth, asking())
        took.append(time.perf_counter() - start)
        return out == turned, chance, made

    def learned(charge: dict[Hashable, float]) -> Askings:
        learning = Learning(Askings(BANDS), charge, TRIES, every=50)
        for k in stream:
            answered(k, learning)
        return learning.askings

    record = learned(CHARGE)
    report: dict[str, object] = {"trials practised on, learned on and scored": [len(practice), len(stream), len(fresh)],
                                 "charges": {str(name): share for name, share in CHARGE.items()},
                                 "the person alone is right": round(agreed / len(practice), 4),
                                 "temperatures before and after the person speaks": [round(rungs[key].temperature(), 3) for key in (False, True)],
                                 "askings recorded while learning": record.noted}
    timed = len(took)
    for name, open_to in ASKERS:
        report[name] = summed([answered(k, part(record, open_to).worth(CHARGE), open_to) for k in fresh], CHARGE)
    decisions = took[timed:timed + len(fresh)]
    for name, dearer in (("the person", (PERSON,)), ("the speakers", HEARING)):
        dear = CHARGE | {asking: 3.0 * CHARGE[asking] for asking in dearer}
        report[f"{name} three times as dear"] = summed([answered(k, record.worth(dear)) for k in fresh], dear)
        again = learned(dear).worth(dear)
        report[f"{name} three times as dear, the record learned at that charge"] = summed([answered(k, again) for k in fresh], dear)
    keys = list(record.counts)
    np.savez(out, weight=scorer.weight, temperatures=[rungs[key].temperature() for key in (False, True)],
             places=[key[0] for key in keys], askings=[-1 if key[1] == PERSON else key[1] for key in keys],
             thens=[key[2] for key in keys], tables=[record.counts[key] for key in keys])
    report |= {"milliseconds a decision, median and 95th percentile": [round(float(np.median(decisions) * 1e3), 3), round(float(np.percentile(decisions, 95) * 1e3), 3)],
               "peak megabytes": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20), "wall": round(time.monotonic() - began)}
    print(json.dumps(report))


def run(kept: Path, plan_path: Path, audio: Path, limit: float) -> None:
    began = time.monotonic()
    with np.load(kept) as held:
        scorer = Join(float(held["weight"]))
        reader = Grouped(scorer, spoken, {key: Rung(scorer, {None: float(heat)}) for key, heat in zip((False, True), held["temperatures"])})
        record = Askings(BANDS, {(tuple(int(n) for n in place[:3]) + (bool(place[3]),), PERSON if asking < 0 else int(asking),
                                  tuple(int(n) for n in then[:3]) + (bool(then[3]),)): table
                                 for place, asking, then, table in zip(held["places"], held["askings"], held["thens"], held["tables"])})
    plan = json.loads(plan_path.read_text())
    store, speakers, person = Store(), Speakers(Waves(audio)), Person()
    kernel = Kernel([*install(store, discover(store).resolve("nca.phonetics")), speakers, person])
    got: dict[str, list[tuple[bool, float, dict[Hashable, int]]]] = {name: [] for name, _ in ASKERS}
    took: dict[str, list[float]] = {name: [] for name, _ in ASKERS}
    worths = {name: part(record, open_to).worth(CHARGE) for name, open_to in ASKERS}
    done = 0
    for number, trial in enumerate(plan["trials"]):
        if time.monotonic() - began > limit:
            break
        turned = number % 2
        speakers.kinds = [trial["other"], trial["same"], trial["fresh"]] if turned else [trial["same"], trial["other"], trial["fresh"]]
        speakers.waves.clear()
        ask = through(kernel, Workspace(), budget=16)
        given = [[speakers.marked(stretch) for stretch in kind[:MOST]] for kind in speakers.kinds]  # decoded before any clock starts
        first = [ask(Request(NAMED.type(), ((MARKED.type(), kind[0]),), required=frozenset({0}))).value for kind in given]
        person.meets(turned, number)
        for name, open_to in ASKERS:
            kinds = [[stretch] for stretch in first]
            start = time.perf_counter()
            inquiry = Around(lambda heard, kinds=kinds: told(*kinds), reader, open_to, lambda which, stretch, kinds=kinds: kinds[which].append(stretch))
            out, chance, made = decided(inquiry, worths[name], ask)
            took[name].append(time.perf_counter() - start)
            got[name].append((out == turned, chance, made))
        done += 1
    report: dict[str, object] = {"plan": plan_path.name, "language": plan["language"], "trials finished": done, "of": len(plan["trials"]),
                                 "charges": {str(name): share for name, share in CHARGE.items()}}
    for name, _ in ASKERS:
        report[name] = summed(got[name], CHARGE) | {"milliseconds a decision, median and 95th percentile":
                                                    [round(float(np.median(took[name]) * 1e3), 1), round(float(np.percentile(took[name], 95) * 1e3), 1)]}
    report |= {"peak megabytes": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20), "wall": round(time.monotonic() - began)}
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "learn":
        learn(Path(sys.argv[2]), [Path(arg) for arg in sys.argv[3:]])
    else:
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else 240.0)
