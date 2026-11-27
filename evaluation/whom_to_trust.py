"""Telling two sounds apart with an asker that begins by trusting neither the teller nor anyone else.
args: <collection.npz>... [tries=N] [coin=Q] [start=W]
The asker of ``ask_around.py`` with no practice trials. The inquiry says what its sources said: the installed
teller its two chances (as logarithms, so that at the weight one they are taken as stated) and, once asked, the
person which kind it is. The kernel's ``Trust`` (``nca.asking``, §76.17) makes the chances from that, the teller at
a weight that begins at ``start`` (default nought: every answer as likely as the other whatever was heard). The only
word on what was right is the person's, believed to the 0.98 its expert states, on the trials where the frame
itself asked for it: by its rule, by a try (``tries`` a cell, default 10), or by a coin naming the share ``coin``
of trials (default none). The record of what an asking is worth begins empty and is learned from the same askings.

The stored trials are shuffled and cut in three as ``ask_around.py learn`` cuts them; the first third, which it
practises on with names, is left unused here, the second is learned on and the last scored. Prints one JSON
object: after 100 trials to all of the second third, the asker as it then stands, frozen and scored on the last
third (what it is paid, how often each asking is made, how the chance stated stands to the share right), the
person's answers used so far, the teller's weight, and what was paid while learning; the time a decision takes
while learning and the memory used."""
from __future__ import annotations

import json
import math
import resource
import sys
import time
from collections.abc import Hashable
from pathlib import Path

import numpy as np
from ask_around import BANDS, CHARGE, HEARING, MOST, PERSON, Around, Person, Replayed, tabled
from nca.asking import Askings, Learning, Standing, Trust, Unsure, Worth
from nca.kernel import Kernel
from nca.memory import WorkingMemory
from nca.thinking import think, through
from nca.workspace import Workspace
from tell_apart import stands

TELLER, BELIEVED = "teller", 0.98  # what ``Person`` states of itself: wrong one time in fifty


class Heard(Around):
    """The inquiry saying what the teller and the person said in place of the chances that follow from it. Given
    ``cuts``, the teller counts as a source apart for each band of its own best chance that they divide."""

    cuts: tuple[float, ...] = ()

    def standing(self) -> Standing:
        first = min(max(self.first(), 1e-9), 1.0 - 1e-9)
        source = (TELLER, sum(max(first, 1.0 - first) >= cut for cut in self.cuts)) if self.cuts else TELLER
        words: dict[Hashable, tuple[float, float]] = {source: (math.log(first), math.log(1.0 - first))}
        if self.verdict is not None:
            words[PERSON] = (1.0 - self.verdict, float(self.verdict))
        return Standing((), (*self.heard, self.verdict is not None), self.asking(), None, words)


def main(collections: list[Path], tries: int, coin: float, start: float) -> None:
    began = time.monotonic()
    tables, (_, stream, fresh) = tabled(collections)
    person = Person()
    kernel, took = Kernel([Replayed(), person]), []

    def answered(k: int, worth: Worth | Learning, trust: Trust) -> tuple[bool, float, dict[Hashable, int]]:
        turned, answers = tables[k]
        person.meets(turned, int(k))
        begun = time.perf_counter()
        inquiry = Heard(answers.__getitem__, None, tuple(CHARGE))
        thought = think([Unsure(inquiry, worth, trust=trust)], WorkingMemory({}), ask=through(kernel, Workspace(), budget=4), rounds=3 * (MOST - 1) + 1)
        took.append(time.perf_counter() - begun)
        return thought.out == turned, thought.chance, dict(inquiry.made)

    def paid(got: list[tuple[bool, float, dict[Hashable, int]]]) -> float:
        return float(np.mean([right * math.prod((1.0 - CHARGE[name]) ** count for name, count in made.items()) for right, _, made in got]))

    trust, learning = Trust(PERSON, BELIEVED, start=start, coin=coin), Learning(Askings(BANDS), CHARGE, tries, every=50)
    report: dict[str, object] = {"trials learned on and scored": [len(stream), len(fresh)], "charges": {str(name): share for name, share in CHARGE.items()},
                                 "the person's word is believed to": BELIEVED, "tries a cell": tries, "trials the coin names": coin,
                                 "the teller's weight to begin with": start}
    got_so_far: list[tuple[bool, float, dict[Hashable, int]]] = []
    for upto in sorted({count for count in (100, 200, 500, 1000, 2000, len(stream)) if count <= len(stream)}):
        got_so_far += [answered(k, learning, trust) for k in stream[len(got_so_far):upto]]
        decisions = len(took)
        got = [answered(k, Askings(BANDS, learning.askings.counts).worth(CHARGE), trust.fixed()) for k in fresh]
        del took[decisions:]
        report[f"after {upto} trials"] = {
            "paid": round(paid(got), 4), "share right": round(float(np.mean([right for right, _, _ in got])), 4),
            "stretches asked for a trial": round(float(np.mean([sum(made[which] for which in HEARING) for _, _, made in got])), 3),
            "questions to the person a trial": round(float(np.mean([made[PERSON] for _, _, made in got])), 3),
            "chance stated against share right, points": stands([right for right, _, _ in got], [chance for _, chance, _ in got])[:2],
            "the person's answers used so far": sum(made[PERSON] for _, _, made in got_so_far), "names kept": len(trust.named),
            "the teller's weight": round(trust.weights.get(TELLER, start), 3),
            "paid while learning, mean so far": round(paid(got_so_far), 4)}
    report |= {"milliseconds a decision while learning, median and 95th percentile": [round(float(np.median(took) * 1e3), 3), round(float(np.percentile(took, 95) * 1e3), 3)],
               "peak megabytes": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20), "wall": round(time.monotonic() - began)}
    print(json.dumps(report))


if __name__ == "__main__":
    chosen = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
    main([Path(arg) for arg in sys.argv[1:] if "=" not in arg], int(chosen.get("tries", 10)), float(chosen.get("coin", 0.0)),
         float(chosen.get("start", 0.0)))
