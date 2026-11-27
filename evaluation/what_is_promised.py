"""Telling two sounds apart: what the record of askings promises against what is paid, with nothing practised.
args: <collection.npz>... [bands=20] [tries=5] [dear=0.2] [coin=0.01] [limit=0.05] [pull=50]
The stored trials of one corpus are shuffled and cut in two. On the first half the asker of ``whom_to_trust.py``
learns, with no practice trials: the record of what a further stretch is worth begins empty and is kept by the
askings the frame itself makes (``tries`` a cell); the chances are the kernel's ``Trust`` in the installed teller,
which begins believed as it states and counts as a source apart in each of three bands of its own chance, taught
by a person's answers, the only word on what was right, on the trials where the rule or a coin (the share ``coin``)
asked for one; the person, charged ``dear`` and never tried, may be asked ``limit`` times a trial in the mean,
kept by a price (§76.18); and a ``Sureness`` reads from the askings how sure to be (§76.16). On the second half
the trust and the record are frozen and each trial is promised, before it is answered, what the record says
following the rule will be paid, as the record gives it and less the mean by which such promises have so far stood
above what their last places held (``nca.asking.Promise``, §76.19). Beside it the installed teller with its
shipped record and nobody to ask.

Prints one JSON object: at a stretch charged 0.005, 0.02 and 0.08 of a right answer, what each is paid on the
second half and how far its promise stands from that, in points; for the learned asker also the standard error
of what is paid, what it is paid more than the installed teller, how its final chances stand to the share right,
how often the person was asked while learning and after, the price, the trust's weights and the power read; then
the time a decision takes and the memory used."""
from __future__ import annotations

import json
import math
import resource
import sys
import time
from collections.abc import Hashable
from pathlib import Path

import numpy as np
from ask_around import HEARING, MOST, PERSON, Around, Person, Replayed, tabled
from nca.asking import Askings, Learning, Promise, Standing, Sureness, Trust, Unsure, Worth
from nca.kernel import Kernel
from nca.memory import WorkingMemory
from nca.thinking import think, through
from nca.workspace import Workspace
from tell_apart import stands
from whom_to_trust import BELIEVED, Heard

from nca_phonetics import telling

CHARGES, FIRST_PLACE = (0.005, 0.02, 0.08), (1, 1, 1)


class Banded(Heard):
    """The teller as a source apart where it is unsure, fairly sure and sure."""

    cuts = (0.7, 0.9)


class Stated(Around):
    """The installed teller's own inquiry: its chances as it states them, the stretches to ask for."""

    def standing(self) -> Standing:
        first = self.first()
        return Standing((first, 1.0 - first), tuple(self.heard), self.asking())


def main(collections: list[Path], bands: int, tries: int, dear: float, coin: float, limit: float, pull: float) -> None:
    began = time.monotonic()
    tables, _ = tabled(collections)
    order = np.random.default_rng(0).permutation(len(tables))
    stream, fresh = order[:len(order) // 2], order[len(order) // 2:]
    person = Person()
    kernel, took = Kernel([Replayed(), person]), []
    shipped = telling.fitted()[1]
    report: dict[str, object] = {"trials learned on and scored": [len(stream), len(fresh)], "bands": bands, "tries a cell": tries,
                                 "the person's charge, the share of trials the coin names and the limit": [dear, coin, limit]}

    def answered(k: int, inquiry: Around, worth: Worth | Learning, costs: dict[Hashable, float], **given: object) -> tuple[bool, float, float]:
        """Whether trial ``k`` was answered rightly, at what chance, and what share the askings made left."""
        person.meets(tables[k][0], int(k))
        begun = time.perf_counter()
        thought = think([Unsure(inquiry, worth, **given)], WorkingMemory({}), ask=through(kernel, Workspace(), budget=4), rounds=3 * (MOST - 1) + 2)
        took.append(time.perf_counter() - begun)
        return thought.out == tables[k][0], thought.chance, math.prod((1.0 - costs[name]) ** count for name, count in inquiry.made.items() if count)

    for charge in CHARGES:
        costs: dict[Hashable, float] = dict.fromkeys(HEARING, charge) | {PERSON: dear}
        own = Learning(Askings(shipped.bands, shipped.counts), charge, tries=0, every=50)  # the teller keeps its record on
        stands_paid, stands_promised = [], []
        for n, k in enumerate(order):
            inquiry = Stated(tables[k][1].__getitem__, None, HEARING)
            promised = own.worth.had(FIRST_PLACE, max(inquiry.standing().chances))
            right, _, left = answered(int(k), inquiry, own, costs)
            if n >= len(stream):
                stands_paid.append(right * left)
                stands_promised.append(promised)

        sure = Sureness(0.75)
        learning = Learning(Askings(bands), costs, dict.fromkeys(HEARING, tries), every=50, sure=sure, limit={PERSON: limit})
        trust, asked = Trust(PERSON, BELIEVED, start=1.0, pull=pull, coin=coin), 0
        for k in stream:
            inquiry = Banded(tables[k][1].__getitem__, None, tuple(costs))
            answered(int(k), inquiry, learning, costs, trust=trust)
            asked += inquiry.made[PERSON]
        worth, kept, promise = learning.worth, trust.fixed(), Promise()
        paid, rights, chances, promised, less, dears, stretches = [], [], [], [], [], [], []
        for k in fresh:
            inquiry = Banded(tables[k][1].__getitem__, None, tuple(costs))
            first = worth.had((*FIRST_PLACE, False), max(kept.chances(inquiry.standing().said)))
            promised.append(first)
            less.append(promise.of(first))
            right, chance, left = answered(int(k), inquiry, worth, costs, trust=kept, promise=promise)
            paid.append(right * left)
            rights.append(right)
            chances.append(chance)
            dears.append(inquiry.made[PERSON])
            stretches.append(sum(inquiry.made[which] for which in HEARING))
        got, base = np.array(paid), np.array(stands_paid)
        more = got - base
        report[f"a stretch charged {charge:g}"] = {
            "the installed teller": {"paid": round(float(base.mean()), 4), "promised less paid, points": round(100 * float(np.mean(stands_promised) - base.mean()), 2)},
            "learned": {"paid": round(float(got.mean()), 4), "standard error of what is paid, points": round(100 * float(got.std() / math.sqrt(len(got))), 2),
                        "promised less paid, points, as the record gives it and less its drift": [round(100 * float(np.mean(promised) - got.mean()), 2), round(100 * float(np.mean(less) - got.mean()), 2)],
                        "the record promised more than its last places held, points": round(100 * promise.over, 2),
                        "paid more than the installed teller, points, and its standard error": [round(100 * float(more.mean()), 2), round(100 * float(more.std() / math.sqrt(len(more))), 2)],
                        "chance stated against share right in the final answers, points": stands(rights, chances)[:2],
                        "stretches asked for a trial": round(float(np.mean(stretches)), 3),
                        "the person's answers a hundred trials, learning and scored": [round(100 * asked / len(stream), 2), round(100 * float(np.mean(dears)), 2)],
                        "price": round(learning.price[PERSON], 3), "names kept": len(trust.named), "power read": round(sure.power(), 3),
                        "weights": {str(source): round(weight, 3) for source, weight in sorted(trust.weights.items(), key=repr)}}}
    report |= {"milliseconds a decision, median and 95th percentile": [round(float(np.median(took) * 1e3), 3), round(float(np.percentile(took, 95) * 1e3), 3)],
               "peak megabytes": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20), "wall": round(time.monotonic() - began)}
    print(json.dumps(report))


if __name__ == "__main__":
    chosen = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
    main([Path(arg) for arg in sys.argv[1:] if "=" not in arg], int(chosen.get("bands", 20)), int(chosen.get("tries", 5)), float(chosen.get("dear", 0.2)),
         float(chosen.get("coin", 0.01)), float(chosen.get("limit", 0.05)), float(chosen.get("pull", 50)))
