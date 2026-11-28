"""An account's rules as a phonologist states them: one statement for the sounds that change alike in one place.

``alternations.underlying`` gives a rule for each sound (``/b/ is [p] at the end of a word``, and the same of ``d``
and ``ɡ``). A course wants the generalisation: the class those sounds are among the sounds underneath in the
language's words, and what the change does to each (``voiced plosives are voiceless at the end of a word``). Rules are grouped
by their place and their change; a group of one, or one whose sounds are no class of the language, is left in the
words it had.
"""
from __future__ import annotations

from collections import defaultdict

from . import alphabet
from .alternations import Underlying, worded
from .reasons import _steps
from .surroundings import Rule
from .weighing import AGAIN, NEXT, ZERO


def _plural(label: str) -> str:
    return label if label.endswith("s") else f"{label}s"


def stated(found: Underlying) -> list[str]:
    """The rules of an account, those of sounds that change alike in one place said once of their class."""
    among = {sound for part in found.parts.values() for sound in part}  # the sounds underneath: a rule is of those
    groups: dict[tuple[str, object], list[Rule]] = defaultdict(list)
    for rule in found.rules:
        change = rule.there if rule.there in (ZERO, NEXT, AGAIN) or not rule.elsewhere else _steps(rule.there, rule.elsewhere)
        groups[(rule.place(), change if rule.elsewhere else ("put in", rule.there))].append(rule)
    out = []
    for (place, change), rules in groups.items():
        terms = alphabet.class_of({rule.elsewhere for rule in rules}, among) if len(rules) > 1 and rules[0].elsewhere else None
        if terms is None:
            out += [worded(rule) for rule in rules]
            continue
        name = _plural(alphabet.class_label(terms))
        if change == ZERO:
            out.append(f"{name} are dropped {place}")
        elif change == NEXT:
            out.append(f"{name} are said as the next sound {place}")
        else:
            gained = sorted(term for _, gain in change for term in gain)
            out.append(f"{name} are {' '.join(gained)} {place}" if gained and all(gain for _, gain in change)
                       else f"{name} are said as {', '.join(f'[{rule.there}]' for rule in rules)} {place}")
    return out
