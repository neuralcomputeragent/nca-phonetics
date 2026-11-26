"""What to do with a fresh utterance: answer, hear it again, or ask what it means.

The gains below were measured on Spanish syllables, a language the listener was not fitted on, with the rows
``listen`` gives; they belong to those rows and are measured again when the rows change. They are compared with costs
the caller states in the same unit: one right answer."""
from __future__ import annotations

from dataclasses import dataclass

from .reading import Reading

# A further hearing by another speaker: how much more often the answer came out right, by the margin of the reading
# so far (upper edge of the margin, gain).
HEARING_GAINS = ((0.15, 0.274), (0.28, 0.115), (0.38, 0.102), (0.5, 0.021), (0.6, 0.018), (float("inf"), 0.0))
# One question asked while a reading was open: how much more often each later utterance came out right.
QUESTION_GAIN = 0.025
ANSWER, HEAR_AGAIN, ASK = "answer", "hear again", "ask"


@dataclass(frozen=True)
class Situation:
    """A reading, how many more hearings may be had, how many utterances are still to come, and what a further
    hearing and a question cost."""

    reading: Reading
    hearings_left: int
    to_come: int
    hearing_cost: float
    question_cost: float


def choose(situation: Situation) -> str:
    """Ask when two readings still fit and the utterances to come repay the question; otherwise hear again when the
    margin is one at which a hearing has gained more than it costs; otherwise answer."""
    if situation.reading.open and situation.to_come * QUESTION_GAIN >= situation.question_cost:
        return ASK
    gain = next(g for edge, g in HEARING_GAINS if situation.reading.margin < edge)
    if situation.hearings_left > 0 and gain > situation.hearing_cost:
        return HEAR_AGAIN
    return ANSWER
