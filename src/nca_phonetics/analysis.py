"""Which sounds of a language contrast and which are one phoneme said two ways, from its words in transcription.

Two sounds contrast where two words differ in them alone. Two sounds that are near each other by what the alphabet
says of them, never contrast, and never stand in the same surroundings may be one phoneme: then one of them is found
only where its neighbour is of some class the alphabet can name (before a close front vowel, after a nasal, between
voiceless sounds, at the end of a word), and the other everywhere else.

Whether they are joined is a matter of evidence. Keeping apart so cleanly has a chance of one in the number of ways
the meetings of the two could have been dealt out; against it stand the classes that were tried, and how likely such
a change is before any word is seen. A change with a reason in its surroundings (a consonant made on the palate
before a front vowel, a vowel nasalized after a nasal, a stop let through between vowels) is likely beforehand and
is looked for in few places; one without a reason needs far more. Several pairs of sounds that change alike in the
same surroundings (``t``, ``s`` and ``z`` each said further back before ``i``) are one rule, and their evidence counts
together: that is how a short list of words settles what no pair in it could settle alone.

A change has a reason by rules that hold whatever the change (each step of it is what is said of the neighbours
there), or because a solved problem has shown that step in such surroundings. The solved problems are a book the
package holds (``book``); ``taught`` reads the lessons off one key, and other lessons can be given in their place.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import combinations, permutations
from math import comb, prod

from . import alphabet
from .reasons import (KIN, Lesson, Lessons, Solved, Step, _steps, book, lessons, natural, natural_wider, stated_by_reason, taught,
                      written_as_confined)
from .surroundings import EDGE, MOST, NEAR, Rule, Shape, Wide, _of, _rules, _wider, apart, heard

__all__ = ["EDGE", "KIN", "LEAST", "LONGER", "MOST", "NEAR", "PLAIN", "REASONED", "SURE", "Analysis", "Lesson", "Lessons", "Rule", "Shape",
           "Solved", "Step", "Wide", "analysed", "apart", "book", "heard", "lessons", "natural", "taught"]

SURE = 20.0
"""Sounds are joined when the odds for one phoneme are at least this: the ways their meetings could have been dealt
out, over the classes tried, and over ``PLAIN`` where the change has no reason."""
PLAIN = 100.0
"""How much less likely beforehand a change with no reason in its surroundings is than one with a reason."""
REASONED = 4
"""A change with a reason is looked for where the reason is: counted as this many classes tried when the class is one
term on one side."""
LONGER = 4
"""Each further term of the class, and a class that may stand on either side, counts as so many times the classes
tried."""
LEAST = 3
"""A pair is judged when the meetings could have been dealt out at least so many ways and its confined sound was met
at least twice. A pair that is not is joined only once the judged ones have settled the rule, and only beside one of
them that changes in exactly the same way (``ʃ`` to ``s`` beside ``ʒ`` to ``z``); it adds nothing to the odds."""


@dataclass(frozen=True)
class Analysis:
    """The sounds met, a pair of words for every two sounds found to contrast, the rules, and the phonemes: each as the
    ways it is said, the one found elsewhere first."""

    sounds: tuple[str, ...]
    contrasts: dict[frozenset[str], tuple[str, str]]
    rules: tuple[Rule, ...]
    phonemes: tuple[tuple[str, ...], ...]

    def phonemic(self, word: str) -> str:
        """A transcribed word as its phonemes: each sound written as the way its phoneme is said elsewhere, with a
        space between. A sound the analysis never met stands as it is."""
        home = {sound: phoneme[0] for phoneme in self.phonemes for sound in phoneme}
        return " ".join(home.get(sound, sound) for sound in heard(word))

    def said(self, word: str) -> str:
        """A word given by its phonemes as it is said: each phoneme in the way its rules give between its neighbours
        as they are themselves said, so that a rule which waits on another's outcome gets it. Where two rules hold
        in one place the one that says more of the place is taken."""
        ways = {phoneme[0]: [rule for rule in self.rules if rule.there in phoneme] for phoneme in self.phonemes}
        homes = self.phonemic(word).split()
        now = list(homes)
        for _ in range(len(homes) + 1):
            padded = (EDGE, EDGE, *now, EDGE, EDGE)
            again = []
            for at, home in enumerate(homes):
                holding = [rule for rule in ways.get(home, ()) if rule.holds(padded[at + 1], padded[at + 3], padded[at], padded[at + 4])]
                again.append(max(holding, key=Rule.terms).there if holding else home)
            if again == now:
                break
            now = again
        return " ".join(now)


@dataclass(frozen=True)
class _Pair:
    """One sound that may be the confined way of a phoneme: its surroundings, the phoneme's, and the ways their
    meetings could have been dealt out."""

    there: str
    root: str
    mine: frozenset[tuple[str, str]]
    other: frozenset[tuple[str, str]]
    met: int
    ways: int

    def told(self, shape: Shape) -> bool:
        """Whether the classes hold everywhere the sound stands and nowhere the phoneme's other ways do."""
        rule = Rule(self.root, self.there, *shape)
        return all(rule.holds(a, b) for a, b in self.mine) and not any(rule.holds(a, b) for a, b in self.other)

    def steps(self) -> frozenset[Step]:
        """The change as its steps: on each scale of the chart what is lost and what gained, and each mark gained or
        lost. Two pairs change alike when they share a step."""
        return _steps(self.there, self.root)

    def change(self) -> tuple[frozenset[str], frozenset[str]]:
        """What the confined sound has that the phoneme's home way lacks, and what it lacks."""
        there, root = alphabet.described(self.there), alphabet.described(self.root)
        return there - root, root - there

    def judged(self) -> bool:
        return self.met >= 2 and self.ways >= LEAST

    def free(self) -> bool:
        """Whether the two may be one phoneme with no reason found: two vowels, two of the liquids, nasals and glides,
        or two sounds that differ by a mark or by the next place. An obstruent changes its manner, its voicing or
        the part of the mouth it is made with for a reason or not at all."""
        there, root = alphabet.described(self.there), alphabet.described(self.root)
        return apart(self.there, self.root) <= 0.75 or all("sonorant" in alphabet.broader(terms) for terms in (there, root))


def analysed(words: Sequence[str], asked: Sequence[Collection[str]] | None = None, known: Lessons | None = None) -> Analysis:
    """The contrasts, the rules and the phonemes that a language's words show. With ``asked``, groups of sounds a
    question names, only those sounds are looked at and no odds are asked of them: two of a group are one phoneme
    when they never contrast, never share a place, and some class tells the surroundings of one from the other's.
    ``known`` are the lessons of solved problems by which a change may have its reason (the package's book when none
    are given)."""
    known = lessons() if known is None else known
    spoken = sorted({heard(word) for word in words})
    around: dict[str, set[tuple[str, str]]] = defaultdict(set)
    met: dict[str, int] = defaultdict(int)
    frames: dict[tuple[int, tuple[str, ...]], list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    wide: dict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
    for word in spoken:
        padded = (EDGE, EDGE, *word, EDGE, EDGE)
        for at, sound in enumerate(word):
            around[sound].add((padded[at + 1], padded[at + 3]))
            wide[sound].add((padded[at], padded[at + 1], padded[at + 3], padded[at + 4]))
            met[sound] += 1
            frames[(at, (*word[:at], *word[at + 1:]))].append((sound, word))
    contrasts: dict[frozenset[str], tuple[str, str]] = {}
    for same in frames.values():
        for (a, first), (b, second) in combinations(same, 2):
            if a != b:
                contrasts.setdefault(frozenset({a, b}), ("".join(first), "".join(second)))
    sounds = sorted(around)
    near = sorted((apart(a, b), a, b) for a, b in combinations(sounds, 2) if apart(a, b) <= NEAR)
    home = {sound: sound for sound in sounds}
    members: dict[str, set[str]] = {sound: {sound} for sound in sounds}
    stated: dict[str, Rule] = {}

    def places(root: str, but: str = "") -> set[tuple[str, str]]:
        return set().union(*(around[sound] for sound in members[root] if sound != but))

    def owed(root: str, others: set[str]) -> set[tuple[str, str]]:
        """A phoneme's surroundings, a neighbour that is itself a confined way written as its phoneme wherever it is
        confined on account of this very sound: it would not be so beside any of ``others``. Two sounds cannot each be
        the reason for the other."""
        out = set()
        for sound in members[root]:
            for far_before, before, after, far_after in wide[sound]:
                if before in stated and not any(stated[before].holds(far_before, other) for other in others):
                    before = home[before]
                if after in stated and not any(stated[after].holds(other, far_after) for other in others):
                    after = home[after]
                out.add((before, after))
        return out

    def clashes(rule: Rule, there: str, other: str) -> bool:
        """Whether two sounds that contrast differ in just the way these two do, and do not keep to the rule."""
        step = alphabet.described(there) - alphabet.described(other), alphabet.described(other) - alphabet.described(there)
        return any(rule.holds(place[1], place[2], place[0], place[3]) != (sound == b)
                   for pair in contrasts for a, b in permutations(sorted(pair))
                   if (alphabet.described(b) - alphabet.described(a), alphabet.described(a) - alphabet.described(b)) == step
                   for sound in (a, b) for place in wide[sound])

    while asked is not None:
        choice: tuple[tuple[float, bool, int, int, int], str, str, Shape] | None = None
        for group in asked:
            named = sorted({heard(sound)[0] for sound in group} & set(sounds))
            for there, other in permutations(named, 2):
                root = home[other]
                if home[there] != there or len(members[there]) > 1 or root == there or around[there] & places(root):
                    continue
                if any(frozenset({there, sound}) in contrasts for sound in members[root]):
                    continue
                for shape, _ in _rules(around[there], places(root)):
                    rule = Rule(root, there, *shape)
                    if clashes(rule, there, other):
                        continue
                    key = (-min(apart(there, sound) for sound in members[root]), natural(rule, around[there], known), -10 * ((shape[0] is not None) + (shape[1] is not None) - shape[2]) - len(shape[0] or ())
                           - len(shape[1] or ()), stated_by_reason(rule), -len(around[there]))
                    if choice is None or key > choice[0]:
                        choice = key, there, root, shape
        if choice is None:
            # Nothing a class of the neighbours can tell: a rule that looks beyond them, or has an "or" in it. Such
            # a rule can be found for many an accident, so it is asked what a plain one is not: that the meetings
            # could have been dealt out ``SURE`` ways. Of the rules found the one in fewest words is taken, and of
            # two as short the one for the way met in fewer places.
            found: tuple[tuple[bool, int, int], str, str, Rule] | None = None
            for group in asked:
                named = sorted({heard(sound)[0] for sound in group} & set(sounds))
                for there, other in permutations(named, 2):
                    root = home[other]
                    theirs = set().union(*(wide[sound] for sound in members[root]))
                    if home[there] != there or len(members[there]) > 1 or root == there or wide[there] & theirs:
                        continue
                    if any(frozenset({there, sound}) in contrasts for sound in members[root]):
                        continue
                    if comb(met[there] + sum(met[sound] for sound in members[root]), met[there]) < SURE:
                        continue
                    rule = _wider(root, there, wide[there], theirs)
                    if rule is not None and not clashes(rule, there, other):
                        cost = (rule.also is not None, rule.terms(), len(wide[there]))
                        if found is None or cost < found[0]:
                            found = cost, there, root, rule
            if found is None:
                break
            _, there, root, stated[there] = found
            home[there] = root
            members[root] |= members.pop(there)
            continue
        _, there, root, shape = choice
        stated[there] = Rule(root, there, *shape)
        home[there] = root
        members[root] |= members.pop(there)
    while asked is None:
        pairs = []
        for _, a, b in near:
            if home[a] == home[b] or places(home[a]) & places(home[b]):
                continue
            if stated and owed(home[a], members[home[b]]) & owed(home[b], members[home[a]]):
                continue
            if any(frozenset({x, y}) in contrasts for x in members[home[a]] for y in members[home[b]]):
                continue
            for there, other in ((a, b), (b, a)):
                if home[there] == there and len(members[there]) == 1:  # the confined way of one phoneme, not the home of another
                    rest = sum(met[sound] for sound in members[home[other]])
                    pairs.append(_Pair(there, home[other], frozenset(around[there]), frozenset(places(home[other])), met[there],
                                       comb(met[there] + rest, met[there])))
        def far(pair: _Pair) -> float:
            return min(apart(pair.there, sound) for sound in members[pair.root])

        best: tuple[tuple[bool, int, float, int, int, float], list[_Pair], Shape] | None = None
        for seed in pairs:
            if not seed.judged():
                continue
            for shape, tried in _rules(set(seed.mine), set(seed.other)):
                told = [pair for pair in pairs if pair is seed or pair.told(shape)]
                if any(pair.there == seed.there and far(pair) < far(seed) for pair in told):
                    continue  # the same rule makes this sound a way of saying a nearer phoneme

                def order(pair: _Pair) -> tuple[float, bool, int]:
                    """Of the phonemes a sound may be a way of, the nearest; of those as near, one whose change has its reason here."""
                    return far(pair), not natural(Rule(pair.root, pair.there, *shape), set(pair.mine), known), -pair.ways

                nearest = {pair.there: min(order(other) for other in told if other.there == pair.there) for pair in told}
                told = [pair for pair in told if pair is seed or order(pair) == nearest[pair.there]]
                reasoned = natural(Rule(seed.root, seed.there, *shape), set(seed.mine), known)
                if not reasoned and not seed.free():
                    continue

                def fits(pair: _Pair) -> bool:
                    """Beside a change with a reason stand those with a reason; beside one without, those that change exactly so."""
                    if reasoned:
                        return natural(Rule(pair.root, pair.there, *shape), set(pair.mine), known)
                    return pair.free() and pair.change() == seed.change()

                def taken_in(group: list[_Pair], pair: _Pair) -> bool:
                    """A sound is confined once, a phoneme has one way in one place, and one that takes a sound in is not itself taken in."""
                    return all(pair.there not in (taken.there, taken.root) and pair.root not in (taken.there, taken.root) for taken in group)

                group = [seed]
                for pair in sorted((pair for pair in told if pair is not seed and pair.judged() and pair.steps() & seed.steps() and fits(pair)),
                                   key=lambda pair: (far(pair), -pair.ways)):
                    if taken_in(group, pair):
                        group.append(pair)
                changes, confined = {pair.change() for pair in group}, {pair.there for pair in group} | {pair.root for pair in group}
                kind = frozenset.intersection(*(_of(pair.root) for pair in group))  # what the rule's phonemes have in common
                holds = Rule("", "", *shape).holds
                if any(not holds(*place) for one, other in combinations(sounds, 2) for a, b in ((one, other), (other, one))
                       if b not in confined and a not in confined and kind <= _of(a)
                       and (alphabet.described(b) - alphabet.described(a), alphabet.described(a) - alphabet.described(b)) in changes
                       for place in around[b]):
                    continue  # two more sounds of their kind differ in just this way, and the second stands where the rule does not hold
                sides, terms = (shape[0] is not None) + (shape[1] is not None) - shape[2], len(shape[0] or ()) + (1 if shape[2] else len(shape[1] or ()))
                odds = prod(pair.ways for pair in group) / ((REASONED * LONGER ** (terms - 1)) if reasoned else PLAIN * tried)
                if odds >= SURE:
                    for pair in told:  # the rule is settled: what is met too seldom to judge stands beside what changes exactly so
                        if not pair.judged() and fits(pair) and taken_in(group, pair) and any(taken.change() == pair.change() for taken in group):
                            group.append(pair)
                    key = (reasoned, len(group), -sum(map(far, group)) / len(group), -sides * 10 - terms,
                           sum(stated_by_reason(Rule(pair.root, pair.there, *shape)) for pair in group), odds)
                    if best is None or key > best[0]:
                        best = key, group, shape
        if best is None:
            # Nothing plainer is left. A rule beyond the neighbours, or of two places, is tried for two near sounds
            # whose places never coincide even with the sounds beyond, where it has its reason: the reason stands in
            # for a question that names the sounds. It is asked for the odds of a reasoned rule of one more term.
            further: tuple[float, str, str, Rule] | None = None
            for _, a, b in near:
                if home[a] == home[b] or any(frozenset({x, y}) in contrasts for x in members[home[a]] for y in members[home[b]]):
                    continue
                for there, other in ((a, b), (b, a)):
                    root = home[other]
                    theirs = set().union(*(wide[sound] for sound in members[root]))
                    if home[there] != there or len(members[there]) > 1 or wide[there] & theirs:
                        continue
                    rule = _wider(root, there, wide[there], theirs)
                    if rule is None or (rule.also is None and rule.behind is None and rule.beyond is None):
                        continue  # a rule the neighbours state was weighed above
                    if clashes(rule, there, other) or not natural_wider(rule, wide[there], known):
                        continue
                    odds = comb(met[there] + sum(met[sound] for sound in members[root]), met[there]) / (REASONED * LONGER ** rule.terms())
                    if odds >= SURE and (further is None or odds > further[0]):
                        further = odds, there, root, rule
            if further is None:
                break
            _, there, root, stated[there] = further
            home[there] = root
            members[root] |= members.pop(there)
            continue
        for pair in best[1]:
            stated[pair.there] = Rule(pair.root, pair.there, *best[2])
            home[pair.there] = pair.root
            members[pair.root] |= members.pop(pair.there)
    for root in [root for root in members if len(members[root]) > 2]:
        # A phoneme said three ways or more: its home way is the one met in the most surroundings from which each of
        # the others can be told, and each of the others is told from all the rest.
        for first in sorted(members[root], key=lambda sound: (-len(around[sound]), sound)):
            again = {}
            for there in members[root] - {first}:
                rest = set().union(*(around[sound] for sound in members[root] if sound != there))
                found = next(_rules(around[there], rest), None)
                if found is None:
                    break
                again[there] = Rule(first, there, *found[0])
            else:
                for there in members[root]:
                    stated.pop(there, None)
                    home[there] = first
                stated.update(again)
                members[first] = members.pop(root)
                break
    for root in [root for root in members if len(members[root]) == 2]:
        # Each of the two sounds keeps to a place that can be stated: the surroundings do not say which is the phoneme.
        (there,) = members[root] - {root}
        rule = stated.get(there)
        back = next(_rules(around[root], around[there]), None)
        if rule is None or back is None or rule.also is not None or rule.behind is not None or rule.beyond is not None:
            continue
        turned = Rule(there, root, *back[0])
        if written_as_confined(rule, turned, around[there]):
            del stated[there]
            stated[root] = turned
            members[there] = members.pop(root)
    rules = list(stated.values())
    phonemes = tuple((root, *sorted(members[root] - {root})) for root in sorted(members))
    return Analysis(tuple(sounds), contrasts, tuple(rules), phonemes)
