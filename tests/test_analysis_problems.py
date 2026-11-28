"""The package's book of solved problems, used two ways: as what the analysis learns particular reasons from, and as
problems to solve.

Every problem is solved when the analysis is asked about the sounds the problem names, with the lessons of the whole
book and also with the problem's own key held out of them. With no sound named, those in ``HELD_OUT`` are solved
from the lessons of the other problems alone, and those in ``OWN_KEY`` only when their own key is among the lessons:
each rests on a step of change that no other problem of the book shows. A problem is right when the analysis joins
exactly the key's phonemes and gives every surrounding of the key its way, whichever way it calls the home one."""
from __future__ import annotations

import pytest

from nca_phonetics import analysis

HELD_OUT = (
    "Korean l and ɾ", "Canadian French t d", "German ç and x", "Mokilese voiceless vowels", "Ganda l and r",
    "Hindi aspiration", "Brazilian Portuguese t d", "Malay nasalized vowels", "Spanish b and ɡ",
    "English clear and dark l", "Kongo t s z", "Old English fricatives", "Swampy Cree stops", "Korean stops",
    "Sindhi", "Russian i and ɨ", "Spanish ɾ and r", "English dental n", "Mohawk stops", "Tongan t and s",
    "Greenlandic vowels", "Farsi r", "Burmese nasals", "Japanese voiceless vowels", "Totonac voiceless vowels",
    "Kazakh k and q", "Greek s before voiced consonants", "Thai stops", "Tagalog d and ɾ", "Three ways of p",
    "Hawaiian",
)
OWN_KEY = (
    "Tohono O'odham t d", "Japanese t, s, h", "English vowel length", "Tswana l and d", "Georgian clear and dark l",
    "Yoruba l and n", "Japanese ɡ and ŋ", "Stops after nasals", "English nasalized vowels",
)


def way(found: analysis.Analysis, sound: str, before: str, after: str) -> str | None:
    """How the phoneme that ``sound`` belongs to is said between two neighbours, by the analysis."""
    for phoneme in found.phonemes:
        if sound in phoneme:
            holding = [rule.there for rule in found.rules if rule.there in phoneme and rule.holds(before, after)]
            return holding[0] if len(holding) == 1 else phoneme[0] if not holding else None
    return None


def right(name: str, found: analysis.Analysis) -> bool:
    solved = analysis.book()[name]
    joined = {frozenset(phoneme) for phoneme in found.phonemes if len(phoneme) > 1}
    return joined == {frozenset(analysis.heard(sound)[0] for sound in phoneme) for phoneme in solved.phonemes} and all(
        way(found, analysis.heard(meant)[0], before, after) == analysis.heard(meant)[0] for before, after, meant in solved.surroundings)


def test_the_book_holds_its_problems_with_their_keys() -> None:
    assert len(analysis.book()) == 47 and set(HELD_OUT) | set(OWN_KEY) <= set(analysis.book())
    for solved in analysis.book().values():
        sounds = {sound for word in solved.words for sound in analysis.heard(word)}
        assert {analysis.heard(sound)[0] for phoneme in solved.phonemes for sound in phoneme} <= sounds
        assert all(analysis.heard(meant)[0] in sounds for _, _, meant in solved.surroundings)


@pytest.mark.parametrize("name", analysis.book())
def test_a_problem_is_solved_when_its_sounds_are_named(name: str) -> None:
    solved = analysis.book()[name]
    assert right(name, analysis.analysed(solved.words, asked=solved.named))
    assert right(name, analysis.analysed(solved.words, asked=solved.named, known=analysis.lessons(name)))


@pytest.mark.parametrize("name", HELD_OUT)
def test_a_problem_is_solved_with_no_sound_named_from_the_lessons_of_the_others(name: str) -> None:
    solved = analysis.book()[name]
    assert right(name, analysis.analysed(solved.words, known=analysis.lessons(name)))
    assert right(name, analysis.analysed(solved.words))


@pytest.mark.parametrize("name", OWN_KEY)
def test_a_problem_resting_on_a_step_of_its_own_is_solved_once_its_key_is_a_lesson(name: str) -> None:
    solved = analysis.book()[name]
    assert right(name, analysis.analysed(solved.words))
    assert not right(name, analysis.analysed(solved.words, known=analysis.lessons(name)))


def test_a_key_teaches_each_step_of_a_change_with_the_class_that_tells_its_surroundings() -> None:
    words = "tata tatu toto t\u0361ʃita t\u0361ʃito tat\u0361ʃi sasa sosu ʃisa ʃito saʃi".split()
    taught = analysis.taught(words, (("t", "t\u0361ʃ"), ("s", "ʃ")))
    back = (frozenset({"alveolar"}), frozenset({"postalveolar"}))
    slow = (frozenset({"plosive"}), frozenset({"affricate"}))
    assert {(step, side) for step, side, _ in taught} == {(back, "after"), (slow, "after")}
    assert (back, "after", frozenset({"front"})) in taught and (slow, "after", frozenset({"front"})) in taught
    assert analysis.taught(words, ()) == set()


def test_what_no_general_rule_gives_a_solved_problem_does() -> None:
    words = "ɡaki ɡiri ɡomu ɡeta ɡuma kaŋi toŋe haŋa suŋo miŋu".split()
    rule = analysis.Rule("ɡ", "ŋ", frozenset({"vowel"}), None)
    mine = {("a", "i"), ("o", "e"), ("a", "a"), ("u", "o"), ("i", "u")}
    assert not analysis.natural(rule, mine, {})
    known: analysis.Lessons = {}
    for step, side, terms in analysis.taught(words, (("ɡ", "ŋ"),)):
        known[(step, side)] = (*known.get((step, side), ()), terms)
    assert analysis.natural(rule, mine, known)
    assert analysis.analysed(words, known={}).rules == () and len(analysis.analysed(words, known=known).rules) == 1
