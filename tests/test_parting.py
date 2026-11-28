"""Words given whole are cut into the parts their glosses name, and reasoned over as words given cut."""
from __future__ import annotations

import pytest

from nca_phonetics import alternations, parting
from nca_phonetics.surroundings import heard

DEVOICING = ("rat=wheel rad-əs=wheel-of rat=advice rat-əs=advice-of bunt=league bund-əs=league-of bunt=colourful bunt-ə=colourful-one tak=day "
             "taɡ-ə=day-s dek=deck dek-ə=deck-s lop=praise lob-əs=praise-of tip=type tip-əs=type-of")
NASAL = ("in-tal=not-able im-pos=not-possible iŋ-kom=not-complete in-ak=not-active in-dir=not-direct im-bal=not-balanced iŋ-ɡra=not-grateful "
         "in-eks=not-exact mata=kill naka=sit ŋoma=drum sama=same sana=healthy")


def _words(text: str) -> list[tuple[str, str]]:
    return [(form, gloss) for form, gloss in (word.split("=") for word in text.split())]


def _whole(text: str) -> list[tuple[str, str]]:
    return [(form.replace("-", ""), gloss) for form, gloss in _words(text)]


def _same(cut: tuple[str, ...] | list[str], text: str) -> bool:
    return list(cut) == ["-".join("".join(heard(part)) for part in form.split("-")) for form, _ in _words(text)]


def test_the_likeliest_cutting_puts_a_recurring_sound_in_the_part_that_recurs() -> None:
    best = parting.parted(_whole(NASAL))[0]
    assert _same([form for form, _ in best], NASAL)  # the nasal is the prefix's, not the first sound of eight stems


def test_cuttings_come_with_their_cost_the_cheapest_first() -> None:
    costs = [cost for cost, _ in parting.ranked(_whole(DEVOICING))]
    assert costs == sorted(costs) and len(costs) <= 6


def test_a_word_given_cut_keeps_its_cuts() -> None:
    words = [("ra-dəs", "wheel-of"), *_whole(DEVOICING)[2:]]
    assert all(cutting[0][0] == "ra-dəs" for cutting in parting.parted(words))


def test_a_word_with_fewer_sounds_than_parts_is_refused() -> None:
    with pytest.raises(ValueError, match="fewer sounds"):
        parting.parted([("a", "wheel-of"), ("rat", "wheel")])


def test_uncut_words_are_reasoned_over_as_cut_ones() -> None:
    found = alternations.underlying(_whole(DEVOICING))
    assert found is not None and _same(found.cut, DEVOICING)
    assert found.parts["wheel"] == heard("rad") and found.parts["advice"] == heard("rat")
    assert found.said(["league", "s"]).replace(" ", "") == "bundə"


def test_words_given_cut_have_no_cutting_to_report() -> None:
    found = alternations.underlying(_words(DEVOICING))
    assert found is not None and found.cut == ()
