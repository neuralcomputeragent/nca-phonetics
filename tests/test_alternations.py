"""Underlying forms held against problems of the kinds a first course sets, each with a known answer."""
from __future__ import annotations

import pytest
from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import CUT, GLOSS, IPA, UNDER, alternations


def words(text: str) -> list[tuple[str, str]]:
    return [(word.split("=")[0], word.split("=")[1]) for word in text.split()]


def parts(found: alternations.Underlying, *names: str) -> list[str]:
    return ["".join(found.parts[name]) for name in names]


DEVOICING = words("rat=wheel rad-əs=wheel-of rat=advice rat-əs=advice-of bunt=league bund-əs=league-of bunt=bright bunt-ə=bright-one "
                  "tak=day taɡ-ə=day-s dek=deck dek-ə=deck-s lop=praise lob-əs=praise-of tip=type tip-əs=type-of")


def test_a_stem_that_keeps_its_sound_refutes_the_other_account() -> None:
    found = alternations.underlying(DEVOICING)
    assert found is not None
    assert parts(found, "wheel", "advice", "league", "bright", "day", "deck") == ["rad", "rat", "bund", "bunt", "taɡ", "dek"]
    assert sorted(map(str, found.rules)) == [f"/{voiced}/ is [{voiceless}] at the end of a word" for voiced, voiceless in ("bp", "dt", "ɡk")]
    assert found.said(["day", "s"]) == "t a ɡ ə" and found.said(["praise"]) == "l o p" and found.underneath(["praise"]) == "l o b"


def test_every_word_given_comes_back_from_its_parts() -> None:
    found = alternations.underlying(DEVOICING)
    assert found is not None
    assert all(found.said(gloss.split("-")).replace(" ", "") == form.replace("-", "") for form, gloss in DEVOICING)


def test_a_sound_said_three_ways_has_one_form_underneath() -> None:
    found = alternations.underlying(words("in-tal=not-able im-pos=not-possible iŋ-kom=not-whole in-ak=not-active in-dir=not-direct "
                                          "im-bal=not-even iŋ-ɡra=not-glad mata=kill naka=sit ŋoma=drum sama=same"))
    assert found is not None and parts(found, "not") == ["in"]
    assert sorted(map(str, found.rules)) == ["/n/ is [m] before a bilabial consonant", "/n/ is [ŋ] before a velar consonant"]


def test_a_pair_no_stem_settles_goes_the_way_of_the_pairs_beside_it() -> None:
    found = alternations.underlying(words("bat=good bad-a=good-s sat=full sat-a=full-s ɡup=deep ɡub-a=deep-s ap=ripe ap-a=ripe-s dik=fat diɡ-a=fat-s"))
    assert found is not None and parts(found, "good", "full", "deep", "ripe", "fat") == ["bad", "sat", "ɡub", "ap", "diɡ"]


def test_a_sound_dropped_is_there_underneath() -> None:
    found = alternations.underlying(words("awhi=embrace awhit-ia=embrace-d hopu=catch hopuk-ia=catch-d aru=follow arum-ia=follow-d "
                                          "mau=carry maur-ia=carry-d awhit-aŋa=embrace-ing hopuk-aŋa=catch-ing"))
    assert found is not None and parts(found, "embrace", "catch", "follow", "carry") == ["awhit", "hopuk", "arum", "maur"]
    assert alternations.worded(next(rule for rule in found.rules if rule.elsewhere == "m")) == "/m/ is dropped at the end of a word"
    assert found.said(["follow", "ing"]) == "a r u m a ŋ a" and found.said(["follow"]) == "a r u"


def test_a_sound_put_in_is_not_there_underneath() -> None:
    found = alternations.underlying(words("lihm-al=run-might lihim-hin=run-did ʔilk-al=sing-might ʔilik-hin=sing-did xat-al=eat-might "
                                          "xat-hin=eat-did pitik-al=touch-might pitik-hin=touch-did lihm-en=run-will xat-en=eat-will"))
    assert found is not None and parts(found, "run", "sing", "touch") == ["lihm", "ʔilk", "pitik"]
    assert [alternations.worded(rule) for rule in found.rules] == ["[i] is put in between a consonant and a consonant where a consonant follows the sound after"]
    assert found.said(["sing", "will"]) == "ʔ i l k e n" and found.said(["sing", "did"]) == "ʔ i l i k h i n"


def test_a_vowel_takes_after_the_vowel_before_it_across_consonants() -> None:
    found = alternations.underlying(words("ev-ler=house-s at-lar=horse-s ɡyl-ler=rose-s kuʃ-lar=bird-s ip-ler=rope-s kɯz-lar=girl-s "
                                          "ɡøz-ler=eye-s son-lar=end-s el=hand kol=arm"))
    assert found is not None and found.said(["hand", "s"]) == "e l l e r" and found.said(["arm", "s"]) == "k o l l a r"
    assert len(found.rules) == 1 and found.rules[0].last is not None


def test_a_shared_rule_reaches_the_sounds_of_its_class_and_makes_no_sound_the_language_lacks() -> None:
    found = alternations.underlying(words("kafe=coffee kaf-ito=coffee-small mesa=table libro=book libr-ito=book-small sol=sun sol-ito=sun-small "
                                          "kafe-s=coffee-s mesa-s=table-s"))
    assert found is not None and found.said(["table", "small"]) == "m e s i t o"
    found = alternations.underlying(words("xlep=bread xleb-a=bread-of sat=garden sad-a=garden-of brat=brother brat-a=brother-of ras=time raz-a=time-of "
                                          "les=forest les-a=forest-of trup=body trup-a=body-of krot=mole krot-a=mole-of noɡ-a=leg-of dom-a=house-of"))
    assert found is not None
    assert {rule.elsewhere: rule.there for rule in found.rules} == {"b": "p", "d": "t", "z": "s", "ɡ": "k"}


def test_two_rules_apply_one_on_the_outcome_of_the_other() -> None:
    found = alternations.underlying(words("vesi=water vete-ni=water-my kæsi=hand kæte-ni=hand-my joki=river joke-ni=river-my lasi=glass "
                                          "lasi-ni=glass-my talo=house talo-ni=house-my joke-n=river-of lasi-n=glass-of"))
    assert found is not None and parts(found, "water", "hand", "river", "glass") == ["vete", "kæte", "joke", "lasi"]
    assert found.said(["water"]) == "v e s i" and found.said(["water", "of"]) == "v e t e n"


@pytest.mark.parametrize("text", ["kat-s=cat-s dɔɡ-z=dog-s bʌs-ɪz=bus-s roz-ɪz=rose-s", "pa-t=x-y pa-k=x-y pa-t=z-y pa-k=z-y"])
def test_where_no_account_stands_there_is_no_answer(text: str) -> None:
    assert alternations.underlying(words(text)) is None


def test_the_kernel_finds_underlying_forms_and_says_a_word_of_the_parts() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    forms, glosses = zip(*DEVOICING, strict=True)
    asked = Request(UNDER.type(), ((seq_type(CUT.type()), forms), (seq_type(GLOSS.type()), glosses)), required=frozenset({0, 1}))
    found = through(kernel, Workspace(), budget=4)(asked).value
    assert "".join(found.parts["wheel"]) == "rad"
    asked = Request(IPA.type(), ((UNDER.type(), found), (GLOSS.type(), "day-s")), required=frozenset({0, 1}))
    assert through(kernel, Workspace(), budget=4)(asked).value == "t a ɡ ə"
