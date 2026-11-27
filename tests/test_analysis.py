"""Phonemic analysis held against languages made with a known rule and against problems an examiner sets."""
from __future__ import annotations

import random
from collections.abc import Callable

import pytest
from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import ANALYSIS, IPA, alphabet, analysis

Where = Callable[[str, str], bool]


def said(sound: str, *terms: str) -> bool:
    return sound != analysis.EDGE and set(terms) <= alphabet.described(sound) | alphabet.broader(alphabet.described(sound))


RULES: dict[str, tuple[str, str, Where]] = {
    "s to ʃ before i": ("s", "ʃ", lambda before, after: after == "i"),
    "d to ð between vowels": ("d", "ð", lambda before, after: said(before, "vowel") and said(after, "vowel")),
    "n to ŋ before a velar": ("n", "ŋ", lambda before, after: said(after, "velar")),
    "k to c before a front vowel that is not low": ("k", "c", lambda before, after: after in ("i", "e")),
    "t aspirated at the beginning": ("t", "tʰ", lambda before, after: before == analysis.EDGE),
    "l velarized at the end": ("l", "l̴", lambda before, after: after == analysis.EDGE),
    "a nasalized before a nasal": ("a", "ã", lambda before, after: said(after, "nasal")),
    "p voiced after a nasal": ("p", "b", lambda before, after: said(before, "nasal")),
}


def language(seed: int, elsewhere: str, there: str, where: Where, words: int = 600) -> list[str]:
    """Words of a made language in which one phoneme is said a second way in one place."""
    rng = random.Random(seed)
    consonants = sorted({elsewhere, "n", "k", *rng.sample(["p", "t", "k", "m", "s", "l", "r", "j", "w", "h", "f", "d", "ɡ"], 7)} - {"a", there})
    vowels = ["i", "e", "a", "o", "u"]
    out = []
    while len(out) < words:
        sounds: list[str] = []
        for _ in range(rng.choice((2, 2, 3))):
            sounds += [*( [rng.choice(consonants)] if rng.random() < 0.85 else []), rng.choice(vowels), *([rng.choice(consonants)] if rng.random() < 0.5 else [])]
        padded = [analysis.EDGE, *sounds, analysis.EDGE]
        out.append("".join(there if sound == elsewhere and where(padded[at], padded[at + 2]) else sound for at, sound in enumerate(sounds)))
    return out


@pytest.mark.parametrize("name", RULES)
def test_the_rule_a_made_language_was_given_is_found_and_nothing_else(name: str) -> None:
    elsewhere, there, where = RULES[name]
    right = tried = 0
    for seed in range(60):
        words = language(seed, elsewhere, there, where)
        if sum(there in word for word in words) < 4:
            continue  # the rule had nowhere to apply in this language's words
        tried += 1
        found = analysis.analysed(words)
        rules = [rule for rule in found.rules if (rule.elsewhere, rule.there) == (elsewhere, alphabet.symbol(alphabet.described(there)))]
        places = {(before, after) for word in words for sounds in [analysis.heard(word)] for at, sound in enumerate(sounds)
                  if sound in (elsewhere, alphabet.symbol(alphabet.described(there)))
                  for before, after in [((analysis.EDGE, *sounds, analysis.EDGE)[at], (analysis.EDGE, *sounds, analysis.EDGE)[at + 2])]}
        right += len(found.rules) == 1 and len(rules) == 1 and all(rules[0].holds(before, after) == where(before, after) for before, after in places)
    assert right == tried >= 20


KOREAN = "son som sosəl sɛk isa sal kasu sanmun ʃihap ʃilsu ʃipsam ʃinho maʃita oʃip kaʃi".split()
ITALIAN = "tinta tɛnda dantsa nero dʒɛnte sapone ponte mano tiŋɡo tɛŋɡo fuŋɡo bjaŋka aŋke faŋɡo liŋɡwa".split()
SPANISH = "drama dolor dime kaða laðo oðio komiða anda sweldo durar toldo falda donde naða poðer".split()
GREEK = ("kano xano çino cino kali xali çeli ceri çeri kori xori xrima krima xufta kufeta oçi "
         "ce cipos cima cerasi kakos kuti çilia xara xoma exo eçi").split()
ENGLISH = ("pʰɪn spɪn tʰɪk stɪk kʰɪl skɪl pʰul spul tʰɒp stɒp kʰɒt skɒt læp sɪt lɪk "
           "pʰæt spæt pʰɒt spɒt pʰɪk lɪp tʰɪp stɪl tʰul stul sæt kʰæt skæt kʰul skul sæk lʊk").split()


def groups(found: analysis.Analysis) -> set[frozenset[str]]:
    return {frozenset(phoneme) for phoneme in found.phonemes if len(phoneme) > 1}


def test_korean_s_is_said_further_back_before_i() -> None:
    found = analysis.analysed(KOREAN)
    assert groups(found) == {frozenset({"s", "ʃ"})}
    (rule,) = found.rules
    assert (rule.elsewhere, rule.there) == ("s", "ʃ") and rule.holds("#", "i") and not rule.holds("#", "o") and not rule.holds("a", "u")
    assert str(rule) == "/s/ is [ʃ] before a close front vowel"


def test_italian_n_is_velar_before_a_velar() -> None:
    found = analysis.analysed(ITALIAN)
    assert groups(found) == {frozenset({"n", "ŋ"})}
    (rule,) = found.rules
    assert (rule.elsewhere, rule.there) == ("n", "ŋ") and rule.holds("i", "ɡ") and rule.holds("a", "k") and not rule.holds("i", "t")


def test_spanish_d_is_a_fricative_after_a_vowel() -> None:
    found = analysis.analysed(SPANISH)
    assert groups(found) == {frozenset({"d", "ð"})}
    (rule,) = found.rules
    assert (rule.elsewhere, rule.there) == ("d", "ð") and rule.holds("a", "a") and not rule.holds("n", "a") and not rule.holds("#", "o")


def test_greek_velars_are_palatal_before_front_vowels_and_the_stop_contrasts_with_the_fricative() -> None:
    found = analysis.analysed(GREEK)
    assert groups(found) == {frozenset({"k", "c"}), frozenset({"x", "ç"})}
    assert found.contrasts[frozenset({"k", "x"})] in (("kano", "xano"), ("kali", "xali")) and frozenset({"c", "ç"}) in found.contrasts
    for rule in found.rules:
        assert rule.elsewhere in "kx" and rule.holds("#", "i") and rule.holds("o", "e") and not rule.holds("#", "a") and not rule.holds("#", "r")


def test_english_voiceless_stops_are_aspirated_at_the_beginning_of_a_word() -> None:
    found = analysis.analysed(ENGLISH)
    assert groups(found) == {frozenset({"p", "pʰ"}), frozenset({"t", "tʰ"}), frozenset({"k", "kʰ"})}
    assert {str(rule) for rule in found.rules} == {"/p/ is [pʰ] at the beginning of a word", "/t/ is [tʰ] at the beginning of a word",
                                                   "/k/ is [kʰ] at the beginning of a word"}


def test_sounds_that_contrast_are_never_joined() -> None:
    found = analysis.analysed("pata bata tapa taba pita bita".split())
    assert found.rules == () and frozenset({"p", "b"}) in found.contrasts


def test_the_kernel_analyses_a_list_of_words() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    asked = Request(ANALYSIS.type(), ((seq_type(IPA.type()), tuple(KOREAN)),), required=frozenset({0}))
    found = through(kernel, Workspace(), budget=4)(asked).value
    assert [str(rule) for rule in found.rules] == ["/s/ is [ʃ] before a close front vowel"]
