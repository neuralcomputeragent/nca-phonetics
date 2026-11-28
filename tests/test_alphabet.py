"""The alphabet held against a second writing of the chart: every letter here is given by its code point and the
wording a phonetician uses for it, so a letter mistyped in the package, or a cell put in the wrong row, shows."""
from __future__ import annotations

import itertools

import pytest
from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import CLASS, IPA, SAID, SOUNDS, WORDING, alphabet

CHART = """
0070 voiceless bilabial plosive | 0062 voiced bilabial plosive | 0074 voiceless alveolar plosive | 0064 voiced alveolar plosive
0288 voiceless retroflex plosive | 0256 voiced retroflex plosive | 0063 voiceless palatal plosive | 025F voiced palatal plosive
006B voiceless velar plosive | 0261 voiced velar plosive | 0071 voiceless uvular plosive | 0262 voiced uvular plosive
0294 voiceless glottal plosive | 02A1 voiceless epiglottal plosive
006D voiced bilabial nasal | 0271 voiced labiodental nasal | 006E voiced alveolar nasal | 0273 voiced retroflex nasal
0272 voiced palatal nasal | 014B voiced velar nasal | 0274 voiced uvular nasal
0299 voiced bilabial trill | 0072 voiced alveolar trill | 0280 voiced uvular trill
2C71 voiced labiodental tap | 027E voiced alveolar tap | 027D voiced retroflex tap
0278 voiceless bilabial fricative | 03B2 voiced bilabial fricative | 0066 voiceless labiodental fricative | 0076 voiced labiodental fricative
03B8 voiceless dental fricative | 00F0 voiced dental fricative | 0073 voiceless alveolar fricative | 007A voiced alveolar fricative
0283 voiceless postalveolar fricative | 0292 voiced postalveolar fricative | 0282 voiceless retroflex fricative | 0290 voiced retroflex fricative
00E7 voiceless palatal fricative | 029D voiced palatal fricative | 0078 voiceless velar fricative | 0263 voiced velar fricative
03C7 voiceless uvular fricative | 0281 voiced uvular fricative | 0127 voiceless pharyngeal fricative | 0295 voiced pharyngeal fricative
0068 voiceless glottal fricative | 0266 voiced glottal fricative | 029C voiceless epiglottal fricative | 02A2 voiced epiglottal fricative
0255 voiceless alveolo-palatal fricative | 0291 voiced alveolo-palatal fricative | 028D voiceless labial-velar fricative
0267 voiceless postalveolar velar fricative
026C voiceless alveolar lateral fricative | 026E voiced alveolar lateral fricative
028B voiced labiodental approximant | 0279 voiced alveolar approximant | 027B voiced retroflex approximant | 006A voiced palatal approximant
0270 voiced velar approximant | 0077 voiced labial-velar approximant | 0265 voiced labial-palatal approximant
006C voiced alveolar lateral approximant | 026D voiced retroflex lateral approximant | 028E voiced palatal lateral approximant
029F voiced velar lateral approximant | 027A voiced alveolar lateral tap
0298 voiceless bilabial click | 01C0 voiceless dental click | 01C3 voiceless alveolar click | 01C2 voiceless palatoalveolar click
01C1 voiceless alveolar lateral click
0253 voiced bilabial implosive | 0257 voiced alveolar implosive | 0284 voiced palatal implosive | 0260 voiced velar implosive
029B voiced uvular implosive
0069 close front unrounded vowel | 0079 close front rounded vowel | 0268 close central unrounded vowel | 0289 close central rounded vowel
026F close back unrounded vowel | 0075 close back rounded vowel
026A near-close near-front unrounded vowel | 028F near-close near-front rounded vowel | 028A near-close near-back rounded vowel
0065 close-mid front unrounded vowel | 00F8 close-mid front rounded vowel | 0258 close-mid central unrounded vowel
0275 close-mid central rounded vowel | 0264 close-mid back unrounded vowel | 006F close-mid back rounded vowel | 0259 mid central vowel
025B open-mid front unrounded vowel | 0153 open-mid front rounded vowel | 025C open-mid central unrounded vowel
025E open-mid central rounded vowel | 028C open-mid back unrounded vowel | 0254 open-mid back rounded vowel
00E6 near-open front unrounded vowel | 0250 near-open central vowel
0061 open front unrounded vowel | 0276 open front rounded vowel | 0251 open back unrounded vowel | 0252 open back rounded vowel
"""
LETTERS = [(chr(int(cell.split()[0], 16)), " ".join(cell.split()[1:])) for line in CHART.strip().splitlines() for cell in line.split(" | ")]

# A mark by its code point, a letter to put it on, and the wording of the two together.
MARKED = """
0325 n voiceless alveolar nasal | 030A 014B voiceless velar nasal | 032C s voiced alveolar fricative | 02B0 t voiceless aspirated alveolar plosive
0339 0254 more rounded open-mid back rounded vowel | 031C 0254 less rounded open-mid back rounded vowel
031F u advanced close back rounded vowel | 0320 e retracted close-mid front unrounded vowel
0308 e centralized close-mid front unrounded vowel | 033D e mid-centralized close-mid front unrounded vowel
0329 n syllabic voiced alveolar nasal | 032F e non-syllabic close-mid front unrounded vowel | 02DE 0259 rhotic mid central vowel
0324 b breathy voiced bilabial plosive | 0330 b creaky voiced bilabial plosive | 033C t voiceless linguolabial plosive
02B7 t voiceless labialized alveolar plosive | 02B2 t voiceless palatalized alveolar plosive | 02E0 t voiceless velarized alveolar plosive
02E4 t voiceless pharyngealized alveolar plosive | 0334 l voiced velarized or pharyngealized alveolar lateral approximant
031D e raised close-mid front unrounded vowel | 031E e lowered close-mid front unrounded vowel
0318 e advanced tongue root close-mid front unrounded vowel | 0319 e retracted tongue root close-mid front unrounded vowel
032A t voiceless dental plosive | 033A t voiceless apical alveolar plosive | 033B t voiceless laminal alveolar plosive
0303 e nasalized close-mid front unrounded vowel | 207F d voiced alveolar plosive, with nasal release
02E1 d voiced alveolar plosive, with lateral release | 031A d voiced alveolar plosive, with no audible release
02BC k voiceless velar ejective plosive | 02D0 e long close-mid front unrounded vowel | 02D1 e half-long close-mid front unrounded vowel
0306 e extra-short close-mid front unrounded vowel | 030B e close-mid front unrounded vowel, extra-high tone
0301 e close-mid front unrounded vowel, high tone | 0304 e close-mid front unrounded vowel, mid tone
0300 e close-mid front unrounded vowel, low tone | 030F e close-mid front unrounded vowel, extra-low tone
030C e close-mid front unrounded vowel, rising tone | 0302 e close-mid front unrounded vowel, falling tone
1DC4 e close-mid front unrounded vowel, high-rising tone | 1DC5 e close-mid front unrounded vowel, low-rising tone
1DC8 e close-mid front unrounded vowel, rising-falling tone
"""
WITH_MARKS = []
for _cell in (cell for line in MARKED.strip().splitlines() for cell in line.split(" | ")):
    _mark, _letter, *_words = _cell.split()
    WITH_MARKS.append(((chr(int(_letter, 16)) if len(_letter) == 4 else _letter) + chr(int(_mark, 16)), " ".join(_words)))

# What an examiner asks: several marks at once, tie bars, and the ways corpora write the same sounds.
WORKED = [
    ("t\u032aʰ", "voiceless aspirated dental plosive"), ("e\u0303ː", "long nasalized close-mid front unrounded vowel"),
    ("k\u0361p", "voiceless labial-velar plosive"), ("ɡ\u0361b", "voiced labial-velar plosive"), ("ŋ\u0361m", "voiced labial-velar nasal"),
    ("t\u0361s", "voiceless alveolar affricate"), ("d\u0361ʒ", "voiced postalveolar affricate"), ("t\u0361ɬ", "voiceless alveolar lateral affricate"),
    ("p\u0361f", "voiceless labiodental affricate"), ("ʈ\u0361ʂ", "voiceless retroflex affricate"), ("t\u0361ɕ", "voiceless alveolo-palatal affricate"),
    ("k\u0361x", "voiceless velar affricate"), ("t\u0361sʼ", "voiceless alveolar ejective affricate"), ("ɡʷ", "voiced labialized velar plosive"),
    ("ᵐb", "prenasalized voiced bilabial plosive"), ("ⁿd", "prenasalized voiced alveolar plosive"), ("ᵑɡ", "prenasalized voiced velar plosive"),
    ("d\u032aʱ", "voiced breathy aspirated dental plosive"), ("ɹ\u0329", "syllabic voiced alveolar approximant"),
    ("u\u032f", "non-syllabic close back rounded vowel"), ("ɑ\u0303ː", "long nasalized open back unrounded vowel"),
    ("kʷʼ", "voiceless labialized velar ejective plosive"), ("sʲ", "voiceless palatalized alveolar fricative"),
    ("ɲ\u030a", "voiceless palatal nasal"), ("ɔ\u0303", "nasalized open-mid back rounded vowel"),
]
SAME = [("g", "ɡ"), ("ɚ", "ə˞"), ("ɫ", "l\u0334"), ("ʧ", "t\u0361ʃ"), ("ʤ", "d\u0361ʒ"), ("ʦ", "t\u0361s"),
        ("tʃ", "t\u0361ʃ"), ("ã", "a\u0303"), ("é", "e\u0301"), ("t\u035cs", "t\u0361s")]
CLASSES = {
    "voiced fricative": "β v ð z ʒ ʐ ʑ ʝ ɣ ʁ ʕ ʢ ɦ ɮ", "sibilant": "s z ʃ ʒ ʂ ʐ ɕ ʑ", "nasal": "m ɱ n ɳ ɲ ŋ ɴ", "lateral": "ɬ ɮ l ɭ ʎ ʟ ɺ ǁ",
    "close vowel": "i y ɨ ʉ ɯ u", "front rounded vowel": "y ø œ ɶ", "glide": "j ɥ ɰ w", "rhotic": "ʙ r ʀ ⱱ ɾ ɽ ɹ ɻ", "implosive": "ɓ ɗ ʄ ɠ ʛ",
    "voiceless plosive": "p t ʈ c k q ʡ ʔ", "uvular": "q ɢ ɴ ʀ χ ʁ ʛ", "laryngeal": "ʡ ʔ ħ ʕ ʜ ʢ h ɦ",
}


def kernel() -> Kernel:
    store = Store()
    return Kernel(install(store, discover(store).resolve("nca.phonetics")))


def test_the_chart_has_every_letter_once() -> None:
    assert len(LETTERS) == len(dict(LETTERS)) == 107
    assert set(dict(LETTERS)) == set(alphabet.LETTERS)


@pytest.mark.parametrize(("symbol", "words"), LETTERS + WITH_MARKS + WORKED)
def test_a_symbol_says_what_a_phonetician_says_of_it_and_back(symbol: str, words: str) -> None:
    terms = alphabet.described(symbol)
    assert alphabet.label(terms) == words
    assert alphabet.said(words) == terms
    assert alphabet.described(alphabet.symbol(terms)) == terms


@pytest.mark.parametrize(("symbol", "words"), LETTERS + WORKED)
def test_the_symbol_for_a_wording_is_the_one_written(symbol: str, words: str) -> None:
    assert alphabet.symbol(alphabet.said(words)) == symbol


@pytest.mark.parametrize(("written", "chart"), SAME)
def test_other_writings_of_a_sound_say_the_same(written: str, chart: str) -> None:
    assert alphabet.described(written) == alphabet.described(chart)


@pytest.mark.parametrize(("words", "letters"), CLASSES.items())
def test_a_class_holds_the_letters_a_phonetician_lists(words: str, letters: str) -> None:
    terms = frozenset(words.replace(" vowel", "").split()) | ({"vowel"} if words.endswith("vowel") else frozenset())
    assert set(alphabet.sharing(terms)) == set(letters.split())
    assert terms <= alphabet.shared(tuple(letters.split()))


def test_two_marks_on_a_letter_come_back_whatever_their_order() -> None:
    marks = [mark for mark in alphabet.MARKS if mark not in "\u030a\u030d\u0311"]
    for letter in ("t", "d", "a", "ɔ", "n", "ɡ"):
        for first, second in itertools.combinations(marks, 2):
            (said_first, takes_first), (said_second, takes_second) = alphabet.MARKS[first], alphabet.MARKS[second]
            if said_first in takes_second or said_second in takes_first or set(takes_first) & set(takes_second):
                continue  # two marks that say opposite things of one sound: the later one stands
            terms = alphabet.described(letter + first + second)
            assert alphabet.described(letter + second + first) == terms
            assert alphabet.described(alphabet.symbol(terms)) == terms


def test_what_two_symbols_differ_in() -> None:
    assert alphabet.difference("p", "b") == (frozenset({"voiceless"}), frozenset({"voiced"}))
    assert alphabet.difference("t", "tʰ") == (frozenset(), frozenset({"aspirated"}))
    assert alphabet.difference("i", "y") == (frozenset({"unrounded"}), frozenset({"rounded"}))
    assert alphabet.difference("s", "ʃ") == (frozenset({"alveolar"}), frozenset({"postalveolar"}))


def test_the_class_some_sounds_are_among_a_languages_sounds() -> None:
    spanish = "p b t d k ɡ f s x t͡ʃ m n ɲ l r ɾ j w i e a o u".split()
    for sounds, words in (("p t k", "voiceless plosive"), ("b d ɡ", "voiced plosive"), ("m n ɲ", "nasal"), ("l r ɾ", "liquid"),
                          ("p b m", "bilabial consonant"), ("i u", "close vowel"), ("f s x", "fricative"), ("m n ɲ l r ɾ j w", "sonorant consonant")):
        assert alphabet.class_label(alphabet.class_of(sounds.split(), spanish)) == words
    assert alphabet.class_of("p s m".split(), spanish) is None  # whatever is said of all three is said of another sound too
    assert alphabet.class_of(spanish, spanish) == frozenset() and alphabet.class_label(frozenset()) == "sound"
    with pytest.raises(alphabet.Unknown):
        alphabet.class_label(frozenset({"purple"}))


def test_a_class_of_vowels_is_high_or_front_where_the_chart_has_two_steps_for_it() -> None:
    german = "p b t d k ɡ f v s z ʃ ç x h m n ŋ l ʁ j i y e ø ɛ a o u ʊ ɪ œ ɔ".split()
    assert alphabet.class_label(alphabet.class_of("i y ɪ u ʊ".split(), german)) == "high vowel"
    assert alphabet.class_label(alphabet.class_of("i y e ø ɪ ɛ œ".split(), german)) == "front vowel"
    assert alphabet.class_label(alphabet.class_of("y ø œ".split(), german)) == "front rounded vowel"
    assert alphabet.class_label(alphabet.class_of("ç x".split(), german)) == "voiceless dorsal fricative"
    assert alphabet.class_of("a".split(), german) == {"low"}  # the letter for the one open vowel is neither front nor back


def test_a_transcription_falls_into_sounds_tones_and_signs() -> None:
    tokens = alphabet.parsed("[ˈtʰa˥˩.ma‿i | k\u0361pa\u0303ː]")
    assert [token.kind for token in tokens] == ["sign", "sound", "sound", "tone", "sign", "sound", "sound", "sign", "sound", "sign", "sound", "sound"]
    assert tokens[0].terms == {"primary stress"} and tokens[3].levels == (5, 1) and tokens[4].terms == {"syllable break"}
    assert alphabet.label(tokens[1].terms) == "voiceless aspirated alveolar plosive"
    assert alphabet.label(tokens[-1].terms) == "long nasalized open front unrounded vowel"
    assert [token.text for token in alphabet.parsed("a\u0361i ts")] == ["a", "i", "t", "s"]  # two vowels glide; an untied pair is two sounds


def test_what_the_alphabet_does_not_hold_is_refused() -> None:
    for wrong in ("7", "ab", "\u0361"):
        with pytest.raises(alphabet.Unknown):
            alphabet.described(wrong)
    with pytest.raises(alphabet.Unknown):
        alphabet.symbol(frozenset({"close", "plosive"}))
    with pytest.raises(alphabet.Unknown):
        alphabet.said("voiceless purple plosive")


def test_the_kernel_plans_from_a_wording_to_its_symbol_and_from_a_symbol_to_its_wording() -> None:
    for symbol, words in WORKED[:6]:
        asked = Request(IPA.type(), ((WORDING.type(), words),), required=frozenset({0}))
        assert through(kernel(), Workspace(), budget=6)(asked).value == symbol
        asked = Request(WORDING.type(), ((IPA.type(), symbol),), required=frozenset({0}))
        assert through(kernel(), Workspace(), budget=6)(asked).value == words
    asked = Request(SAID.type(), ((IPA.type(), "n\u0325"),), required=frozenset({0}))
    assert through(kernel(), Workspace(), budget=4)(asked).value == {"voiceless", "alveolar", "nasal"}
    asked = Request(SOUNDS.type(), ((IPA.type(), "pa"),), required=frozenset({0}))
    assert [token.text for token in through(kernel(), Workspace(), budget=4)(asked).value] == ["p", "a"]
    asked = Request(CLASS.type(), ((seq_type(IPA.type()), ("p", "t", "k")), (seq_type(IPA.type()), tuple("ptkbdɡsmna"))), required=frozenset({0, 1}))
    assert through(kernel(), Workspace(), budget=4)(asked).value == "voiceless plosive"
    asked = Request(CLASS.type(), ((seq_type(IPA.type()), ("p", "s", "a")), (seq_type(IPA.type()), tuple("ptkbdɡsmna"))), required=frozenset({0, 1}))
    assert through(kernel(), Workspace(), budget=4)(asked).value == "no class"
