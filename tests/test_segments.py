"""Segments as inventories list them: several letters read as the one sound they are."""
from __future__ import annotations

import pytest
from nca.abi import Request
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import IPA, WORDING, alphabet, segments


@pytest.mark.parametrize(("text", "words"), [
    ("ts", "voiceless alveolar affricate"),
    ("t̠ʃʰ", "voiceless aspirated postalveolar affricate"),
    ("tɬ", "voiceless alveolar lateral affricate"),
    ("mb", "prenasalized voiced bilabial plosive"),
    ("n̠d̠ʒ", "prenasalized voiced postalveolar affricate"),
    ("kp", "voiceless labial-velar plosive"),
    ("ɡb", "voiced labial-velar plosive"),
    ("ŋm", "voiced labial-velar nasal"),
    ("ŋmɡb", "prenasalized voiced labial-velar plosive"),
    ("ŋǀ", "nasalized voiced dental click"),
    ("kǀʰ", "voiceless aspirated dental click"),
    ("ʔm", "voiced glottalized bilabial nasal"),
    ("ʰk", "voiceless preaspirated velar plosive"),
    ("ˀn", "voiced glottalized alveolar nasal"),
    ("k͈", "strong voiceless velar plosive"),
    ("p", "voiceless bilabial plosive"),
    ("kɦ", "voiceless breathy aspirated velar plosive"),
    ("tr", "voiceless alveolar plosive, with rhotic release"),
    ("ndɾ", "prenasalized voiced alveolar plosive, with rhotic release"),
    ("tl", "voiceless alveolar plosive, with lateral release"),
    ("pm", "voiceless bilabial plosive, with nasal release"),
    ("kǃx", "voiceless alveolar click, with fricated release"),
    ("ɡǀkxʼ", "voiced dental ejective click, with affricated release"),
    ("kǂʔ", "voiceless glottalized palatoalveolar click"),
    ("k‼ʰ", "voiceless aspirated retroflex click"),
    ("ᶑ", "voiced retroflex implosive"),
    ("ʱm", "breathy voiced bilabial nasal"),
    ("lʔ", "voiced glottalized alveolar lateral approximant"),
    ("tːs", "long voiceless alveolar affricate"),
])
def test_letters_listed_as_one_segment_are_the_sound_their_kinds_make(text: str, words: str) -> None:
    assert segments.said(text) == words


def test_vowels_are_a_glide_through_their_qualities() -> None:
    assert segments.read("ai") == (alphabet.described("a"), alphabet.described("i"))
    assert segments.said("au").startswith("a glide from open front unrounded vowel to close back")
    assert len(segments.read("iau")) == 3


def test_two_readings_leave_what_both_say() -> None:
    assert segments.read("n̪|n") == (frozenset({"voiced", "nasal"}),)
    assert segments.said("n̪|n") == "voiced nasal, dental or alveolar"
    assert segments.said("n̪d̪|nd") == "prenasalized voiced plosive, dental or alveolar"


def test_letters_of_other_traditions_are_read() -> None:
    assert segments.read("ȵ") == (alphabet.said("voiced palatalized retracted alveolar nasal"),)
    assert alphabet.described("ʆ") == alphabet.described("ʃʲ")
    assert "labial-palatalized" in alphabet.described("tᶣ")
    assert "frictionalized" in segments.read("kǀ͓")[0] and "frictionalized" in alphabet.described("ɯ͓")
    assert "sibilant" in alphabet.broader(alphabet.described("z")) and "sibilant" not in alphabet.broader(alphabet.described("z͇"))


@pytest.mark.parametrize("text", ["st", "at", "xk", "a˥", "R"])
def test_what_is_not_one_segment_is_refused(text: str) -> None:
    with pytest.raises(alphabet.Unknown):
        segments.read(text)


def test_the_kernel_words_a_listed_segment() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    for text, words in (("mb", "prenasalized voiced bilabial plosive"), ("kp", "voiceless labial-velar plosive"),
                        ("tr", "voiceless alveolar plosive, with rhotic release"), ("t", "voiceless alveolar plosive")):
        asked = Request(WORDING.type(), ((IPA.type(), text),), required=frozenset({0}))
        assert through(kernel, Workspace(), budget=6)(asked).value == words
