"""The shape of a syllable, held against lists of words of the kinds a first course sets."""
from __future__ import annotations

from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import IPA, SHAPE, shapes


def test_the_shape_is_read_off_the_edges_of_words() -> None:
    found = shapes.shape("ta miko sun aneti lumas".split())
    assert found.template() == "(C)V(C)"
    assert found.could_be("kalun") and found.could_be("isma")  # k and l begin syllables between vowels; s ends one
    assert not found.could_be("tra") and not found.could_be("mikot") and not found.could_be("pa")  # p is no sound of it


def test_two_consonants_at_an_edge_go_by_their_classes() -> None:
    found = shapes.shape("pla tri kru ɡlo bre dru nami suka".split())
    assert found.template() == "C(C)V" and found.said()[1] == "two consonants begin a syllable as plosive and then liquid"
    assert found.could_be("dla") and found.could_be("namitlu") and found.could_be("kami")  # k alone, as it begins `kru`
    assert not found.could_be("mra") and not found.could_be("lpa") and not found.could_be("ami")


def test_a_run_between_vowels_is_an_end_and_a_beginning() -> None:
    found = shapes.shape("tan sim pako lus".split())
    assert found.could_be("tanpa") and found.could_be("lusko") and not found.could_be("takpo")  # k ends no word


def test_the_kernel_gives_the_shape_and_the_words_a_language_could_have() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    asked = Request(SHAPE.type(), ((seq_type(IPA.type()), ("ta", "miko", "sun")),), required=frozenset({0}))
    found = through(kernel, Workspace(), budget=4)(asked).value
    assert found.template() == "CV(C)"
    asked = Request(seq_type(IPA.type()), ((SHAPE.type(), found), (seq_type(IPA.type()), ("kotan", "ami", "stu"))), required=frozenset({0, 1}))
    assert through(kernel, Workspace(), budget=4)(asked).value == ("kotan",)
