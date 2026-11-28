"""Where stress falls, held against problems of the kinds a first course sets."""
from __future__ import annotations

from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import IPA, STRESS, stress


def test_a_syllable_counted_from_an_edge() -> None:
    found = stress.placed("ˈmira kaˈpelo sutaˈniko".split())
    assert found.rule == "on the syllable before the last"
    assert found.marked("dolupame") == "doluˈpame" and found.marked("ne") == "ˈne"


def test_a_heavy_syllable_draws_the_stress_within_its_reach() -> None:
    found = stress.placed("miˈraː ˈmira kaˈpelo kapeˈloː nuːˈtako".split())
    assert found.rule == "on the last syllable if it is heavy (with a long vowel), else on the one before"
    assert found.marked("sodiːpa") == "soˈdiːpa" and found.marked("sodipaː") == "sodiˈpaː"


def test_weight_is_stated_as_the_words_show_it() -> None:
    found = stress.placed("miˈran ˈmira kaˈpelo kapeˈlos ˈminta".split())  # no long vowel among them
    assert found.rule == "on the last syllable if it is heavy (closed by a consonant), else on the one before"


def test_syllables_are_cut_by_what_words_begin_with() -> None:
    begun = {("t",), ("r",), ("t", "r")}
    assert stress.syllables(["a", "t", "r", "a"], begun) == [((), "a", ()), (("t", "r"), "a", ())]
    assert stress.syllables(["a", "r", "t", "a"], begun) == [((), "a", ("r",)), (("t",), "a", ())]
    found = stress.placed("ˈtrona paˈtrina maˈtera".split())  # the syllable before the last is open, the stress mark falls before `tr`
    assert found.rule == "on the syllable before the last" and found.marked("lakatro") == "laˈkatro"


def test_stress_that_no_statement_places_belongs_to_the_word() -> None:
    found = stress.placed("ˈpapa paˈpa ˈsabana saˈbana".split())
    assert found.rule == "" and found.marked("kolina") == "kolina"


def test_the_kernel_places_stress() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    asked = Request(STRESS.type(), ((seq_type(IPA.type()), ("miˈra", "kapeˈlo", "sutaniˈko")),), required=frozenset({0}))
    found = through(kernel, Workspace(), budget=4)(asked).value
    assert found.rule == "on the last syllable"
    asked = Request(IPA.type(), ((STRESS.type(), found), (IPA.type(), "dolupa")), required=frozenset({0, 1}))
    assert through(kernel, Workspace(), budget=4)(asked).value == "doluˈpa"


def test_second_stresses_fall_on_every_second_syllable() -> None:
    found = stress.placed("ˈmira ˈmirako ˈmiraˌkotu ˈmiraˌkotune".split())
    assert found.rule.startswith("on every second syllable counted from the beginning of the word, beginning with the first from it")
    assert "not stressed" in found.rule and found.rule.endswith("the main stress is the first of them")
    assert found.marked("dolupasekimo") == "ˈdoluˌpaseˌkimo" and found.marked("dolupasekimota") == "ˈdoluˌpaseˌkimota"


def test_feet_counted_from_the_end_with_the_main_stress_last() -> None:
    found = stress.placed("ˈmira miˈrako ˌmiraˈkotu miˌrakoˈtune".split())
    assert found.marked("dolupasekimo") == "ˌdoluˌpaseˈkimo" and found.marked("dolupasekimota") == "doˌlupaˌsekiˈmota"
    found = stress.placed("miˈra ˌmiraˈko miˌrakoˈtu".split())  # a syllable left alone at the beginning is stressed too
    assert found.marked("dolupasekim") == "ˌdoluˌpaseˈkim"
