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

from nca_phonetics import ANALYSIS, IPA, PHONEMES, alphabet, analysis, reasons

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


GENERAL = {
    "a front vowel and a palatal place are one gesture": ("ɲina ɲiko aɲi oɲi kuɲi nata noku nesu ana ono une kan sen", ["nɲ"]),
    "a rounded vowel and a labial place are one gesture": ("kʷul kil kʷot kæt kʷuk kɪs tʷu ti tʷon tæn sʷup sip sʷok sæk", ["k kʷ", "t tʷ", "s sʷ"]),
    "an advanced consonant is one made further front": ("k̟ino k̟eta k̟ilu k̟emo kala kopu kuna ak̟i ok̟e aka uko tak ruk iku", ["k k̟"]),
    "an obstruent takes a neighbour's place in its own part of the mouth": ("aɻʂa oɻʂi uɻʂe kaɻʂo sana suko asa osi kasu ɻano oɻa peɻʂu misa", ["s ʂ"]),
    "a sonorant with no vowel beside it is syllabic": ("batn̩ kotn̩ sedn̩ mapl̩ titl̩ kabl̩ ban kon sen mal til kol nata lako tanla salna", ["n n̩", "l l̩"]),
    "a phoneme with a way of its own is not asked for a second": (
        "pane tela kasa porta tempo kampo aɸe iɸo aθo iθa axo uxa laθo liɸa soxo alto arko kampa aso", ["p ɸ", "t θ", "k x"]),
    "of two phonemes as near, the one whose change has a reason": (
        "al̥ta ol̥ku un̥ti an̥ka er̥pa or̥to ila ano ura alda onɡa erbi lato nuki rasa mal son tir il̥pa", ["l l̥", "n n̥", "r r̥"]),
    "the letter for an open vowel is as near as its central reading": ("patə kasə tamə lakə masak tapal kanas sabə rakat napə", ["a ə"]),
    "a vowel is long at the end of a word": ("taː kiː suː tak kis sut pataː miniː lukuː kasat", ["a aː", "i iː", "u uː"]),
}


@pytest.mark.parametrize("name", GENERAL)
def test_a_rule_that_holds_whatever_the_language_needs_no_solved_problem(name: str) -> None:
    words, phonemes = GENERAL[name]
    found = analysis.analysed(words.split(), known={})
    assert groups(found) == {frozenset(analysis.heard(sound)[0] for sound in (ways.split() if " " in ways else ways)) for ways in phonemes}


def test_two_sounds_are_not_each_the_reason_for_the_other() -> None:
    found = groups(analysis.analysed("sˤɑf tˤɑb bɑtˤ dˤɑm sam tab bat dam nɑsˤ nas fɑdˤ fad sˤɑm tˤɑl kal mɑtˤɑr".split()))
    vowels, consonants = {frozenset({"a", "ɑ"})}, {frozenset({plain, plain + "ˤ"}) for plain in "std"}
    assert found in (vowels, consonants)


WIDER = {
    "/s/ is [z] before a voiced consonant, or between a vowel and a vowel": (
        "kaza roza zbaʎo zdentato sano staŋko pasta zlitːa zɡarbo sera falso meze spada nazo sole skuza zmalto borsa", "sz"),
    "/a/ is [ʌ] where a voiceless sound follows the sound after": (
        "rʌɪt raɪd lʌɪf laɪv tʌɪp taɪm nʌɪs aɪz bʌɪk baɪ flaɪ rʌɪs raɪz wʌɪf waɪvz sʌɪt saɪd", "aʌ"),
    "/i/ is [ɪ] before a consonant where the sound after ends the word": ("ti tika pilu mi tɪk pɪl mɪs kɪt li lima sɪp nɪl", "iɪ"),
    "/a/ is [æ] where a front vowel follows the sound after": ("kæti mæni sæli tæbi næmi pæki kata mana salu tabo nama paku lak tam", "aæ"),
}


REASONED_WIDER = ("/s/ is [z] before a voiced consonant, or between a vowel and a vowel", "/a/ is [æ] where a front vowel follows the sound after")
"""Those of the wider rules that have a reason: each of two places has one, or a vowel takes after the next vowel."""


@pytest.mark.parametrize("stated", WIDER)
def test_named_sounds_no_class_of_the_neighbours_tells_apart_get_a_wider_rule(stated: str) -> None:
    words, named = WIDER[stated]
    found = analysis.analysed(words.split(), asked=[tuple(named)])
    assert groups(found) == {frozenset(named)} and [str(rule) for rule in found.rules] == [stated]
    # With no sound named a wider rule is stated only where it has a reason.
    unasked = analysis.analysed(words.split())
    assert [str(rule) for rule in unasked.rules] == ([stated] if stated in REASONED_WIDER else [])


def test_a_wider_rule_with_no_reason_is_not_stated_unasked() -> None:
    greek = "kozmos zmirni sfera spiti zvino stoma isos mesa zɣuros sosto azvestis skilos plizmenos ksilo θalasa".split()
    assert [str(rule) for rule in analysis.analysed(greek).rules] == ["/s/ is [z] before a voiced consonant"]


def test_of_two_rules_that_fit_as_well_the_one_that_names_the_reason_is_stated() -> None:
    velars = "kʷota kʷuli akʷo ikʷu ɡʷoma ɡʷuri aɡʷo eɡʷu kami keli kisa aka eki ɡati ɡeno ɡilu aɡa iɡe tak".split()
    assert [str(rule) for rule in analysis.analysed(velars).rules] == ["/k/ is [kʷ] before a rounded vowel", "/ɡ/ is [ɡʷ] before a rounded vowel"]
    harmony = "kyto mynu sylo typu nymo pyku lyko kita mina sile tipa nime pika kit sim til".split()
    assert [str(rule) for rule in analysis.analysed(harmony).rules] == ["/i/ is [y] where a rounded vowel follows the sound after"]


def test_a_fricative_and_an_approximant_are_near_enough_to_be_one_phoneme() -> None:
    assert analysis.apart("v", "w") == 1.5 and analysis.apart("ʝ", "j") == 0.5 and analysis.apart("p", "f") == 1.5
    found = analysis.analysed("wino wesna wiʃnʲa wikno wulɪtsʲa dawno slowo vdɔma vtʃora vlada vzʲatɪ lev krɔv prawda".split(), asked=[("v", "w")])
    assert groups(found) == {frozenset({"v", "w"})}


def test_where_each_sound_has_its_place_the_plainer_one_is_the_phoneme() -> None:
    words = "pata tika kupa sapi mitu laku ap̚ it̚ uk̚ sap̚ mit̚ luk̚ tap̚ kit̚ pak̚".split()
    for found in (analysis.analysed(words), analysis.analysed(words, asked=[("p", "p̚"), ("t", "t̚"), ("k", "k̚")])):
        assert sorted(map(str, found.rules)) == [f"/{stop}/ is [{stop}̚] at the end of a word" for stop in "kpt"]
        assert found.phonemic("sap̚") == "s a p" and found.said("s a p") == " ".join(analysis.heard("sap̚"))


def test_of_two_sounds_as_plain_the_one_before_a_vowel_is_the_phoneme() -> None:
    found = analysis.analysed("paʔ siʔ luʔ meʔ koʔ naʔ tapa tisu toku ata iti uto anta isto".split())
    assert [str(rule) for rule in found.rules] == ["/t/ is [ʔ] at the end of a word"]


def test_a_sound_that_takes_after_the_vowel_it_stands_before_is_not_thereby_the_phoneme() -> None:
    vowel, consonant, edge = (frozenset({kind}) for kind in ("vowel", "consonant", "edge"))
    before_vowels = {("#", "a"), ("a", "i"), ("s", "u")}
    voiced = analysis.Rule("p", "b", None, vowel)
    assert not reasons.written_as_confined(voiced, analysis.Rule("b", "p", None, consonant), before_vowels)
    assert reasons.written_as_confined(analysis.Rule("ʔ", "t", None, vowel), analysis.Rule("t", "ʔ", None, edge), before_vowels)
    assert not reasons.written_as_confined(analysis.Rule("t", "tʰ", None, vowel), analysis.Rule("tʰ", "t", None, edge), before_vowels)
    assert reasons.written_as_confined(analysis.Rule("m̥", "m", None, vowel), analysis.Rule("m", "m̥", None, edge), before_vowels)


def test_a_class_of_two_terms_may_stand_on_either_side() -> None:
    found = analysis.analysed("ʃi iʃ ʃika miʃ kiʃa sa as suka mus kosa aʃi iʃa sela pes".split())
    assert [str(rule) for rule in found.rules] == ["/s/ is [ʃ] next to a close front vowel"]


def test_a_wider_rule_holds_by_the_sounds_beyond_the_neighbours_where_they_are_given() -> None:
    (rule,) = analysis.analysed(WIDER["/a/ is [ʌ] where a voiceless sound follows the sound after"][0].split(), asked=[("a", "ʌ")]).rules
    assert rule.holds("r", "ɪ", "#", "t") and not rule.holds("r", "ɪ", "#", "d") and rule.holds("r", "ɪ")
    (rule,) = analysis.analysed(WIDER["/s/ is [z] before a voiced consonant, or between a vowel and a vowel"][0].split(), asked=[("s", "z")]).rules
    assert rule.holds("#", "b") and rule.holds("a", "o") and not rule.holds("#", "a") and not rule.holds("a", "t") and rule.also is not None


def test_a_wider_rule_is_not_made_of_a_few_meetings() -> None:
    found = analysis.analysed("kala kana pala mala lani nani kapa kaka pua kua hale kale male".split(), asked=[("m", "n")])
    assert found.rules == ()  # m twice and n four times: fifteen ways to deal them out, and a rule two sounds away would fit


NASALS = "nata kano sen tanto kando ampa ombu simpo aŋka oŋɡu teŋko nimba naŋɡa pani".split()


def test_a_word_is_written_as_its_phonemes_and_said_again_by_the_rules() -> None:
    found = analysis.analysed(NASALS, [("n", "m", "ŋ")])
    assert found.phonemic("aŋka") == "a n k a" and found.phonemic("ombu") == "o n b u"
    assert found.said("a n k a") == "a ŋ k a" and found.said("tanpo") == "t a m p o" and found.said("nata") == "n a t a"
    assert found.phonemic("aʒa") == "a ʒ a" and found.said("aʒa") == "a ʒ a"  # a sound it never met stands as it is


def test_a_rule_that_waits_on_another_gets_its_outcome() -> None:
    words = "ãŋka ĩŋɡo ũŋka ãŋɡu ĩŋki anta indo unto ana ino unu tan tin tun naka niku noka".split()
    found = analysis.analysed(words, [("a", "ã"), ("i", "ĩ"), ("u", "ũ"), ("n", "ŋ")])
    assert len(found.rules) == 4
    for word in words:
        assert found.said(found.phonemic(word)) == " ".join(analysis.heard(word))
    # A vowel is nasalized before the velar nasal only, and the nasal is velar only as it is said before a velar.
    assert found.phonemic("tũŋka") == "t u n k a" and found.said("t u n k a") == " ".join(analysis.heard("tũŋka"))
    assert found.said("t u n t a") == "t u n t a"


@pytest.mark.parametrize("name", sorted(analysis.book()))
def test_every_word_of_a_solved_problem_comes_back_from_its_phonemes(name: str) -> None:
    solved = analysis.book()[name]
    for found in (analysis.analysed(solved.words), analysis.analysed(solved.words, solved.named or [p for p in solved.phonemes if len(p) > 1])):
        for word in solved.words:
            assert found.said(found.phonemic(word)) == " ".join(analysis.heard(word))


def test_sounds_that_contrast_are_never_joined() -> None:
    found = analysis.analysed("pata bata tapa taba pita bita".split())
    assert found.rules == () and frozenset({"p", "b"}) in found.contrasts


def test_the_kernel_analyses_a_list_of_words() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    asked = Request(ANALYSIS.type(), ((seq_type(IPA.type()), tuple(KOREAN)),), required=frozenset({0}))
    found = through(kernel, Workspace(), budget=4)(asked).value
    assert [str(rule) for rule in found.rules] == ["/s/ is [ʃ] before a close front vowel"]


def test_the_kernel_analyses_the_sounds_a_question_names() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    words = "lif læf lʊk sɪli fiːɫ mɪɫk pʊɫ bɛɫ hɛɫp lɛt blu fɔɫs lɔ koɫd ple fʊɫ lɪp bɪli".split()
    asked = Request(ANALYSIS.type(), ((seq_type(IPA.type()), tuple(words)), (seq_type(seq_type(IPA.type())), (("l", "ɫ"),))),
                    required=frozenset({0, 1}))
    found = through(kernel, Workspace(), budget=4)(asked).value
    assert [set(phoneme) for phoneme in found.phonemes if len(phoneme) > 1] == [{"l", analysis.heard("ɫ")[0]}]
    assert len(found.rules) == 1


def test_the_kernel_writes_a_word_phonemically_and_says_a_phonemic_form() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    found = analysis.analysed(NASALS, [("n", "m", "ŋ")])
    asked = Request(PHONEMES.type(), ((ANALYSIS.type(), found), (IPA.type(), "simpo")), required=frozenset({0, 1}))
    assert through(kernel, Workspace(), budget=4)(asked).value == "s i n p o"
    asked = Request(IPA.type(), ((ANALYSIS.type(), found), (PHONEMES.type(), "s i n p o")), required=frozenset({0, 1}))
    assert through(kernel, Workspace(), budget=4)(asked).value == "s i m p o"
