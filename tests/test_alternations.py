"""Underlying forms held against problems of the kinds a first course sets, each with a known answer."""
from __future__ import annotations

from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import CUT, GLOSS, IPA, UNDER, alternations
from nca_phonetics.surroundings import Rule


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


def test_a_part_said_three_ways_of_which_one_adds_a_sound() -> None:
    found = alternations.underlying(words("kat-s=cat-s dɔɡ-z=dog-s bʌs-ɪz=bus-s roz-ɪz=rose-s kap-s=cap-s bel-z=bell-s dɪʃ-ɪz=dish-s ti-z=tea-s "
                                          "lip=lip pen=pen fɪʃ=fish"))
    assert found is not None and parts(found, "s") == ["z"]
    assert sorted(map(alternations.worded, found.rules)) == ["/z/ is [s] after a voiceless sound", "[ɪ] is put in between a sibilant sound and a consonant"]
    assert [found.said([stem, "s"]).replace(" ", "") for stem in ("lip", "pen", "fish")] == ["lips", "penz", "fɪʃɪz"]


def test_a_sound_is_unlike_the_last_of_its_kind_before() -> None:
    found = alternations.underlying(words("nav-alis=ship-like sol-aris=sun-like lun-aris=moon-like mort-alis=death-like reɡ-alis=king-like "
                                          "popul-aris=people-like milit-aris=soldier-like fat-alis=fate-like vit=life stel=star"))
    assert found is not None
    assert [alternations.worded(rule) for rule in found.rules] == ["/l/ is [r] where the liquid before is a lateral sound"]
    assert found.said(["life", "like"]) == "v i t a l i s" and found.said(["star", "like"]) == "s t e l a r i s"


def test_some_parts_have_the_one_sound_underneath_and_others_the_other() -> None:
    found = alternations.underlying(words("kut=well kud-ban=well-in kut-tol=well-from haːz=house haːz-ban=house-in haːs-tol=house-from "
                                          "rab=prisoner rab-ban=prisoner-in rap-tol=prisoner-from lap=sheet lab-ban=sheet-in lap-tol=sheet-from "
                                          "kut-nak=well-to haːz-nak=house-to lap-nak=sheet-to rab-nak=prisoner-to zab=oat"))
    assert found is not None and parts(found, "well", "house", "prisoner", "sheet") == ["kut", "haːz", "rab", "lap"]
    assert found.said(["oat", "from"]) == "z a p t o l" and found.said(["oat", "to"]) == "z a b n a k"


def test_a_sound_made_unlike_its_neighbour_is_stated_by_what_it_loses() -> None:
    found = alternations.underlying(words("ɣo-tɛm-a=to-cut-end ko-ruɣ-a=to-cook-end ɣo-kor-a=to-grow-end ko-niin-a=to-finish-end ɣo-t͡ʃin-a=to-burn-end "
                                          "ko-mɛɲ-a=to-know-end ɣo-kuu-a=to-die-end ko-rɛr-a=to-raise-end tar-a=count-end ɣor-a=buy-end"))
    assert found is not None
    assert [alternations.worded(rule) for rule in found.rules] == ["/k/ is [ɣ] where a voiceless sound follows the sound after"]


def test_a_rule_is_stated_of_the_sounds_underneath_where_its_cause_is_dropped() -> None:
    found = alternations.underlying(words("məm-bəli=act-buy mən-dapat=act-get məŋ-ɡali=act-dig məm-ukul=act-hit mən-ulis=act-write məŋ-irim=act-send "
                                          "pukul=hit tulis=write kirim=send bəli=buy dapat=get ɡali=dig pakai=use bat͡ʃa=read tari=dance"))
    assert found is not None and parts(found, "hit", "write", "send") == ["pukul", "tulis", "kirim"]
    under = [rule for rule in found.rules if rule.under]
    assert len(under) == 2 and all(str(rule).endswith(", by the sounds underneath") for rule in under)
    assert [found.said(["act", stem]).replace(" ", "") for stem in ("use", "dance", "read")] == ["məmakai", "mənari", "məmbat͡ʃa"]


def test_a_sound_is_like_the_next_of_its_kind_after() -> None:
    found = alternations.underlying(words("s-apa=he-run s-iku=he-sit ʃ-apiʃo=he-plant ʃ-ukuʃ=he-dig s-omo=he-eat ʃ-emeʃa=he-walk ana=sing oloʃ=cut"))
    assert found is not None
    assert [alternations.worded(rule) for rule in found.rules] == ["/s/ is [ʃ] where the sibilant after is a postalveolar consonant"]
    assert found.said(["he", "sing"]) == "s a n a" and found.said(["he", "cut"]) == "ʃ o l o ʃ"


def test_a_sound_joins_a_kind_one_of_which_stands_earlier_and_that_rule_comes_first() -> None:
    found = alternations.underlying(words("kud-idi=bite-did kun-ini=plant-did sos-ele=search-did non-ene=pick-did suk-idi=wash-did tum-ini=send-did "
                                          "bud-idi=hit-did nik-ini=grind-did lob-a=fish-now meŋɡ-a=hate-now kud-a=bite-now kun-a=plant-now"))
    assert found is not None
    assert [alternations.worded(rule) for rule in found.rules][0] == "/l/ is [n] where a nasal stands earlier in the word"
    assert "/l/ is [d] before a close vowel" in map(alternations.worded, found.rules)
    assert found.said(["fish", "did"]) == "l o b e l e" and found.said(["hate", "did"]) == "m e ŋ ɡ e n e"


def test_a_sound_is_put_in_between_two_sounds_of_one_class_of_two_terms() -> None:
    found = alternations.underlying(words("at-eiti=to-go ad-bekti=to-run at-koʃti=to-strain ad-ɡauti=to-get ati-duoti=to-give ati-traukti=to-pull "
                                          "at-praʃiti=to-ask at-neʃti=to-carry dirbti=work barti=scold leisti=let"))
    assert found is not None and parts(found, "to") == ["at"]
    assert "[i] is put in between two coronal plosive consonants" in map(alternations.worded, found.rules)
    assert [found.said(["to", stem]).replace(" ", "") for stem in ("work", "scold", "let")] == ["atidirbti", "adbarti", "atleisti"]


def test_of_two_rules_that_hold_the_earlier_is_followed() -> None:
    first, second = Rule("a", "e", None, frozenset({"consonant"})), Rule("a", "o", None, frozenset({"nasal"}))
    assert alternations.Underlying({"x": ("a", "n")}, (first, second)).said(["x"]) == "e n"
    assert alternations.Underlying({"x": ("a", "n")}, (second, first)).said(["x"]) == "o n"


def test_words_that_contradict_one_another_have_no_answer() -> None:
    assert alternations.underlying(words("ʃi=four bʃi-ɡu=four-nine bʃi-ta=four-two ʃi-ta=four-two")) is None


def test_where_no_account_stands_there_is_no_answer() -> None:
    assert alternations.underlying(words("pa-t=x-y pa-k=x-y pa-t=z-y pa-k=z-y")) is None


def test_the_kernel_finds_underlying_forms_and_says_a_word_of_the_parts() -> None:
    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    forms, glosses = zip(*DEVOICING, strict=True)
    asked = Request(UNDER.type(), ((seq_type(CUT.type()), forms), (seq_type(GLOSS.type()), glosses)), required=frozenset({0, 1}))
    found = through(kernel, Workspace(), budget=4)(asked).value
    assert "".join(found.parts["wheel"]) == "rad"
    asked = Request(IPA.type(), ((UNDER.type(), found), (GLOSS.type(), "day-s")), required=frozenset({0, 1}))
    assert through(kernel, Workspace(), budget=4)(asked).value == "t a ɡ ə"
