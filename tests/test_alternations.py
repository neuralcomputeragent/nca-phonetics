"""Underlying forms held against problems of the kinds a first course sets, each with a known answer."""
from __future__ import annotations

from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import CUT, GLOSS, IPA, UNDER, alternations
from nca_phonetics.surroundings import Rule, heard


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
    assert [alternations.worded(rule) for rule in found.rules][0] == "/l/ is [n] where a nasal consonant stands earlier in the word"
    assert "/l/ is [d] before a close vowel" in map(alternations.worded, found.rules)
    assert found.said(["fish", "did"]) == "l o b e l e" and found.said(["hate", "did"]) == "m e ŋ ɡ e n e"


def test_a_sound_is_put_in_between_two_sounds_of_one_class_of_two_terms() -> None:
    found = alternations.underlying(words("at-eiti=to-go ad-bekti=to-run at-koʃti=to-strain ad-ɡauti=to-get ati-duoti=to-give ati-traukti=to-pull "
                                          "at-praʃiti=to-ask at-neʃti=to-carry dirbti=work barti=scold leisti=let"))
    assert found is not None and parts(found, "to") == ["at"]
    assert "[i] is put in between two coronal plosive consonants" in map(alternations.worded, found.rules)
    assert [found.said(["to", stem]).replace(" ", "") for stem in ("work", "scold", "let")] == ["atidirbti", "adbarti", "atleisti"]


def test_a_sound_said_each_time_as_the_sound_after_it_is_one_rule() -> None:
    found = alternations.underlying(words("al-qamar=the-moon al-baːb=the-door al-kitaːb=the-book al-walad=the-boy al-fiːl=the-elephant aʃ-ʃams=the-sun "
                                          "ad-daːr=the-house as-sana=the-year an-nuːr=the-light at-tiːn=the-fig zajt=oil raʒul=man madrasa=school"))
    assert found is not None and parts(found, "the") == ["al"]
    assert [alternations.worded(rule) for rule in found.rules] == ["/l/ is said as the next sound before a coronal sound"]
    assert [found.said(["the", noun]).replace(" ", "") for noun in ("oil", "man", "school")] == ["azzajt", "arraʒul", "almadrasa"]


def test_a_sound_joins_what_it_gains_from_a_sound_earlier_whatever_stands_between() -> None:
    found = alternations.underlying(words("talo-ssa=house-in kylæ-ssæ=village-in pøytæ-ssæ=table-in katu-ssa=street-in tuoli-ssa=chair-in "
                                          "metsæ-ssæ=forest-in koti-ssa=home-in tie-ssæ=road-in kivi-ssæ=stone-in talo-lla=house-on "
                                          "kylæ-llæ=village-on lasi=glass jærvi=lake"))
    assert found is not None
    assert [alternations.worded(rule) for rule in found.rules] == ["/æ/ is [a] where a nonfront vowel stands earlier in the word"]
    assert [found.said(names.split("-")).replace(" ", "") for names in ("glass-in", "lake-in", "chair-on", "road-on")] \
        == ["lasissa", "jærvissæ", "tuolilla", "tiellæ"]


def test_the_two_sets_of_vowels_by_tongue_root_are_classes() -> None:
    found = alternations.underlying(words("o-di=he-eat o-tu=he-pull o-se=he-say o-ko=he-fight ɔ-bɪ=he-ask ɔ-tʊ=he-throw ɔ-wɔ=he-pierce ɔ-kɛ=he-go "
                                          "e-di=it-eat ɛ-bɪ=it-ask e-ko=it-fight ɛ-wɔ=it-pierce fi=leave sʊ=cry"))
    assert found is not None
    assert all(rule.last in ({"tense"}, {"lax"}) and rule.onward for rule in found.rules)
    assert [found.said(names.split("-")).replace(" ", "") for names in ("he-leave", "he-cry", "it-say", "it-go")] == ["ofi", "ɔsʊ", "ese", "ɛkɛ"]


def test_a_sound_only_where_a_rule_gives_it_is_the_rules_sound_underneath_at_an_edge_and_not_within_a_part() -> None:
    found = alternations.underlying(words("n-daba=I-see ku-laba=to-see n-dima=I-dig ku-lima=to-dig m-bala=I-count ku-bala=to-count n-tema=I-cut "
                                          "ku-tema=to-cut ŋ-kola=I-do ku-kola=to-do n-sika=I-pull ku-sika=to-pull m-pa=I-give ku-pa=to-give "
                                          "ku-leta=to-bring ku-ɡula=to-buy ku-buza=to-ask"))
    assert found is not None and "/d/ is [l] after a vowel" in map(alternations.worded, found.rules)
    assert parts(found, "bring", "do") == ["deta", "kola"]
    assert [found.said(["I", verb]).replace(" ", "") for verb in ("bring", "buy", "ask")] == ["ndeta", "ŋɡula", "mbuza"]


def test_a_sound_of_every_class_the_changed_sounds_share_is_changed_as_the_nearest_of_them() -> None:
    found = alternations.underlying(words("kot-a=bite-now kot͡ʃ-i=bite-did mas-a=wash-now maʃ-i=wash-did loz-a=throw-now loʒ-i=throw-did tub-a=hit-now "
                                          "tub-i=hit-did nik-a=grind-now nik-i=grind-did sum-a=buy-now sum-i=buy-did pat-a=shut-now pat͡ʃ-i=shut-did "
                                          "ked-a=cut-now bis-a=turn-now vut-a=return-now"))
    assert found is not None and "/d/ is [d͡ʒ] before a front vowel" in map(alternations.worded, found.rules)
    assert [found.said([verb, "did"]).replace(" ", "") for verb in ("turn", "return", "cut", "hit")] == ["biʃi", "vut͡ʃi", "ked͡ʒi", "tubi"]


def test_a_rule_may_hold_only_where_two_parts_meet() -> None:
    found = alternations.underlying(words("pat=field pat͡ʃ-i=field-it pat-e=field-at kot=place kot͡ʃ-i=place-it kot-e=place-at mit=bottom "
                                          "mit͡ʃ-i=bottom-it mit-e=bottom-at mati=knot mati-e=knot-at titi=step titi-e=step-at sot-e=pot-at"))
    assert found is not None
    assert [alternations.worded(rule) for rule in found.rules] == ["/t/ is [t͡ʃ] before a close vowel, where two parts meet"]
    assert found.said(["pot", "it"]) == "s o t͡ʃ i" and found.said(["knot"]) == "m a t i" and found.said(["step", "at"]) == "t i t i e"


def test_a_plain_rule_of_the_sounds_underneath_is_trusted_before_two_places_joined() -> None:
    found = alternations.underlying(words("pla=flat plan-a=flat-she fi=fine fin-a=fine-she bo=good bon-a=good-she pun=point punt-et=point-little "
                                          "kam=field kamp-et=field-little san=holy sant-a=holy-she al=tall alt-a=tall-she pont-et=bridge-little "
                                          "kuzin-a=cousin-she ɡat=cat ɡat-et=cat-little kap=head kap-et=head-little kru=raw kru-a=raw-she"))
    assert found is not None and parts(found, "flat", "point", "field", "tall") == ["plan", "punt", "kamp", "alt"]
    stated = [alternations.worded(rule) for rule in found.rules]
    assert "/n/ is dropped at the end of a word, by the sounds underneath" in stated and "/t/ is dropped after a consonant at the end of a word" in stated
    assert [found.said([noun]).replace(" ", "") for noun in ("bridge", "cousin", "point")] == ["pon", "kuzi", "pun"]


def test_changes_alike_are_one_rule_and_a_vowels_nasality_is_kin_to_a_nasal() -> None:
    found = alternations.underlying(words("bõ=good bon-a=good-she fĩ=fine fin-a=fine-she plã=flat plan-a=flat-she nõ=name nom-a=name-she pat=paw "
                                          "pat-a=paw-she lu=wolf lu-a=wolf-she brun-a=brown-she dam-a=lady-she"))
    assert found is not None and parts(found, "good", "name") == ["bon", "nom"]
    nasal = "before a nasal consonant where the sound after ends the word, by the sounds underneath"
    assert sorted(rule.elsewhere for rule in found.rules if str(rule).endswith(nasal)) == ["a", "i", "o", "u"]
    assert [found.said([name]).replace(" ", "") for name in ("brown", "lady", "paw", "wolf")] == ["".join(heard(word)) for word in ("brũ", "dã", "pat", "lu")]


def test_an_account_whose_words_do_not_come_back_is_tried_with_one_rule_stated_otherwise() -> None:
    found = alternations.underlying(words("dis-ponoː=apart-put dis-tineoː=apart-hold dis-kernoː=apart-sift diː-mittoː=apart-send "
                                          "diː-ɡeroː=apart-carry diː-ruoː=apart-rush duːkoː=lead kurroː=run moweoː=move"))
    assert found is not None and parts(found, "apart") == ["dis"]
    assert "/s/ is dropped before a voiced sound" in map(alternations.worded, found.rules)
    assert [found.said(["apart", verb]).replace(" ", "") for verb in ("lead", "run", "move")] == ["diːduːkoː", "diskurroː", "diːmoweoː"]


def test_the_end_of_a_syllable_is_one_place() -> None:
    found = alternations.underlying(words("sap=stalk sap-ɯ=stalk-his at=horse at-ɯ=horse-his kitap=book kitab-ɯ=book-his kitap-lar=book-s kanat=wing "
                                          "kanad-ɯ=wing-his kanat-lar=wing-s sat͡ʃ=hair sat͡ʃ-ɯ=hair-his tat͡ʃ=crown tad͡ʒ-ɯ=crown-his tat͡ʃ-lar=crown-s "
                                          "ajak=foot aja-ɯ=foot-his ajak-lar=foot-s kab-ɯ=vessel-his tabak-lar=plate-s"))
    assert found is not None and parts(found, "book", "wing", "crown", "foot") == ["kitab", "kanad", "tad͡ʒ", "ajak"]
    assert "/b/ is [p] at the end of a word, or before a consonant" in map(alternations.worded, found.rules)
    assert [found.said(names.split("-")).replace(" ", "") for names in ("vessel", "vessel-s", "plate-his")] == ["kap", "kaplar", "tabaɯ"]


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


def test_what_a_part_has_underneath_is_read_where_the_parts_differ() -> None:
    found = alternations.underlying(words("tan=sand tam-pa=sand-with tan-ta=sand-at taŋ-ka=sand-to lom=salt lom-pa=salt-with lon-ta=salt-at "
                                          "loŋ-ka=salt-to kiŋ=ice kim-pa=ice-with kin-ta=ice-at kiŋ-ka=ice-to sel=sun sel-pa=sun-with sel-ta=sun-at "
                                          "sel-ka=sun-to pam=milk"))
    assert found is not None and parts(found, "sand", "salt", "ice") == ["tan", "lom", "kiŋ"]  # as the bare word says them
    assert found.said(["milk", "to"]) == "p a ŋ k a" and found.said(["milk", "at"]) == "p a n t a"


def test_a_sound_met_only_where_a_rule_gives_it_is_the_rules_sound_underneath() -> None:
    found = alternations.underlying(words("pɛt=foot pet-a=foot-of pɛt-ka=foot-to mɔl=hand mol-a=hand-of mɔl-ka=hand-to sin=eye sin-a=eye-of "
                                          "sin-ka=eye-to se=tea se-ka=tea-to no=well no-ka=well-to ker-a=door-of tɔp=roof"))
    assert found is not None
    assert found.said(["door"]) == "k ɛ r" and found.said(["door", "to"]) == "k ɛ r k a" and found.said(["roof", "of"]) == "t o p a"


def test_a_sound_dropped_after_the_same_sound_is_dropped_whichever_it_is() -> None:
    found = alternations.underlying(words("mat=house mat-a=house-at mat-ka=house-to mat-pa=house-from lop=sea lop-ta=sea-at lop-ka=sea-to "
                                          "sek=tree sek-ta=tree-at sek-a=tree-to sek-pa=tree-from nu=hill nu-ta=hill-at nu-ka=hill-to nu-pa=hill-from"))
    assert found is not None and "/t/ is dropped after the same sound" in [alternations.worded(rule) for rule in found.rules]
    assert found.said(["sea", "from"]) == "l o p a"  # a consonant never seen dropped


def test_a_sound_loses_what_a_later_sound_has() -> None:
    found = alternations.underlying(words("pʰal=leaf pal-tʰa=leaf-at pʰal-na=leaf-of kʰun=bone kun-tʰa=bone-at kʰun-na=bone-of mal=fish "
                                          "mal-tʰa=fish-at mal-na=fish-of pal=stone pal-tʰa=stone-at pal-na=stone-of tʰum-na=well-of"))
    assert found is not None and parts(found, "leaf", "stone") == ["pʰal", "pal"]
    assert found.said(["well", "at"]) == "t u m tʰ a"


def test_a_glide_put_in_beside_its_kin_vowel_outweighs_a_glide_dropped() -> None:
    found = alternations.underlying(words("mati=eye mati-ja=eye-the mati-ta=eye-at sulu=arm sulu-wa=arm-the sulu-ta=arm-at pone=nose "
                                          "pone-ja=nose-the tako=hand tako-wa=hand-the lan=ear lan-a=ear-the lan-ta=ear-at banja=river tapwa=stone"))
    assert found is not None and parts(found, "the") == ["a"]


def test_a_change_is_carried_to_a_sound_of_the_plainest_class_where_its_like_is_met() -> None:
    found = alternations.underlying(words("tal=valley taːl-a=valley-s tal-ta=valley-at mon=hill moːn-a=hill-s maːn=moon maːn-a=moon-s "
                                          "maːn-ta=moon-at siːr=river siːr-a=river-s kup=cup kuːp-a=cup-s pes=leg"))
    assert found is not None and parts(found, "valley", "moon") == ["tal", "maːn"]
    assert found.said(["leg", "s"]) == "p eː s a"  # no long e among the words, but long vowels are


def test_a_consonant_is_underneath_as_it_is_said_before_a_vowel() -> None:
    found = alternations.underlying(words("paŋ=bread pan-e=bread-s paŋ-ka=bread-to liŋ=flax lin-e=flax-s liŋ-ka=flax-to tom=book tom-e=book-s "
                                          "tom-ka=book-to nata=cream nata-ka=cream-to sun-e=sound-s"))
    assert found is not None and parts(found, "bread", "flax") == ["pan", "lin"]
    assert found.said(["sound"]) == "s u ŋ"


def test_changes_alike_are_stated_of_the_place_true_of_their_class() -> None:
    found = alternations.underlying(words("tamp=drum tamp-a=drum-of tam-la=drum-at lisk=shell lisk-a=shell-of lis-la=shell-at kun=dog kun-a=dog-of "
                                          "kun-la=dog-at mat=bed mat-a=bed-of mat-la=bed-at port-a=gate-of rent=hook"))
    assert found is not None and "/p/ is dropped between a consonant and a consonant" in [alternations.worded(rule) for rule in found.rules]
    assert found.said(["gate", "at"]) == "p o r l a" and found.said(["bed", "at"]) == "m a t l a"  # t stands before a consonant after a vowel


def test_a_neighbour_that_ends_a_syllable_is_one_place() -> None:
    found = alternations.underlying(words("pin=pen pen-a=pen-of pin-ta=pen-at tim=time tem-a=time-of tim-ta=time-at lin=flax lin-a=flax-of "
                                          "lin-ta=flax-at sel=sun sel-a=sun-of sel-ta=sun-at mit=tea mit-a=tea-of kem-a=horn-of"))
    assert found is not None and parts(found, "pen", "flax") == ["pen", "lin"]
    assert found.said(["horn"]) == "k i m" and found.said(["horn", "at"]) == "k i m t a"


def test_a_sound_is_made_unlike_a_later_sound_of_its_own_kind() -> None:
    found = alternations.underlying(words("kisa=fish na-kisa=no-fish kima=bird la-kima=no-bird tano=tree la-tano=no-tree solu=sun na-solu=no-sun "
                                          "mapi=boat la-mapi=no-boat deku=rock na-deku=no-rock rupin=star tesko=hill"))
    assert found is not None and parts(found, "no") == ["na"]
    assert found.said(["no", "star"]) == "l a r u p i n" and found.said(["no", "hill"]) == "n a t e s k o"


def test_a_sound_at_the_edge_of_a_part_that_the_words_show_one_way_only() -> None:
    found = alternations.underlying(words("ʔata=father sin-ata=their-father ʔilu=house sin-ilu=their-house ʔoru=dog sin-oru=their-dog kira=knife "
                                          "sin-kira=their-knife tabo=rope sin-tabo=their-rope sin-uma=their-field ʔeni=mother"))
    assert found is not None and parts(found, "father", "mother", "field") == ["ata", "eni", "uma"]  # the sound is put in, not underneath
    assert found.said(["field"]) == "ʔ u m a" and found.said(["their", "mother"]) == "s i n e n i"


def test_a_sound_put_in_is_stated_against_the_places_where_another_is_put_in() -> None:
    found = alternations.underlying(words("pam=salt pam-bri=salt-y ton=dust ton-dri=dust-y siŋ-ɡri=frost-y siŋ=frost kol=oil kol-ri=oil-y tu=dew "
                                          "tu-ri=dew-y nem=moss kun=sand"))
    assert found is not None and parts(found, "y") == ["ri"]  # a stop of the nasal's place is put in, not one stop said three ways
    assert found.said(["moss", "y"]) == "n e m b r i" and found.said(["sand", "y"]) == "k u n d r i"


def test_a_vowel_is_put_in_where_two_consonants_would_begin_a_word() -> None:
    found = alternations.underlying(words("itra=leaf su-tra=their-leaf ikla=stone su-kla=their-stone pan=cup su-pan=their-cup ima=aunt "
                                          "su-ima=their-aunt su-pli=their-nut su-tal=their-rod"))
    assert found is not None and parts(found, "leaf", "aunt") == ["tra", "ima"]  # by the two consonants, not by the kind of the first
    assert found.said(["nut"]) == "i p l i" and found.said(["rod"]) == "t a l"


def test_a_vowel_put_in_is_the_vowel_before_said_again() -> None:
    found = alternations.underlying(words("pusun=cloud pusn-i=cloud-y takal=stone takl-i=stone-y nirim=salt nirm-i=salt-y dasan=wood "
                                          "dasan-i=wood-y kebr-i=iron-y lomt-i=dust-y"))
    assert found is not None and parts(found, "cloud", "wood") == ["pusn", "dasan"]
    assert found.said(["iron"]) == "k e b e r" and found.said(["dust"]) == "l o m o t"  # vowels no word showed put in


def test_changes_alike_are_stated_each_by_its_own_sound_underneath() -> None:
    found = alternations.underlying(words("moku=dog mok-uː=dog-his moku-e=dog-her sane=cat sane-u=cat-his san-eː=cat-her tip=bee tip-u=bee-his "
                                          "tip-e=bee-her lodu=ant rike=owl"))
    assert found is not None and parts(found, "his", "her", "dog") == ["u", "e", "moku"]  # two like vowels are one long vowel
    assert found.said(["ant", "his"]) == "l o d uː" and found.said(["owl", "her"]) == "r i k eː" and found.said(["owl", "his"]) == "r i k e u"


def test_changes_that_differ_by_a_near_move_of_place_are_alike() -> None:
    found = alternations.underlying(words("sap=root sab-i=root-my leb=vine leβ-i=vine-my rot=leaf rod-i=leaf-my nud=seed nuð-i=seed-my kam=bud "
                                          "kam-i=bud-my puk=stem puɡ-i=stem-my miɡ=bark miɣ-i=bark-my dop=moss tad=fern"))
    assert found is not None and parts(found, "root", "vine", "seed") == ["sap", "leb", "nud"]  # a chain: each stop one step on
    assert found.said(["moss", "my"]) == "d o b i" and found.said(["fern", "my"]) == "t a ð i"


def test_a_cause_hidden_by_a_later_rule_is_read_underneath() -> None:
    found = alternations.underlying(words(
        "klup=club klub-i=club-s trup=corpse trup-i=corpse-s dom=house dom-i=house-s snop=sheaf snop-i=sheaf-s ʒwup=crib ʒwob-i=crib-s "
        "trut=labor trud-i=labor-s kot=cat kot-i=cat-s lut=ice lod-i=ice-s nos=nose nos-i=nose-s ruk=horn roɡ-i=horn-s wuk=bow wuk-i=bow-s "
        "sok=juice sok-i=juice-s d͡zvon=bell d͡zvon-i=bell-s bur=forest bor-i=forest-s ʒur=soup ʒur-i=soup-s voz-i=cart-s sol-i=salt-s"))
    assert found is not None and parts(found, "crib", "ice", "forest", "club", "bow") == ["ʒwob", "lod", "bor", "klub", "wuk"]
    assert alternations.worded(found.rules[0]) == ("/o/ is [u] before a nonnasal voiced consonant where the sound after ends the word, "
                                                    "by the sounds underneath")
    assert [found.said([stem]).replace(" ", "") for stem in ("cart", "salt")] == ["vus", "sul"]


def test_a_part_is_underneath_as_it_is_before_another_part_where_one_rule_of_the_edge_says_the_rest() -> None:
    found = alternations.underlying(words("taː=tree ta-ni=tree-my soː=sea so-ni=sea-my kira=bird kira-ni=bird-my lon=hill lon-ni=hill-my pe-ni=cup-my"))
    assert found is not None and parts(found, "tree", "sea") == ["ta", "so"]
    assert found.said(["cup"]) == "p eː" and found.said(["bird"]) == "k i r a"
    chain = alternations.underlying(words("kirə=bird kira-ni=bird-my soma=sea somaː-ni=sea-my tup=nut tup-ni=nut-my malə=horse mala-ni=horse-my "
                                          "leka-ni=tree-my ronaː-ni=ship-my"))
    assert chain is not None and parts(chain, "bird", "sea") == ["kira", "somaː"]
    assert [chain.said([stem]).replace(" ", "") for stem in ("tree", "ship")] == ["lekə", "rona"]


def test_a_change_beside_unlike_sounds_is_stated_by_the_classes_that_cover_them() -> None:
    found = alternations.underlying(words(
        "ti-ʃa=tree-at ku-ʃa=hill-at mar-ʃa=sea-at lak-ʃa=rock-at na-sa=moon-at ton-sa=sun-at pel-sa=ice-at de-sa=wind-at ti=tree ku=hill "
        "mar=sea lak=rock na=moon ton=sun pel=ice de=wind ri=mud sok=ash lo=fog"))
    assert found is not None and parts(found, "at") == ["sa"]
    assert [found.said([stem, "at"]).replace(" ", "") for stem in ("mud", "ash", "fog")] == ["riʃa", "sokʃa", "losa"]
