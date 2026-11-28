"""An account's rules said once of the class of sounds that change alike."""
from __future__ import annotations

from nca_phonetics import alternations, stating


def words(text: str) -> list[tuple[str, str]]:
    return [(word.split("=")[0], word.split("=")[1]) for word in text.split()]


def test_sounds_that_change_alike_in_one_place_are_stated_as_their_class() -> None:
    found = alternations.underlying(words("kalap=hat kalab-ban=hat-in kalap-toːl=hat-from kuːt=well kuːd-ban=well-in kuːt-toːl=well-from "
                                          "rab=captive rab-ban=captive-in rap-toːl=captive-from kaːd=tub kaːd-ban=tub-in kaːt-toːl=tub-from "
                                          "ʃaːr=mud ʃaːr-ban=mud-in ʃaːr-toːl=mud-from"))
    assert found is not None
    assert "voiced plosives are voiceless before a voiceless sound" in stating.stated(found)


def test_sounds_dropped_alike_are_stated_as_their_class() -> None:
    found = alternations.underlying(words("aɸi=embrace aɸit-ia=embrace-d hopu=catch hopuk-ia=catch-d aru=follow arum-ia=follow-d tohu=point "
                                          "tohuŋ-ia=point-d mau=carry maur-ia=carry-d"))
    assert found is not None and stating.stated(found) == ["consonants are dropped at the end of a word"]


def test_a_rule_alone_keeps_its_words() -> None:
    found = alternations.underlying(words("mat=bed mas-i=bed-my mat-u=bed-your lot=cow los-i=cow-my lot-u=cow-your kap=axe kap-i=axe-my "
                                          "kap-u=axe-your nes=pin nes-i=pin-my nes-u=pin-your"))
    assert found is not None and stating.stated(found) == [alternations.worded(rule) for rule in found.rules]
