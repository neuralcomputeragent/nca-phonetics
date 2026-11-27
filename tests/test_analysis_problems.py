"""Problems of the kind a first course in phonology sets, each a short word list rebuilt from memory of the usual ones.

For every problem: the words, the phonemes said more than one way, and surroundings (the sound before, the sound
after, ``#`` for the edge of a word) with the way the phoneme is said there. The analysis is right when it joins
exactly those phonemes and gives every surrounding its way, whichever way it calls the home one."""
from __future__ import annotations

import pytest

from nca_phonetics import analysis

Problem = tuple[str, tuple[tuple[str, ...], ...], tuple[tuple[str, str, str], ...]]

PROBLEMS: dict[str, Problem] = {
    "Korean l and ɾ": (
        "mul pal tal kil sul mal il ilkop mulkoki kalpi saɾam uɾi iɾɯm kiɾi noɾe taɾi meɾi paɾam kɯɾim "
        "haɾu ɾatio ɾupi",
        (("l", "ɾ"),),
        (("a", "a", "ɾ"), ("#", "u", "ɾ"), ("i", "ɯ", "ɾ"), ("u", "#", "l"), ("a", "p", "l"), ("i", "k", "l"),)),
    "Tohono O'odham t d": (
        "tatai t\u0361ʃihan d\u0361ʒisk tatal t\u0361ʃuːli dakpon doʔaɡ d\u0361ʒɨwa t\u0361ʃɨkid taːpan toha toɲi d\u0361ʒumali hɨdod "
        "t\u0361ʃiposid tokit t\u0361ʃuk",
        (("t", "t\u0361ʃ"), ("d", "d\u0361ʒ"),),
        (("#", "i", "t\u0361ʃ"), ("a", "u", "t\u0361ʃ"), ("#", "ɨ", "t\u0361ʃ"), ("#", "a", "t"),
         ("a", "o", "t"), ("i", "#", "t"), ("#", "i", "d\u0361ʒ"), ("u", "u", "d\u0361ʒ"),
         ("#", "ɨ", "d\u0361ʒ"), ("#", "a", "d"), ("ɨ", "o", "d"), ("i", "#", "d"),)),
    "Canadian French t d": (
        "pət\u0361si t\u0361sy d\u0361zi d\u0361zy tu du te de ta dat t\u0361sip d\u0361zifisil tɔ do t\u0361syb d\u0361zyr tut part\u0361si "
        "mod\u0361zi ete kado atak",
        (("t", "t\u0361s"), ("d", "d\u0361z"),),
        (("#", "i", "t\u0361s"), ("a", "y", "t\u0361s"), ("#", "u", "t"), ("#", "e", "t"), ("u", "#", "t"),
         ("a", "a", "t"), ("#", "i", "d\u0361z"), ("o", "y", "d\u0361z"), ("#", "u", "d"), ("#", "e", "d"),
         ("a", "o", "d"),)),
    "Japanese t, s, h": (
        "tatami teɡami totemo t\u0361sukue t\u0361ʃit\u0361ʃi mat\u0361su ut\u0361ʃi tet\u0361sudau ʃita nat\u0361su kat\u0361ʃi "
        "tomodat\u0361ʃi otoko t\u0361sut\u0361sumu ato kata te t\u0361suɡi t\u0361ʃizu deɡut\u0361ʃi sake sora suʃi ase ʃio ʃima "
        "sense kusa soto ʃiro hana heta hoʃi ɸune ɸuku çito çi ha hon saiɸu koçi çima ɸuta hako",
        (("t", "t\u0361s", "t\u0361ʃ"), ("s", "ʃ"), ("h", "ç", "ɸ"),),
        (("#", "i", "t\u0361ʃ"), ("a", "i", "t\u0361ʃ"), ("#", "u", "t\u0361s"), ("a", "u", "t\u0361s"),
         ("#", "a", "t"), ("o", "e", "t"), ("a", "o", "t"), ("#", "i", "ʃ"), ("u", "i", "ʃ"), ("#", "a", "s"),
         ("u", "u", "s"), ("a", "e", "s"), ("#", "i", "ç"), ("o", "i", "ç"), ("#", "u", "ɸ"), ("i", "u", "ɸ"),
         ("#", "a", "h"), ("#", "e", "h"), ("#", "o", "h"),)),
    "German ç and x": (
        "ɪç naxt buːx bʏçɐ mɪlç dax lɔx lœçɐ rɛçt dʊrç hoːx høːçst kuːxən ʃprɛçən maxən zɪçɐ laxən "
        "brɛçən raʊxən raɪç mançmaːl",
        (("x", "ç"),),
        (("ɪ", "#", "ç"), ("ɛ", "t", "ç"), ("l", "#", "ç"), ("œ", "ɐ", "ç"), ("a", "t", "x"), ("uː", "#", "x"),
         ("ɔ", "#", "x"), ("ʊ", "ə", "x"),)),
    "Mokilese voiceless vowels": (
        "pi\u0325san tu\u0325pu\u0325kta pu\u0325ko ki\u0325sa su\u0325pwo kamwɔki\u0325ti uduk kaskas poki pil apid lud\u0361ʒuk",
        (("i", "i\u0325"), ("u", "u\u0325"),),
        (("p", "s", "i\u0325"), ("k", "t", "i\u0325"), ("p", "l", "i"), ("k", "#", "i"), ("p", "d", "i"),
         ("t", "p", "u\u0325"), ("p", "k", "u\u0325"), ("d", "k", "u"), ("#", "d", "u"), ("l", "d\u0361ʒ", "u"),)),
    "Ganda l and r": (
        "kola lwana buːlira lja luːla omuɡole lumonde edːwaliro oluɡanda olulimi wulira beːra "
        "d\u0361ʒːukira erjato omuliro efːirimbi emːeːri eradːu wawaːbira laɡira",
        (("l", "r"),),
        (("i", "a", "r"), ("e", "a", "r"), ("eː", "i", "r"), ("a", "i", "l"), ("u", "i", "l"), ("o", "a", "l"),
         ("#", "a", "l"),)),
    "Hindi aspiration": (
        "pal pʰal bal kan kʰan tal tʰal dal kal ɡal t\u0361ʃal t\u0361ʃʰal",
        (),
        ()),
    "Brazilian Portuguese t d": (
        "t\u0361ʃia d\u0361ʒia tudu dadu t\u0361ʃipu pɔt\u0361ʃi pɔd\u0361ʒi tɛla data moda mat\u0361ʃiz nɔjt\u0361ʃi tɔdu d\u0361ʒita dedu "
        "tɛtu d\u0361ʒizia toka duru sɛt\u0361ʃi sidad\u0361ʒi",
        (("t", "t\u0361ʃ"), ("d", "d\u0361ʒ"),),
        (("#", "i", "t\u0361ʃ"), ("ɔ", "i", "t\u0361ʃ"), ("#", "u", "t"), ("#", "ɛ", "t"), ("a", "a", "t"),
         ("ɛ", "u", "t"), ("#", "i", "d\u0361ʒ"), ("a", "i", "d\u0361ʒ"), ("#", "u", "d"), ("#", "e", "d"),
         ("o", "a", "d"),)),
    "Malay nasalized vowels": (
        "ma\u0303kan na\u0303si mi\u0303nu\u0303m ŋa\u0303ŋa\u0303 ma\u0303lam bapa lari tidur kaki na\u0303ma\u0303 mu\u0303ka buka pintu ana\u0303k bulan "
        "ikan mi\u0303mpi nu\u0303sa",
        (("a", "a\u0303"), ("i", "i\u0303"), ("u", "u\u0303"),),
        (("m", "k", "a\u0303"), ("n", "#", "a\u0303"), ("ŋ", "ŋ", "a\u0303"), ("b", "p", "a"), ("#", "n", "a"),
         ("k", "n", "a"), ("m", "n", "i\u0303"), ("t", "d", "i"), ("p", "n", "i"), ("m", "k", "u\u0303"),
         ("b", "k", "u"), ("b", "l", "u"),)),
    "Spanish b and ɡ": (
        "beso aβa loβo bomba kaβo saβana ambos bola uβa baŋko ɡato laɣo aɣwa teŋɡo ɡola maɣo ɡrande "
        "seɣir aŋɡulo alɣo alβa boka ɡota",
        (("b", "β"), ("ɡ", "ɣ"),),
        (("a", "a", "β"), ("o", "o", "β"), ("l", "a", "β"), ("#", "e", "b"), ("m", "o", "b"), ("a", "o", "ɣ"),
         ("e", "i", "ɣ"), ("l", "o", "ɣ"), ("#", "a", "ɡ"), ("ŋ", "o", "ɡ"),)),
    "English clear and dark l": (
        "lif læf lʊk sɪli fiːɫ mɪɫk pʊɫ bɛɫ hɛɫp lɛt blu fɔɫs lɔ koɫd ple fʊɫ lɪp bɪli",
        (("l", "ɫ"),),
        (("iː", "#", "ɫ"), ("ɪ", "k", "ɫ"), ("o", "d", "ɫ"), ("#", "i", "l"), ("b", "u", "l"), ("ɪ", "i", "l"),
         ("#", "æ", "l"),)),
    "Kongo t s z": (
        "tobola t\u0361ʃina kesoka nkoʃi nzwetu aʒimola kunezulu tanu zeŋɡa ʒima kasu t\u0361ʃiba nselele lolonʒi "
        "zevo",
        (("t", "t\u0361ʃ"), ("s", "ʃ"), ("z", "ʒ"),),
        (("#", "i", "t\u0361ʃ"), ("#", "o", "t"), ("#", "a", "t"), ("o", "i", "ʃ"), ("e", "o", "s"),
         ("a", "u", "s"), ("n", "e", "s"), ("a", "i", "ʒ"), ("#", "i", "ʒ"), ("n", "i", "ʒ"), ("e", "u", "z"),
         ("#", "e", "z"), ("n", "w", "z"),)),
    "Old English fricatives": (
        "fiːf wulf wulvas oːver θæt baːθ baːðian broːðor θiŋɡ huːs huːzian riːzan sæt hlaːf hlaːvord "
        "æfter sunu knixt wiːf wiːves kyssan fæst",
        (("f", "v"), ("ð", "θ"), ("s", "z"),),
        (("oː", "e", "v"), ("l", "a", "v"), ("#", "iː", "f"), ("iː", "#", "f"), ("æ", "t", "f"),
         ("aː", "i", "ð"), ("oː", "o", "ð"), ("#", "æ", "θ"), ("aː", "#", "θ"), ("uː", "i", "z"),
         ("iː", "a", "z"), ("#", "æ", "s"), ("uː", "#", "s"), ("æ", "t", "s"),)),
    "Swampy Cree stops": (
        "niska kodak asabaːp wasko paskwaːw niːɡi koːɡoːs tahki namwaːt\u0361ʃ ospwaːɡan "
        "mid\u0361ʒiht\u0361ʃij mibit nabeːw aːbihtaːw nisto t\u0361ʃiːɡahiɡan adim pimiː mide oːɡik t\u0361ʃiːmaːn waːbos "
        "miːd\u0361ʒiwin",
        (("b", "p"), ("d", "t"), ("k", "ɡ"), ("d\u0361ʒ", "t\u0361ʃ"),),
        (("a", "aː", "b"), ("i", "i", "b"), ("#", "a", "p"), ("aː", "#", "p"), ("s", "w", "p"), ("o", "a", "d"),
         ("i", "e", "d"), ("#", "a", "t"), ("i", "#", "t"), ("s", "o", "t"), ("h", "aː", "t"), ("iː", "i", "ɡ"),
         ("oː", "oː", "ɡ"), ("#", "o", "k"), ("a", "#", "k"), ("s", "o", "k"), ("h", "i", "k"),
         ("i", "i", "d\u0361ʒ"), ("iː", "i", "d\u0361ʒ"), ("#", "iː", "t\u0361ʃ"), ("aː", "#", "t\u0361ʃ"),
         ("h", "i", "t\u0361ʃ"),)),
    "Korean stops": (
        "pap abəd\u0361ʒi kaɡu pabo tal ədi kalbi kamd\u0361ʒa inɡan tambɛ t\u0361ʃip kuk kudu pada nabi hanɡuk "
        "ʃid\u0361ʒak t\u0361ʃadu kot",
        (("b", "p"), ("d", "t"), ("k", "ɡ"), ("d\u0361ʒ", "t\u0361ʃ"),),
        (("a", "o", "b"), ("l", "i", "b"), ("m", "ɛ", "b"), ("#", "a", "p"), ("a", "#", "p"), ("ə", "i", "d"),
         ("u", "u", "d"), ("#", "a", "t"), ("o", "#", "t"), ("a", "u", "ɡ"), ("n", "a", "ɡ"), ("#", "a", "k"),
         ("u", "#", "k"), ("ə", "i", "d\u0361ʒ"), ("m", "a", "d\u0361ʒ"), ("#", "i", "t\u0361ʃ"),)),
    "Sindhi": (
        "pənu vəd\u0361ʒu ʃeki ɡədo dəru pʰənu təru kʰəto bəd\u0361ʒu bənu bət\u0361ʃu d\u0361ʒəd\u0361ʒu",
        (),
        ()),
    "Russian i and ɨ": (
        "bʲitʲ bɨtʲ mʲil mɨl tɨ ivan sɨn sʲinʲij vɨ vʲidʲetʲ lʲist lɨsɨj ʒɨr pʲitʲ pɨl dɨm dʲikʲij rɨba "
        "rʲis iɡra",
        (("i", "ɨ"),),
        (("bʲ", "tʲ", "i"), ("#", "v", "i"), ("sʲ", "nʲ", "i"), ("#", "ɡ", "i"), ("b", "tʲ", "ɨ"),
         ("s", "n", "ɨ"), ("t", "#", "ɨ"), ("r", "b", "ɨ"),)),
    "Spanish ɾ and r": (
        "peɾo pero kaɾo karo rosa ropa tɾes pɾonto maɾ koɾo koro rana ɡɾande",
        (),
        ()),
    "English dental n": (
        "tɛn tɛn\u032aθ mʌn\u032aθ mʌni nɛt sɪn pænt ænd wɪn sɛvən\u032aθ ɪlɛvən\u032aθ fʌn bɛnt plɪn\u032aθ nɒt bænd",
        (("n", "n\u032a"),),
        (("ɛ", "θ", "n\u032a"), ("ʌ", "θ", "n\u032a"), ("ə", "θ", "n\u032a"), ("ɛ", "#", "n"), ("#", "ɛ", "n"),
         ("æ", "t", "n"), ("æ", "d", "n"), ("ʌ", "i", "n"),)),
    "Mohawk stops": (
        "oliːdeʔ zahset ɡaːlis odahsa wisk deɡeni aplam ojaːɡan ohjoːtsah labahbet sduːha d\u0361ʒiks "
        "desdaʔn deːzekw",
        (("d", "t"), ("k", "ɡ"), ("b", "p"),),
        (("iː", "e", "d"), ("#", "e", "d"), ("s", "uː", "d"), ("e", "#", "t"), ("oː", "s", "t"),
         ("#", "aː", "ɡ"), ("e", "e", "ɡ"), ("s", "#", "k"), ("i", "s", "k"), ("e", "w", "k"), ("a", "a", "b"),
         ("h", "e", "b"), ("a", "l", "p"),)),
    "Tongan t and s": (
        "tauhi sino totonu sisi motu mosimosi motomoto fata movete misi pasi fesi sili tuli tohi taha",
        (("s", "t"),),
        (("#", "i", "s"), ("o", "i", "s"), ("a", "i", "s"), ("#", "a", "t"), ("o", "o", "t"), ("e", "e", "t"),
         ("#", "u", "t"),)),
    "Greenlandic vowels": (
        "ivnaq ipeʁaq imaq tuluvaq itumaq nuna iseʁaq iɡa sava qasaloq sakiak uɡsik neʁdloq oʁpik maʁaq "
        "ikusik qilaluvaq",
        (("e", "i"), ("o", "u"),),
        (("p", "ʁ", "e"), ("s", "ʁ", "e"), ("#", "v", "i"), ("k", "a", "i"), ("s", "k", "i"), ("q", "l", "i"),
         ("l", "q", "o"), ("#", "ʁ", "o"), ("t", "l", "u"), ("n", "n", "u"), ("#", "ɡ", "u"),)),
}


def way(found: analysis.Analysis, sound: str, before: str, after: str) -> str | None:
    """How the phoneme that ``sound`` belongs to is said between two neighbours, by the analysis."""
    for phoneme in found.phonemes:
        if sound in phoneme:
            holding = [rule.there for rule in found.rules if rule.there in phoneme and rule.holds(before, after)]
            return holding[0] if len(holding) == 1 else phoneme[0] if not holding else None
    return None


@pytest.mark.parametrize("name", PROBLEMS)
def test_a_course_problem_is_solved(name: str) -> None:
    words, groups, surroundings = PROBLEMS[name]
    found = analysis.analysed(words.split())
    assert {frozenset(phoneme) for phoneme in found.phonemes if len(phoneme) > 1} == \
        {frozenset(analysis.heard(sound)[0] for sound in group) for group in groups}
    for before, after, meant in surroundings:
        assert way(found, analysis.heard(meant)[0], before, after) == analysis.heard(meant)[0], (before, after, meant)
