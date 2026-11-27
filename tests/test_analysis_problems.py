"""Problems of the kind a first course in phonology sets, each a short word list rebuilt from memory of the usual ones.

For every problem: the words, the phonemes said more than one way, and surroundings (the sound before, the sound
after, ``#`` for the edge of a word) with the way the phoneme is said there. The analysis is right when it joins
exactly those phonemes and gives every surrounding its way, whichever way it calls the home one. Every problem
here is solved when the analysis is asked about the sounds the problem names: those of its key, or for a problem of
contrasts the pairs in ``NAMED``. Those in ``ALONE`` are also solved with no sound named."""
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
    "Turkish clear and dark l": (
        "ɡøl kɯɫ baɫ bel kuɫ dil soɫ ɡyl ɡelmek aɫmak bilmek buɫmak ølmek oɫmak kɯɫmak ɡylmek",
        (("l", "ɫ"),),
        (("ø", "#", "l"), ("e", "m", "l"), ("i", "#", "l"), ("y", "m", "l"), ("ɯ", "#", "ɫ"), ("a", "m", "ɫ"),
         ("o", "#", "ɫ"), ("u", "m", "ɫ"),)),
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
    "German final devoicing": (
        "ʁaːt ʁaːdəs ʁaːtəs laɪdən laɪtən bʊnt bʊndə bʊntə taːk taːɡə veːk veːɡə liːp liːbə tyːp tyːpən "
        "ʁaʊbən ʁaʊpən",
        (),
        ()),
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
    "Farsi r": (
        "ærteʃ farsi qædri rah ris ruz ahar\u0325 bær\u0325 t\u0361ʃahar\u0325 t\u0361ʃed\u0361ʒur\u0325 ʃir\u0325 ahaɾi bæɾadær\u0325 beɾid biɾæŋɡ "
        "t\u0361ʃeɾa daɾid",
        (("r", "r\u0325", "ɾ"),),
        (("#", "a", "r"), ("æ", "t", "r"), ("d", "i", "r"), ("a", "#", "r\u0325"), ("i", "#", "r\u0325"),
         ("a", "i", "ɾ"), ("e", "a", "ɾ"), ("æ", "a", "ɾ"),)),
    "Burmese nasals": (
        "ma m\u0325a na n\u0325a mi m\u0325i nwe n\u0325we ŋa ŋ\u030aa mjiʔ m\u0325jiʔ",
        (),
        ()),
    "Japanese voiceless vowels": (
        "ki\u0325ta ʃi\u0325ta su\u0325ki ku\u0325sa çi\u0325to t\u0361su\u0325ki kiɡu kuni sud\u0361ʒi ʃima kazu uta iki niku ɸu\u0325ku ki\u0325sa mizu "
        "inu",
        (("i", "i\u0325"), ("u", "u\u0325"),),
        (("k", "t", "i\u0325"), ("ʃ", "t", "i\u0325"), ("ç", "t", "i\u0325"), ("k", "ɡ", "i"), ("ʃ", "m", "i"),
         ("#", "k", "i"), ("k", "#", "i"), ("s", "k", "u\u0325"), ("k", "s", "u\u0325"), ("ɸ", "k", "u\u0325"),
         ("k", "n", "u"), ("s", "d\u0361ʒ", "u"), ("#", "t", "u"), ("k", "#", "u"),)),
    "Totonac voiceless vowels": (
        "t\u0361sapsa\u0325 t\u0361siliŋksa\u0325 kasiti\u0325 kuku\u0325 ɬkaka\u0325 miki\u0325 snapapa\u0325 stapu\u0325 ʃumpi\u0325 taːqʰu\u0325 tukʃɬi\u0325",
        (("a", "a\u0325"), ("i", "i\u0325"), ("u", "u\u0325"),),
        (("s", "#", "a\u0325"), ("k", "#", "a\u0325"), ("t", "#", "i\u0325"), ("k", "#", "i\u0325"),
         ("k", "#", "u\u0325"), ("p", "#", "u\u0325"), ("t\u0361s", "p", "a"), ("k", "s", "a"),
         ("t\u0361s", "l", "i"), ("m", "k", "i"), ("k", "k", "u"), ("ʃ", "m", "u"),)),
    "Angas voiceless sonorants": (
        "mut ntaŋzum\u0325 mbaŋɡa nuŋ\u030a dondon\u0325 tam\u0325 pampam\u0325 lep ʔara ʔar\u0325 kʷal\u0325 fʷan\u0325 ziɡol\u0325 nef ŋɡak lili",
        (("m", "m\u0325"), ("n", "n\u0325"), ("ŋ", "ŋ\u030a"), ("l", "l\u0325"), ("r", "r\u0325"),),
        (("u", "#", "m\u0325"), ("a", "#", "m\u0325"), ("#", "u", "m"), ("a", "p", "m"), ("o", "#", "n\u0325"),
         ("#", "t", "n"), ("o", "d", "n"), ("u", "#", "ŋ\u030a"), ("a", "z", "ŋ"), ("#", "ɡ", "ŋ"),
         ("a", "#", "l\u0325"), ("#", "e", "l"), ("i", "i", "l"), ("a", "#", "r\u0325"), ("a", "a", "r"),)),
    "English vowel length": (
        "bit biːd bɛt bɛːd kæp kæːb mæt mæːd lɪt lɪːd dʌk dʌːɡ rɪp rɪːb lif liːv pɪs pɪːz sit siːd",
        (("i", "iː"), ("ɛ", "ɛː"), ("æ", "æː"), ("ɪ", "ɪː"), ("ʌ", "ʌː"),),
        (("b", "d", "iː"), ("l", "v", "iː"), ("b", "t", "i"), ("l", "f", "i"), ("k", "b", "æː"), ("m", "t", "æ"),
         ("l", "d", "ɪː"), ("p", "z", "ɪː"), ("r", "p", "ɪ"), ("p", "s", "ɪ"), ("b", "d", "ɛː"), ("b", "t", "ɛ"),
         ("d", "ɡ", "ʌː"), ("d", "k", "ʌ"),)),
    "Kazakh k and q": (
        "køl qol kim qɯz køk qar kel eki aq tøk toq kyn qun ɯq bek baq",
        (("k", "q"),),
        (("#", "ø", "k"), ("#", "i", "k"), ("ø", "#", "k"), ("e", "i", "k"), ("#", "o", "q"), ("#", "ɯ", "q"),
         ("a", "#", "q"), ("o", "#", "q"),)),
    "Tswana l and d": (
        "lefifi loleme selɛpɛ molɔmo xobala mːadi lerumɔ xoʒala dumela feːdi lokwalɔ kʰudu mosadi podi "
        "badisa hudi",
        (("d", "l"),),
        (("a", "i", "d"), ("#", "u", "d"), ("u", "u", "d"), ("o", "i", "d"), ("#", "e", "l"), ("o", "ɔ", "l"),
         ("a", "a", "l"), ("o", "e", "l"),)),
    "Greek s before voiced consonants": (
        "kozmos zmirni sfera spiti zvino stoma isos mesa zɣuros sosto azvestis skilos plizmenos ksilo "
        "θalasa",
        (("s", "z"),),
        (("o", "m", "z"), ("#", "v", "z"), ("#", "ɣ", "z"), ("i", "m", "z"), ("#", "f", "s"), ("i", "o", "s"),
         ("e", "a", "s"), ("o", "#", "s"), ("k", "i", "s"),)),
    "Thai stops": (
        "paː pʰaː baː taː tʰaː daː kaː kʰaː rak\u031a bat\u031a kʰap\u031a lot\u031a nok\u031a sip\u031a maːk\u031a pet\u031a tap\u031a",
        (("p", "p\u031a"), ("t", "t\u031a"), ("k", "k\u031a"),),
        (("a", "#", "p\u031a"), ("i", "#", "p\u031a"), ("#", "aː", "p"), ("#", "e", "p"), ("a", "#", "t\u031a"),
         ("o", "#", "t\u031a"), ("#", "aː", "t"), ("#", "a", "t"), ("a", "#", "k\u031a"), ("o", "#", "k\u031a"),
         ("#", "aː", "k"),)),
    "Georgian clear and dark l": (
        "ɫamazad saxɫʃi kʰaɫa ɫxena pepeɫa zarali kleba leɫo t\u0361ʃoli xeli kʰali ertʰxeɫ",
        (("l", "ɫ"),),
        (("a", "i", "l"), ("k", "e", "l"), ("#", "e", "l"), ("o", "i", "l"), ("#", "a", "ɫ"), ("x", "ʃ", "ɫ"),
         ("a", "a", "ɫ"), ("e", "#", "ɫ"), ("e", "o", "ɫ"),)),
    "Hebrew stops": (
        "para pe sefer jafe safa ʃafax kol kelev kotev katav melex koxav lexem bajit bana ʔavi dover "
        "malka midbar mispar",
        (("f", "p"), ("b", "v"), ("k", "x"),),
        (("#", "a", "p"), ("s", "a", "p"), ("e", "e", "f"), ("a", "a", "f"), ("#", "a", "b"), ("d", "a", "b"),
         ("a", "i", "v"), ("e", "#", "v"), ("#", "o", "k"), ("l", "a", "k"), ("o", "a", "x"), ("e", "#", "x"),)),
    "Yoruba l and n": (
        "lɔ nɔ\u0303 la na\u0303 lu nu\u0303 ile ina\u0303 olu ɔna\u0303 alɛ oni\u0303 lo ni\u0303",
        (("l", "n"),),
        (("#", "ɔ", "l"), ("i", "e", "l"), ("a", "ɛ", "l"), ("#", "a\u0303", "n"), ("i", "a\u0303", "n"),
         ("o", "i\u0303", "n"),)),
    "Japanese ɡ and ŋ": (
        "ɡak ɡin ɡo ɡeki ɡuzen kaŋi kaŋami toŋe haŋaki uŋoku niŋiri kaŋe ɡomi",
        (("ŋ", "ɡ"),),
        (("#", "a", "ɡ"), ("#", "i", "ɡ"), ("#", "o", "ɡ"), ("a", "i", "ŋ"), ("o", "e", "ŋ"), ("u", "o", "ŋ"),)),
    "Tagalog d and ɾ": (
        "dami maɾami dumi maɾumi lakad lakaɾan bukid bukiɾin daːpat diŋɡin naɾiniɡ kidlat tindahan",
        (("d", "ɾ"),),
        (("#", "a", "d"), ("a", "#", "d"), ("i", "l", "d"), ("n", "a", "d"), ("a", "a", "ɾ"), ("i", "i", "ɾ"),
         ("a", "u", "ɾ"),)),
    "Caribbean Spanish s and h": (
        "mihmo ehte loh meh sopa kasa peso pahta doh sinko mesa ahta bohke sala",
        (("h", "s"),),
        (("#", "o", "s"), ("a", "a", "s"), ("e", "o", "s"), ("i", "m", "h"), ("e", "t", "h"), ("o", "#", "h"),
         ("o", "k", "h"),)),
    "Stops after nasals": (
        "βata mbata ɣora ŋɡora βeka mbeka ɣeːra ŋɡeːra koβaβa oɣe aɣɔ imba eŋɡo",
        (("b", "β"), ("ɡ", "ɣ"),),
        (("m", "a", "b"), ("m", "e", "b"), ("#", "a", "β"), ("o", "a", "β"), ("ŋ", "o", "ɡ"), ("ŋ", "eː", "ɡ"),
         ("#", "o", "ɣ"), ("o", "e", "ɣ"),)),
    "Three ways of p": (
        "pata pile aβa oβu kimba ombe paka eβi umbo puk sipto leβe pemba aβuko kapsi",
        (("b", "p", "β"),),
        (("#", "a", "p"), ("i", "t", "p"), ("a", "s", "p"), ("a", "a", "β"), ("o", "u", "β"), ("e", "i", "β"),
         ("m", "a", "b"), ("m", "e", "b"), ("m", "o", "b"),)),
    "English t three ways": (
        "tɒp stɒp bʌɾə wɔɾə sɪɾi hɪt\u031a kæt\u031a bɪɾə tin stil lɛɾə bit\u031a tɛn stɛm nɒt\u031a",
        (("t", "t\u031a", "ɾ"),),
        (("#", "ɒ", "t"), ("s", "i", "t"), ("#", "ɛ", "t"), ("ʌ", "ə", "ɾ"), ("ɪ", "i", "ɾ"), ("ɛ", "ə", "ɾ"),
         ("ɪ", "#", "t\u031a"), ("æ", "#", "t\u031a"),)),
    "Ukrainian v and w": (
        "vona voda vin slovo holova prawda lew zawtra wt\u0361ʃora diw viter kiw nova liwʃa",
        (("v", "w"),),
        (("#", "o", "v"), ("o", "o", "v"), ("o", "a", "v"), ("a", "d", "w"), ("e", "#", "w"),
         ("#", "t\u0361ʃ", "w"), ("i", "ʃ", "w"),)),
    "Hawaiian": (
        "kala kana pala mala lani nani kapa kaka pua kua hale kale male",
        (),
        ()),
    "English nasalized vowels": (
        "bi\u0303n bid sæ\u0303m sæt lɪ\u0303ŋ lɪk tɛ\u0303n tɛd rʌ\u0303n rʌb kæ\u0303n kæb si\u0303m sit dʌ\u0303m dʌk",
        (("i", "i\u0303"), ("æ", "æ\u0303"), ("ɪ", "ɪ\u0303"), ("ɛ", "ɛ\u0303"), ("ʌ", "ʌ\u0303"),),
        (("b", "n", "i\u0303"), ("s", "m", "i\u0303"), ("b", "d", "i"), ("s", "t", "i"), ("s", "m", "æ\u0303"),
         ("k", "b", "æ"), ("l", "ŋ", "ɪ\u0303"), ("l", "k", "ɪ"), ("t", "n", "ɛ\u0303"), ("t", "d", "ɛ"),
         ("r", "n", "ʌ\u0303"), ("d", "k", "ʌ"),)),
}
NAMED: dict[str, tuple[tuple[str, ...], ...]] = {
    "Hindi aspiration": (("p", "pʰ"), ("t", "tʰ"), ("k", "kʰ"), ("t\u0361ʃ", "t\u0361ʃʰ"), ("b", "p")),
    "Sindhi": (("p", "pʰ"), ("b", "p"), ("b", "pʰ")),
    "Spanish ɾ and r": (("r", "ɾ")),
    "German final devoicing": (("d", "t"), ("k", "ɡ"), ("b", "p")),
    "Burmese nasals": (("m", "m\u0325"), ("n", "n\u0325"), ("ŋ", "ŋ\u030a")),
    "Hawaiian": (("k", "p"), ("l", "n"), ("m", "n"), ("h", "k")),
    "Thai stops": (("p", "pʰ", "p\u031a"), ("t", "tʰ", "t\u031a"), ("k", "kʰ", "k\u031a")),
}
ALONE = (
    "Korean l and ɾ", "Tohono O'odham t d", "Canadian French t d", "Japanese t, s, h", "German ç and x",
    "Mokilese voiceless vowels", "Ganda l and r", "Hindi aspiration", "Brazilian Portuguese t d",
    "Malay nasalized vowels", "Spanish b and ɡ", "English clear and dark l", "Kongo t s z",
    "Old English fricatives", "Swampy Cree stops", "Korean stops", "Sindhi", "Russian i and ɨ",
    "Spanish ɾ and r", "English dental n", "Mohawk stops", "Tongan t and s", "Greenlandic vowels", "Farsi r",
    "Burmese nasals", "Japanese voiceless vowels", "Totonac voiceless vowels", "Angas voiceless sonorants",
    "English vowel length", "Kazakh k and q", "Greek s before voiced consonants", "Thai stops",
    "Georgian clear and dark l", "Tagalog d and ɾ", "Stops after nasals", "Hawaiian", "English nasalized vowels",
)


def way(found: analysis.Analysis, sound: str, before: str, after: str) -> str | None:
    """How the phoneme that ``sound`` belongs to is said between two neighbours, by the analysis."""
    for phoneme in found.phonemes:
        if sound in phoneme:
            holding = [rule.there for rule in found.rules if rule.there in phoneme and rule.holds(before, after)]
            return holding[0] if len(holding) == 1 else phoneme[0] if not holding else None
    return None


def right(name: str, found: analysis.Analysis) -> None:
    _, groups, surroundings = PROBLEMS[name]
    assert {frozenset(phoneme) for phoneme in found.phonemes if len(phoneme) > 1} == \
        {frozenset(analysis.heard(sound)[0] for sound in group) for group in groups}
    for before, after, meant in surroundings:
        assert way(found, analysis.heard(meant)[0], before, after) == analysis.heard(meant)[0], (before, after, meant)


@pytest.mark.parametrize("name", PROBLEMS)
def test_a_course_problem_is_solved_when_its_sounds_are_named(name: str) -> None:
    right(name, analysis.analysed(PROBLEMS[name][0].split(), asked=NAMED.get(name, PROBLEMS[name][1])))


@pytest.mark.parametrize("name", ALONE)
def test_a_course_problem_is_solved_with_no_sound_named(name: str) -> None:
    right(name, analysis.analysed(PROBLEMS[name][0].split()))
