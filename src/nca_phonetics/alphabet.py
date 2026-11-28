"""The International Phonetic Alphabet as a system: what a symbol says of its sound, the symbol for what is said,
and how a transcription falls into sounds.

What is said of a sound is a set of terms. A consonant has a voicing, one place (two for a sound made at two
places at once), a manner, and ``lateral`` beside the manner where the air passes the sides of the tongue; a vowel
has a height, how far back it is, and its rounding. A mark adds a term or replaces one: the ring makes a voiced
sound voiceless, the bridge makes an alveolar one dental. Two letters under a tie bar are one sound: a plosive let
go as a fricative is an affricate at the fricative's place, and two sounds of one manner are that manner at both
places. The chart is that of the International Phonetic Association as revised in 2020.
"""
from __future__ import annotations

import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

_CONSONANTS = """
plosive: bilabial p b, alveolar t d, retroflex ʈ ɖ, palatal c ɟ, velar k ɡ, uvular q ɢ, epiglottal ʡ -, glottal ʔ -
nasal: bilabial - m, labiodental - ɱ, alveolar - n, retroflex - ɳ, palatal - ɲ, velar - ŋ, uvular - ɴ
trill: bilabial - ʙ, alveolar - r, uvular - ʀ
tap: labiodental - ⱱ, alveolar - ɾ, retroflex - ɽ
fricative: bilabial ɸ β, labiodental f v, dental θ ð, alveolar s z, postalveolar ʃ ʒ, retroflex ʂ ʐ, alveolo-palatal ɕ ʑ, palatal ç ʝ, velar x ɣ, labial-velar ʍ -, uvular χ ʁ, pharyngeal ħ ʕ, epiglottal ʜ ʢ, glottal h ɦ
lateral fricative: alveolar ɬ ɮ
approximant: labiodental - ʋ, alveolar - ɹ, retroflex - ɻ, palatal - j, labial-palatal - ɥ, velar - ɰ, labial-velar - w
lateral approximant: alveolar - l, retroflex - ɭ, palatal - ʎ, velar - ʟ
lateral tap: alveolar - ɺ
implosive: bilabial - ɓ, alveolar - ɗ, palatal - ʄ, velar - ɠ, uvular - ʛ
click: bilabial ʘ -, dental ǀ -, alveolar ǃ -, palatoalveolar ǂ -
lateral click: alveolar ǁ -
"""
_VOWELS = """
close: front i y, central ɨ ʉ, back ɯ u
near-close: near-front ɪ ʏ, near-back - ʊ
close-mid: front e ø, central ɘ ɵ, back ɤ o
open-mid: front ɛ œ, central ɜ ɞ, back ʌ ɔ
near-open: front æ -
open: front a ɶ, back ɑ ɒ
"""
VOICINGS = ("voiceless", "voiced")
PLACES = ("bilabial", "labiodental", "linguolabial", "dental", "alveolar", "postalveolar", "palatoalveolar", "retroflex",
          "alveolo-palatal", "palatal", "labial-palatal", "velar", "labial-velar", "uvular", "pharyngeal", "epiglottal", "glottal")
MANNERS = ("plosive", "nasal", "trill", "tap", "fricative", "affricate", "approximant", "implosive", "click")
HEIGHTS = ("close", "near-close", "close-mid", "mid", "open-mid", "near-open", "open")
BACKNESSES = ("front", "near-front", "central", "near-back", "back")
ROUNDINGS = ("unrounded", "rounded")

LETTERS: dict[str, frozenset[str]] = {}
for _line in _CONSONANTS.strip().splitlines():
    _manner, _cells = _line.split(": ")
    for _cell in _cells.split(", "):
        _place, *_pair = _cell.split()
        for _voicing, _letter in zip(VOICINGS, _pair):
            if _letter != "-":
                LETTERS[_letter] = frozenset({_voicing, _place, *_manner.split()})
for _line in _VOWELS.strip().splitlines():
    _height, _cells = _line.split(": ")
    for _cell in _cells.split(", "):
        _backness, *_pair = _cell.split()
        for _rounding, _letter in zip(ROUNDINGS, _pair):
            if _letter != "-":
                LETTERS[_letter] = frozenset({_height, _backness, _rounding})
LETTERS["ə"] = frozenset({"mid", "central"})  # the chart leaves the rounding of these two unsaid
LETTERS["ɐ"] = frozenset({"near-open", "central"})
LETTERS["ɧ"] = frozenset({"voiceless", "postalveolar", "velar", "fricative"})

# A mark's term, the terms it takes the place of, and whether it is written after the letter's other marks.
_RING, _RING_ABOVE, _BRIDGE = "\u0325", "\u030a", "\u032a"
MARKS: dict[str, tuple[str, tuple[str, ...]]] = {
    _RING: ("voiceless", ("voiced",)), _RING_ABOVE: ("voiceless", ("voiced",)), "\u032c": ("voiced", ("voiceless",)),
    _BRIDGE: ("dental", ("alveolar",)), "\u033c": ("linguolabial", ("bilabial", "alveolar")),
    "\u033a": ("apical", ()), "\u033b": ("laminal", ()),
    "\u0339": ("more rounded", ()), "\u031c": ("less rounded", ()), "\u031f": ("advanced", ()), "\u0320": ("retracted", ()),
    "\u0308": ("centralized", ()), "\u033d": ("mid-centralized", ()), "\u031d": ("raised", ()), "\u031e": ("lowered", ()),
    "\u0318": ("advanced tongue root", ()), "\u0319": ("retracted tongue root", ()),
    "\u0329": ("syllabic", ()), "\u030d": ("syllabic", ()), "\u032f": ("non-syllabic", ()), "\u0311": ("non-syllabic", ()),
    "\u0324": ("breathy", ()), "\u0330": ("creaky", ()), "\u0303": ("nasalized", ()),
    "\u0334": ("velarized or pharyngealized", ()), "\u031a": ("no audible release", ()), "\u0306": ("extra-short", ()),
    "\u030b": ("extra-high tone", ()), "\u0301": ("high tone", ()), "\u0304": ("mid tone", ()), "\u0300": ("low tone", ()),
    "\u030f": ("extra-low tone", ()), "\u030c": ("rising tone", ()), "\u0302": ("falling tone", ()),
    "\u1dc4": ("high-rising tone", ()), "\u1dc5": ("low-rising tone", ()), "\u1dc8": ("rising-falling tone", ()),
    "˞": ("rhotic", ()), "ʷ": ("labialized", ()), "ʲ": ("palatalized", ()), "ˠ": ("velarized", ()), "ˤ": ("pharyngealized", ()),
    "ʰ": ("aspirated", ()), "ʱ": ("breathy aspirated", ()), "ⁿ": ("nasal release", ()), "ˡ": ("lateral release", ()),
    "ʼ": ("ejective", ()), "ː": ("long", ()), "ˑ": ("half-long", ()),
    # Signs phoneticians use beside the chart: the Association's extensions and two older alternatives.
    "ˀ": ("glottalized", ()), "˭": ("unaspirated", ()), "\u0331": ("retracted", ()), "ˁ": ("pharyngealized", ()),
    "\u0348": ("strong", ()), "\u0349": ("weak", ()), "ᶣ": ("labial-palatalized", ()),
    # Two signs as the PHOIBLE database uses them (phoible.org/conventions), which is not the extensions' use.
    "\u0353": ("frictionalized", ()), "\u0347": ("non-sibilant", ()),
}
PRENASAL = {"ᵐ": "prenasalized", "ⁿ": "prenasalized", "ᵑ": "prenasalized"}
TIES = ("\u0361", "\u035c")
BETWEEN = {"ˈ": "primary stress", "ˌ": "secondary stress", ".": "syllable break", "|": "minor group", "‖": "major group",
           "‿": "linking", "ꜜ": "downstep", "ꜛ": "upstep", "↗": "global rise", "↘": "global fall"}
TONE_LETTERS = {"˥": 5, "˦": 4, "˧": 3, "˨": 2, "˩": 1}
# Other ways the same sounds are written: letters outside the chart that corpora use, and the old ligatures.
SAME = {"g": "ɡ", "ɚ": "ə˞", "ɝ": "ɜ˞", "ɫ": "l\u0334", "ʦ": "t\u0361s", "ʣ": "d\u0361z", "ʧ": "t\u0361ʃ", "ʤ": "d\u0361ʒ",
        "ʨ": "t\u0361ɕ", "ʥ": "d\u0361ʑ", "ǝ": "ə", "ε": "ɛ", "ɩ": "ɪ", "ɷ": "ʊ", "ʻ": "ʼ", "’": "ʼ", "'": "ʼ", ":": "ː", "!": "ǃ",
        "ɼ": "r\u031d", "ƫ": "tʲ", "ӕ": "æ",
        "ȶ": "t\u0320ʲ", "ȡ": "d\u0320ʲ", "ȵ": "n\u0320ʲ", "ȴ": "l\u0320ʲ", "ʆ": "ʃʲ", "ʓ": "ʒʲ"}
_DESCENDERS = frozenset("ɡŋɲɳjɣʒypqɟʝɻɰɥçʐʂɖɭɽʈɠʄ")
_ABOVE = {_RING: _RING_ABOVE, "\u0329": "\u030d", "\u032f": "\u0311"}
_OTHER = frozenset({"\u0331", "ˁ"})  # read, and written by the chart's own mark for the same thing
_LATE = frozenset("˞ʷʲᶣˠˤʰʱⁿˡʼːˑˀ˭") | {"\u031a"}
_PLOSIVE_FOR = {"bilabial": "bilabial", "labiodental": "bilabial", "dental": "alveolar", "alveolar": "alveolar",
                "postalveolar": "alveolar", "alveolo-palatal": "alveolar", "retroflex": "retroflex", "palatal": "palatal",
                "velar": "velar", "uvular": "uvular", "pharyngeal": "epiglottal", "epiglottal": "epiglottal", "glottal": "glottal"}
_JOINED = {("bilabial", "velar"): "labial-velar", ("bilabial", "palatal"): "labial-palatal", ("bilabial", "alveolar"): "labial-alveolar",
           ("bilabial", "uvular"): "labial-uvular", ("alveolar", "velar"): "alveolar-velar", ("postalveolar", "velar"): "postalveolar-velar"}
ORDER = tuple(dict.fromkeys((
    "long", "half-long", "extra-short", "syllabic", "non-syllabic", "prenasalized", "nasalized", "rhotic", "breathy", "creaky",
    "strong", "weak", "frictionalized", "non-sibilant", *VOICINGS, "preaspirated", "aspirated", "unaspirated", "breathy aspirated", "glottalized", "labialized", "palatalized",
    "labial-palatalized", "velarized", "pharyngealized",
    "velarized or pharyngealized", "apical", "laminal", "advanced", "retracted", "centralized", "mid-centralized", "raised",
    "lowered", "more rounded", "less rounded", "advanced tongue root", "retracted tongue root", *HEIGHTS, *BACKNESSES,
    *ROUNDINGS, *PLACES, *_JOINED.values(), "ejective", "lateral", *MANNERS)))
AFTER = ("nasal release", "lateral release", "rhotic release", "fricated release", "affricated release", "no audible release", "extra-high tone", "high tone", "mid tone", "low tone",
         "extra-low tone", "rising tone", "falling tone", "high-rising tone", "low-rising tone", "rising-falling tone")
TERMS = frozenset(ORDER) | frozenset(AFTER)


class Unknown(ValueError):
    """A symbol the alphabet does not hold, or something said that no symbol stands for."""


def plain(text: str) -> str:
    """A transcription with every symbol in the chart's own letters and marks apart from their letters."""
    out = unicodedata.normalize("NFD", text).replace("c\u0327", "ç")
    return "".join(SAME.get(char, char) for char in out)


def is_vowel(terms: frozenset[str]) -> bool:
    return bool(terms & frozenset(HEIGHTS))


def _marked(terms: frozenset[str], mark: str) -> frozenset[str]:
    said, replaced = MARKS[mark]
    return (terms - frozenset(replaced)) | {said}


def _tied(first: frozenset[str], second: frozenset[str]) -> frozenset[str]:
    """Two letters under a tie bar as one sound."""
    voicing = second & frozenset(VOICINGS)
    if "plosive" in first and "fricative" in second:
        return (second - {"fricative"}) | {"affricate"} | voicing
    manner = first & second & frozenset(MANNERS)
    if manner and not is_vowel(first) and not is_vowel(second):
        places = sorted((first | second) & frozenset(PLACES), key=PLACES.index)
        if len(places) == 2 and tuple(places) in _JOINED:
            return voicing | manner | {_JOINED[tuple(places)]} | ((first & second) - frozenset(PLACES))
    raise Unknown("these two letters under a tie bar are not one sound of the chart")


@lru_cache(maxsize=65536)
def described(symbol: str) -> frozenset[str]:
    """What one symbol, with its marks, says of its sound."""
    tokens = parsed(symbol)
    if len(tokens) == 1 and tokens[0].kind == "sound":
        return tokens[0].terms
    if len(tokens) == 2 and tokens[0].text in LETTERS and "plosive" in tokens[0].terms and "fricative" in tokens[1].terms:
        letter = tokens[1].text[0]  # an affricate written without its tie bar: the marks after it are the whole sound's
        return (tokens[1].terms - LETTERS[letter]) | _tied(tokens[0].terms, LETTERS[letter])
    raise Unknown(f"{symbol!r} is not one sound")


@dataclass(frozen=True)
class Token:
    """One piece of a transcription: a sound with what is said of it, a tone as its levels from 1 (low) to 5, or a
    sign that stands between sounds."""

    text: str
    kind: str
    terms: frozenset[str] = frozenset()
    levels: tuple[int, ...] = ()


@lru_cache(maxsize=65536)
def parsed(text: str) -> tuple[Token, ...]:
    """A transcription as its sounds, tones and the signs between them, in order. Spaces and brackets are passed over."""
    chars, out, at = plain(text), [], 0
    while at < len(chars):
        char = chars[at]
        if char.isspace() or char in "[]/()":
            at += 1
        elif char in TONE_LETTERS:
            end = at
            while end < len(chars) and chars[end] in TONE_LETTERS:
                end += 1
            out.append(Token(chars[at:end], "tone", levels=tuple(TONE_LETTERS[c] for c in chars[at:end])))
            at = end
        elif char in BETWEEN:
            out.append(Token(char, "sign", frozenset({BETWEEN[char]})))
            at += 1
        elif char in LETTERS or (char in PRENASAL and at + 1 < len(chars) and chars[at + 1] in LETTERS
                                 and not is_vowel(LETTERS[chars[at + 1]]) and not (out and out[-1].kind == "sound" and "plosive" in out[-1].terms)):
            start, before = at, frozenset()
            if char not in LETTERS:
                before, at = frozenset({"prenasalized"}), at + 1
            terms, at = LETTERS[chars[at]], at + 1
            while at < len(chars):
                if chars[at] in TIES and at + 1 < len(chars) and chars[at + 1] in LETTERS:
                    try:
                        terms = _tied(terms, LETTERS[chars[at + 1]])
                    except Unknown:
                        break  # two vowels gliding into each other: each stays its own sound
                    at += 2
                elif chars[at] in MARKS and not (chars[at] == "ⁿ" and at + 1 < len(chars) and chars[at + 1] in LETTERS
                                                  and "plosive" in LETTERS[chars[at + 1]] and "plosive" not in terms):
                    terms, at = _marked(terms, chars[at]), at + 1
                else:
                    break
            out.append(Token(chars[start:at], "sound", terms | before))
            if at < len(chars) and chars[at] in TIES:
                at += 1
        else:
            raise Unknown(f"{char!r} (U+{ord(char):04X}) in {text!r} is no symbol of the alphabet")
    return tuple(out)


def label(terms: frozenset[str]) -> str:
    """What is said, in the order a phonetician says it: ``voiceless aspirated dental plosive``."""
    unknown = terms - TERMS
    if unknown:
        raise Unknown(f"not terms of the alphabet: {sorted(unknown)}")
    first = " ".join(term for term in ORDER if term in terms) + (" vowel" if is_vowel(terms) else "")
    return ", ".join([first, *(term if "tone" in term else ("with " + term) for term in AFTER if term in terms)])


def said(words: str) -> frozenset[str]:
    """The terms in a phonetician's wording, the longest term taken first."""
    left = " ".join(words.replace(",", " ").split())
    out, vocabulary = set(), sorted(TERMS, key=lambda term: -len(term))
    while left:
        for term in vocabulary:
            if left == term or left.startswith(term + " "):
                out.add(term)
                left = left[len(term):].lstrip()
                break
        else:
            word, _, left = left.partition(" ")
            if word not in ("vowel", "consonant", "with", "and", "a", "an", "stop"):
                raise Unknown(f"{word!r} is not a term of the alphabet")
            if word == "stop":
                out.add("plosive")
    return frozenset(out)


def _letters_for(terms: frozenset[str]) -> list[tuple[str, frozenset[str]]]:
    """Letters, and pairs under a tie bar, that could carry what is said once marks are added."""
    out = list(LETTERS.items())
    if "affricate" in terms:
        for fricative, has in LETTERS.items():
            if "fricative" in has and len(has & frozenset(PLACES)) == 1:
                place = next(iter(has & frozenset(PLACES)))
                voicing = next(iter(has & frozenset(VOICINGS)))
                stop = next((s for s, t in LETTERS.items() if t == frozenset({voicing, _PLOSIVE_FOR.get(place, ""), "plosive"})), None)
                if stop:
                    out.append((stop + TIES[0] + fricative, _tied(LETTERS[stop], has)))
    for (front, back), joined in _JOINED.items():
        if joined in terms:
            for a, has_a in LETTERS.items():
                for b, has_b in LETTERS.items():
                    if front in has_a and back in has_b and (has_a - {front}) == (has_b - {back}) and has_a & frozenset(MANNERS) & terms:
                        out.append((b + TIES[0] + a if back == "velar" else a + TIES[0] + b, _tied(has_a, has_b)))
    return out


@lru_cache(maxsize=65536)
def symbol(terms: frozenset[str]) -> str:
    """The symbol for what is said: the letter that needs the fewest marks, with those marks."""
    unknown = terms - TERMS
    if unknown:
        raise Unknown(f"not terms of the alphabet: {sorted(unknown)}")
    best: str | None = None
    for letters, has in _letters_for(terms):
        marks, now = "", has
        for mark, (adds, replaces) in MARKS.items():
            if mark in _ABOVE.values() or mark in _OTHER or adds not in terms or adds in now:
                continue
            now = _marked(now, mark)
            marks += _ABOVE[mark] if mark in _ABOVE and letters[-1] in _DESCENDERS else mark
        prefix = ""
        if "prenasalized" in terms and "prenasalized" not in now:
            place = now & frozenset(PLACES)
            prefix = "ᵐ" if place & {"bilabial", "labiodental"} else "ᵑ" if place & {"velar", "uvular"} else "ⁿ"
            now = now | {"prenasalized"}
        if now == terms:
            written = prefix + letters + "".join(sorted(marks, key=lambda m: (m in _LATE, m in "ːˑ")))
            if best is None or len(written) < len(best):
                best = written
    if best is None:
        raise Unknown(f"no symbol says: {label(terms)}")
    return best


def difference(first: str, second: str) -> tuple[frozenset[str], frozenset[str]]:
    """What the first symbol says that the second does not, and the other way round."""
    a, b = described(first), described(second)
    return a - b, b - a


def sharing(terms: frozenset[str]) -> tuple[str, ...]:
    """Every letter of the chart of which all these terms are said, in the chart's order."""
    return tuple(letter for letter, has in LETTERS.items() if terms <= has | broader(has))


def shared(symbols: tuple[str, ...]) -> frozenset[str]:
    """What is said of every one of these symbols, the broader classes among it."""
    each = [described(s) | broader(described(s)) for s in symbols]
    return frozenset.intersection(*each) if each else frozenset()


CLASSES = ("consonant", "vowel", "obstruent", "sonorant", "sibilant", "labial", "coronal", "dorsal", "laryngeal", "liquid", "rhotic",
           "glide", "continuant", "pulmonic")


def broader(terms: frozenset[str]) -> frozenset[str]:
    """The broader classes a sound belongs to by what is said of it."""
    if is_vowel(terms):
        return frozenset({"vowel", "sonorant", "continuant", "pulmonic"})
    out = {"consonant"}
    out.add("obstruent" if terms & {"plosive", "fricative", "affricate", "implosive", "click"} else "sonorant")
    if terms & {"fricative", "affricate"} and terms & {"alveolar", "postalveolar", "retroflex", "alveolo-palatal"} and "lateral" not in terms \
            and "velar" not in terms and "non-sibilant" not in terms:
        out.add("sibilant")
    if terms & {"bilabial", "labiodental", "linguolabial", "labial-velar", "labial-palatal"}:
        out.add("labial")
    if terms & {"dental", "alveolar", "postalveolar", "palatoalveolar", "retroflex", "alveolo-palatal", "linguolabial"}:
        out.add("coronal")
    if terms & {"palatal", "velar", "uvular", "labial-velar", "labial-palatal", "alveolo-palatal"}:
        out.add("dorsal")
    if terms & {"pharyngeal", "epiglottal", "glottal"}:
        out.add("laryngeal")
    rhotic = ("trill" in terms or ("tap" in terms and "lateral" not in terms)
              or (terms >= {"approximant"} and terms & {"alveolar", "retroflex"} and "lateral" not in terms))
    if rhotic:
        out.add("rhotic")
    if rhotic or ("lateral" in terms and terms & {"approximant", "tap"}):
        out.add("liquid")
    if "approximant" in terms and "lateral" not in terms and terms & {"palatal", "labial-velar", "labial-palatal", "velar"}:
        out.add("glide")
    if terms & {"fricative", "approximant", "trill"}:
        out.add("continuant")
    if not terms & {"implosive", "click", "ejective"}:
        out.add("pulmonic")
    return frozenset(out)


_PARTS = ("labial", "coronal", "dorsal", "laryngeal")


def _all_said(sound: str) -> frozenset[str]:
    """What is said of a sound with its broader classes. A sonorant of which no voicing is said is voiced. A vowel
    is also high, mid or low, and front or back where it is nearly so; the chart's open front unrounded vowel, the
    letter most languages use for their one open vowel, is counted as neither."""
    terms = described(sound)
    wide = set(broader(terms))
    if "sonorant" in wide and not terms & frozenset(VOICINGS):
        wide.add("voiced")
    if is_vowel(terms):
        if terms >= {"open", "front", "unrounded"}:
            terms = terms - {"front"}
        wide.add("high" if terms & {"close", "near-close"} else "low" if terms & {"open", "near-open"} else "mid")
        wide |= {side for side in ("front", "back") if "near-" + side in terms}
    return terms | wide


def _plainness(term: str) -> float:
    """How readily a class is named by a term: a manner first, then a broader kind of sound, then what only
    qualifies one (a voicing, a place, a height), and a part of the mouth last."""
    if term in ("consonant", "vowel"):
        return 0.0
    if term in MANNERS:
        return 1.0
    if term in CLASSES:
        return 2.5 if term in _PARTS or term == "pulmonic" else 1.5
    return 2.0


def class_of(symbols: Collection[str], among: Collection[str]) -> frozenset[str] | None:
    """The class that some sounds are among a language's sounds: the fewest terms said of every one of ``symbols``
    and of no other sound of ``among``, the broader classes counted as terms. Of two classes as short the one that
    names a kind of sound is taken, and the narrower kind first: ``voiced plosive`` before ``voiced obstruent``
    where the two are the same sounds, ``sonorant consonant`` before ``voiced consonant``. Nothing where whatever
    is said of them all is said of another sound too: then they are no class of that language."""
    mine = {symbol(described(sound)) for sound in symbols}
    if not mine:
        return None
    common = frozenset.intersection(*(_all_said(sound) for sound in mine))
    others = [_all_said(sound) for sound in {symbol(described(sound)) for sound in among} - mine]
    if any(common <= has for has in others):
        return None
    for size in range(len(common) + 1):
        fitting = [frozenset(terms) for terms in combinations(sorted(common), size) if not any(has.issuperset(terms) for has in others)]
        if fitting:
            return min(fitting, key=lambda terms: (sum(_plainness(term) for term in terms), sorted(terms)))
    return None


_CLASS_ORDER = tuple(dict.fromkeys((
    *ORDER[:ORDER.index(HEIGHTS[0])], "high", "mid", "low", *ORDER[ORDER.index(HEIGHTS[0]):ORDER.index(PLACES[0])], *_PARTS, "pulmonic",
    *ORDER[ORDER.index(PLACES[0]):], "sibilant", "liquid", "rhotic", "glide", "continuant", "obstruent", "sonorant", "consonant", "vowel")))


def class_label(terms: frozenset[str]) -> str:
    """A class in the order a phonetician says it: ``voiceless plosive``, ``close front vowel``, ``coronal consonant``."""
    unknown = terms - frozenset(_CLASS_ORDER)
    if unknown:
        raise Unknown(f"not terms of a class: {sorted(unknown)}")
    words = [term for term in _CLASS_ORDER if term in terms]
    if not terms & (frozenset(MANNERS) | frozenset(CLASSES) - frozenset(_PARTS) - {"pulmonic"}):  # nothing that names a kind of sound
        of_vowels = frozenset(HEIGHTS) | frozenset(BACKNESSES) | frozenset(ROUNDINGS) | {"high", "low"}
        words.append("vowel" if terms & of_vowels else "consonant" if terms & (frozenset(PLACES) | frozenset(_JOINED.values()) | frozenset(_PARTS)) else "sound")
    return " ".join(words)
