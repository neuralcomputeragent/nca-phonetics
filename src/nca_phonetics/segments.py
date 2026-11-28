"""What a segment of a language's inventory is, as descriptions of languages list them.

An inventory lists each of a language's sounds once, and writes many of them as several letters with no tie bar:
``ts``, ``mb``, ``kp``, ``ai``. Listed as one segment, the letters are one sound with more than one phase, and which
kind follows from what the letters are. A nasal before an obstruent is that obstruent prenasalized. A plosive let go
as a fricative is an affricate at the fricative's place, and let go as ``h`` it is aspirated. Two plosives, or two nasals, are one sound made at both
places. A velar or uvular plosive or nasal before a click says the click's voicing and whether air passes the nose.
A glottal stop before or after a sonorant is that sonorant glottalized, and a raised letter written before a
consonant says how it begins: with breath, with breathy voice, with the glottis closed, with rounded lips. A
consonant let go as a tap or trill has a rhotic release, a plosive let go as a lateral or a nasal a lateral or
nasal release, and what follows a click's letter is the way its back closure is let go: as a fricative, as an
affricate, with breath, with the glottis closed. Vowels are a glide from the first quality to the
last. Where a description does not tell two readings apart it gives both with a stroke between, ``n̪|n``, and what
is known of the segment is what both say.
"""
from __future__ import annotations

from . import alphabet
from .alphabet import Unknown

Sound = frozenset[str]
_PLACES, _VOICINGS = frozenset(alphabet.PLACES), frozenset(alphabet.VOICINGS)
_OBSTRUENT = frozenset({"plosive", "fricative", "affricate", "implosive"})
_GLOTTAL_STOP = alphabet.LETTERS["ʔ"]
_BEFORE = {"ʰ": "preaspirated", "ʱ": "breathy", "ˀ": "glottalized", "ʼ": "glottalized", "ʷ": "labialized"}
_RETROFLEX = {"‼": "ǃ", "ᶑ": "ɗ"}
"""Letters descriptions use for a retroflex click and a retroflex implosive, each with the chart's alveolar letter."""
_CARRIED = frozenset({"aspirated", "breathy aspirated", "ejective", "glottalized"})


def _joined(first: Sound, second: Sound) -> Sound:
    """A consonant and the consonant after it, read as one sound."""
    if first == _GLOTTAL_STOP and not second & _OBSTRUENT and "click" not in second:
        return second | {"glottalized"}
    if "nasal" in first and second & _OBSTRUENT:
        return second | {"prenasalized"}
    if "click" in second and first & {"velar", "uvular"} and first & {"plosive", "nasal"}:
        return (second - _VOICINGS) | (first & _VOICINGS) | ({"nasalized"} if "nasal" in first else frozenset())
    if first & {"plosive", "affricate", "click"} and second & {"fricative", "glottal"} >= {"fricative", "glottal"}:  # let go with breath
        return first | {"aspirated" if "voiceless" in second else "breathy aspirated"}
    if second == _GLOTTAL_STOP and (not first & _OBSTRUENT or "click" in first):
        return first | {"glottalized"}
    if "click" in first and second & {"fricative", "affricate", "plosive"}:  # the click's back closure let go in its own way
        kind = {"fricated release"} if "fricative" in second else {"affricated release"} if "affricate" in second else frozenset()
        return first | kind | (second & _CARRIED)
    if second & {"tap", "trill"} and (first & _OBSTRUENT or "nasal" in first):
        return first | {"rhotic release"}
    if "plosive" in first and second >= {"lateral", "approximant"}:
        return first | {"lateral release"} | (second & _CARRIED)
    if "plosive" in first and "nasal" in second and "click" not in first:
        return first | {"nasal release"}
    if "plosive" in first and "fricative" in second:
        return (second - {"fricative"}) | {"affricate"} | (first & {"prenasalized", "long", "half-long"})
    manner = first & second & {"plosive", "nasal"}
    places = tuple(sorted((first | second) & _PLACES, key=alphabet.PLACES.index))
    if manner and places in alphabet._JOINED:
        return ((first | second) - _PLACES - _VOICINGS) | (second & _VOICINGS) | {alphabet._JOINED[places]}
    raise Unknown(f"{alphabet.label(first)} before {alphabet.label(second)} is not one sound")


def _one(text: str) -> tuple[Sound, ...]:
    if any(letter in text for letter in _RETROFLEX):
        (sound,) = _one("".join(_RETROFLEX.get(char, char) for char in text))
        return ((sound - {"alveolar"}) | {"retroflex"},)
    if text[:1] in _BEFORE and len(text) > 1:  # a mark written before its letter says how the sound begins
        (sound,) = _one(text[1:])
        if alphabet.is_vowel(sound):
            raise Unknown(f"{text!r}: a mark before a vowel is not read")
        return (sound | {_BEFORE[text[0]]},)
    tokens = alphabet.parsed(text)
    sounds = [token.terms for token in tokens if token.kind == "sound"]
    if not sounds or len(sounds) != len(tokens):
        raise Unknown(f"{text!r} is not a segment: it holds a tone or a sign that stands between sounds")
    if all(map(alphabet.is_vowel, sounds)):
        return tuple(sounds)
    if any(map(alphabet.is_vowel, sounds)):
        raise Unknown(f"{text!r} holds a vowel and a consonant: two segments")
    out = sounds[-1]
    for sound in reversed(sounds[:-1]):
        out = _joined(sound, out)
    return (out,)


def read(text: str) -> tuple[Sound, ...]:
    """A listed segment as what is said of it: one set of terms for a consonant or a plain vowel, one for each
    quality of a glide between vowels. Of two readings with a stroke between, what both say."""
    readings = [_one(part) for part in alphabet.plain(text).split("|")]
    if len({len(reading) for reading in readings}) != 1:
        raise Unknown(f"the readings of {text!r} are not of one kind")
    return tuple(frozenset.intersection(*qualities) for qualities in zip(*readings))


def said(text: str) -> str:
    """A listed segment in a phonetician's words."""
    readings = [_one(part) for part in alphabet.plain(text).split("|")]
    common = read(text)
    if len(common) > 1:
        return "a glide from " + " to ".join(alphabet.label(quality) for quality in common)
    left = [" ".join(term for term in alphabet.ORDER if term in reading[0] - common[0]) for reading in readings]
    return alphabet.label(common[0]) + (", " + " or ".join(left) if len(readings) > 1 else "")
