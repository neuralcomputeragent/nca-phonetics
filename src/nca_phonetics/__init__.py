"""A listener for speech sounds: frames that keep a phone alike across speakers, how unlike two stretches are, how a
fresh stretch reads given a few that someone pointed at, what to do when the reading is unsure, which of two sounds a
fresh one is, asking to hear one again while unsure, and the sounds of a stretch written down in the alphabet."""
from __future__ import annotations

from collections.abc import Generator
from typing import Any

import numpy as np
from nca.abi import Contract, Manifest, Request, seq_type
from nca.objects import Composite, Constructor, Primitive, Ref, Store
from nca.asking import Learning, Sureness

from . import alphabet, alternations, analysis, segments, shapes, stress, writing
from .acting import Situation, choose
from .comparing import stressed, sung, unlikeness, warped
from .finding import Found, find
from .hearing import between, heard, level, melody, named, sounding
from .reading import Reader, Reading
from .telling import Tokens, Told, learner, tell, told

__all__ = ["ACT", "AGAIN", "ANALYSED", "ANALYSED_FOR", "ANALYSIS", "APART", "CLASS", "CLASS_OF", "COMPARE", "COULD_BE", "CUT", "FIND", "GLOSS", "HEARD",
           "INTONE", "IPA", "KNOW", "KNOWN", "LEVEL", "LISTEN", "LISTEN_IN", "MARKED", "MEANT", "MELODY", "NAMED", "NAME_IN",
           "PAIR", "PHONEMES", "PHONEMIC", "PLACE", "POINTED", "READ", "READING", "SAID", "SAID_AS", "SAID_OF", "SHAPE", "SHAPE_OF", "SITUATION", "SOUGHT", "SOUNDS",
           "STEP", "STRESS", "STRESS_IN", "STRESS_OF", "TAKE_LEVEL", "TAUGHT", "TELL", "TOKENS", "TOLD", "UNDER", "UNDERLYING", "UNDERSTAND", "WAVE", "WORDING", "WRITE_DOWN",
           "WRITE_DOWN_IN", "WRITE_DOWN_KNOWING", "WRITE_DOWN_LEVELLED",
           "Act", "Analysed", "AnalysedFor", "ClassOf", "Compare", "CouldBe", "Find", "Found", "FromWords", "InWords", "Intone", "Know",
           "Listen", "ListenIn", "Meant", "NameIn", "Phonemic", "Read", "Reader", "Reading", "SaidAs", "SaidOfParts", "ShapeOf", "Situation", "SoundOf", "StressIn", "StressOf",
           "SymbolFor", "TakeLevel", "Tell", "Tokens", "Told", "Transcribed", "Underneath", "Understand", "WriteDown", "WriteDownIn",
           "WriteDownKnowing", "WriteDownLevelled",
           "alphabet", "alternations", "analysis", "between", "choose", "contribute", "find", "heard", "level", "melody", "named",
           "sounding", "stressed", "sung", "tell", "told", "unlikeness", "warped", "writing"]

WAVE = Constructor("phonetics.waveform-16k", "1", 0, "Finite mono samples at 16 kHz, between -1 and 1.")
HEARD = Constructor("phonetics.heard-frames", "2", 0,
                    "One unit-length row of 320 numbers every 10 ms: what two listeners keep of the sound, side by side.")
MELODY = Constructor("phonetics.melody", "1", 0,
                     "Three numbers every 10 ms, in step with the heard rows: the pitch of the voice in octaves above "
                     "the median of the stretch, 1 where a pitch was found, and the loudness in bels below the loudest "
                     "frame.")
PAIR = Constructor("phonetics.heard-pair", "1", 0, "Two heard stretches to compare.")
APART = Constructor("phonetics.unlikeness", "1", 0,
                    "Mean cosine distance along the best alignment of two heard stretches: 0 alike, 2 opposite.")
POINTED = Constructor("phonetics.pointed-and-fresh", "1", 0,
                      "A reader holding the heard stretches pointed at so far, one or more hearings of a fresh "
                      "utterance, and optionally the melody of each hearing.")
TAUGHT = Constructor("phonetics.taught-reader", "1", 0, "A reader holding the heard stretches pointed at so far.")
READING = Constructor("phonetics.reading", "1", 0,
                      "The thing chosen, the margin of its score over the runner-up, and whether two readings still fit.")
SITUATION = Constructor("phonetics.situation", "1", 0,
                        "A reading, the hearings still to be had, the utterances still to come, and what a hearing "
                        "and a question cost.")
STEP = Constructor("phonetics.next-step", "1", 0, "One of: answer, hear again, ask.")
SOUGHT = Constructor("phonetics.examples-and-longer-stretch", "1", 0,
                     "Heard examples of one sound, and a longer heard stretch to look for it in.")
PLACE = Constructor("phonetics.found-place", "1", 0,
                    "The rows that hold the sound, how unlike the nearest example they are, and the spread of the "
                    "start and of the end over the examples that agree on the place.")
NAMED = Constructor("phonetics.named-frames", "1", 0,
                    "One unit-length row every 10 ms: the root of two listeners' chances over the phone symbols they "
                    "were fitted to name, side by side.")
MARKED = Constructor("phonetics.marked-waveform", "1", 0,
                     "A waveform at 16 kHz with the start and the end, in seconds, of the stretch that matters in it.")
AGAIN = Constructor("phonetics.say-again", "1", 0,
                    "Whose sound to hear once more and how many of it were heard: 0 or 1 for the two kinds one voice "
                    "gave, 2 for the fresh sound of another voice.")
TOKENS = Constructor("phonetics.tokens-of-two-kinds", "2", 0,
                     "Named stretches of one kind, of another kind and of a fresh sound that is one of the two, how "
                     "many more of each may be asked for, and what an asking costs as a share of a right answer.")
TOLD = Constructor("phonetics.told-apart", "1", 0,
                   "The kind chosen, how far ahead it is, the chance that it is right, and the tokens it rests on.")
IPA = Constructor("phonetics.ipa", "1", 0, "Text in the International Phonetic Alphabet.")
SAID = Constructor("phonetics.sound-terms", "1", 0,
                   "What is said of one sound: a set of the alphabet's terms, such as voiceless, dental, plosive.")
WORDING = Constructor("phonetics.sound-wording", "1", 0,
                      "What is said of one sound in a phonetician's words: voiceless aspirated dental plosive.")
SOUNDS = Constructor("phonetics.transcribed-sounds", "1", 0,
                     "The sounds, tones and signs of a transcription in order, each sound with what is said of it.")
SOUND_OF = Manifest("phonetics/sound-of", "1", Contract((IPA.type(),), SAID.type()))
SYMBOL_FOR = Manifest("phonetics/symbol-for", "1", Contract((SAID.type(),), IPA.type()))
IN_WORDS = Manifest("phonetics/in-words", "1", Contract((SAID.type(),), WORDING.type()))
FROM_WORDS = Manifest("phonetics/from-words", "1", Contract((WORDING.type(),), SAID.type()))
ANALYSIS = Constructor("phonetics.phonemic-analysis", "1", 0,
                       "For a language's words: the sounds met, a pair of words for every two sounds that contrast, the "
                       "rules by which one phoneme is said two ways, and the phonemes.")
ANALYSED = Manifest("phonetics/analysed", "1", Contract((seq_type(IPA.type()),), ANALYSIS.type()))
ANALYSED_FOR = Manifest("phonetics/analysed-for", "1",
                        Contract((seq_type(IPA.type()), seq_type(seq_type(IPA.type()))), ANALYSIS.type()))
TRANSCRIBED = Manifest("phonetics/transcribed", "1", Contract((IPA.type(),), SOUNDS.type()))
PHONEMES = Constructor("phonetics.phonemic-form", "1", 0,
                       "A word as its phonemes by an analysis: each written as its phoneme is said elsewhere, with a "
                       "space between.")
PHONEMIC = Manifest("phonetics/phonemic", "1", Contract((ANALYSIS.type(), IPA.type()), PHONEMES.type()))
SAID_AS = Manifest("phonetics/said-as", "1", Contract((ANALYSIS.type(), PHONEMES.type()), IPA.type()))
CLASS = Constructor("phonetics.sound-class", "1", 0,
                    "The class some sounds are among a language's sounds, in a phonetician's words (voiceless plosive, "
                    "front rounded vowel): the fewest terms said of each of them and of no other sound of the "
                    "language. The words `no class` where no terms tell them from the rest.")
CLASS_OF = Manifest("phonetics/class-of", "1", Contract((seq_type(IPA.type()), seq_type(IPA.type())), CLASS.type()))
CUT = Constructor("phonetics.cut-word", "1", 0, "A word in transcription with a hyphen between its parts (`rad-əs`).")
GLOSS = Constructor("phonetics.gloss", "1", 0,
                    "The names of a word's parts in order, with a hyphen between (`wheel-of`): one name for each part, "
                    "the same name wherever the part is the same.")
UNDER = Constructor("phonetics.underlying-forms", "1", 0,
                    "For words in which a part is said more than one way: what each part is underneath, and the rules "
                    "by which a sound underneath is said otherwise, dropped, or put in. Empty where no account stands.")
UNDERLYING = Manifest("phonetics/underlying", "1", Contract((seq_type(CUT.type()), seq_type(GLOSS.type())), UNDER.type()))
SAID_OF = Manifest("phonetics/said-of-parts", "1", Contract((UNDER.type(), GLOSS.type()), IPA.type()))
STRESS = Constructor("phonetics.stress-placement", "1", 0,
                     "Where stress falls in the words of a language, as words marked for it show: a syllable counted from "
                     "an edge of the word, or a heavy syllable with a counted one where none is heavy. No statement where "
                     "stress belongs to each word.")
STRESS_OF = Manifest("phonetics/stress-of", "1", Contract((seq_type(IPA.type()),), STRESS.type()))
STRESS_IN = Manifest("phonetics/stress-in", "1", Contract((STRESS.type(), IPA.type()), IPA.type()))
SHAPE = Constructor("phonetics.syllable-shape", "1", 0,
                    "What a syllable of a language may be, as its words show: the runs of consonants that may begin one "
                    "and those that may end one.")
SHAPE_OF = Manifest("phonetics/shape-of", "1", Contract((seq_type(IPA.type()),), SHAPE.type()))
COULD_BE = Manifest("phonetics/could-be-words", "1", Contract((SHAPE.type(), seq_type(IPA.type())), seq_type(IPA.type())))
KNOWN = Constructor("phonetics.known-language", "1", 0,
                    "What transcribed texts of one language show: its sounds, and how often each follows those "
                    "before it.")
KNOW = Manifest("phonetics/know", "1", Contract((seq_type(IPA.type()),), KNOWN.type()))
WRITE_DOWN_KNOWING = Manifest("phonetics/write-down-knowing", "1", Contract((WAVE.type(), KNOWN.type()), IPA.type()))
WRITE_DOWN = Manifest("phonetics/write-down", "1", Contract((WAVE.type(),), IPA.type()))
WRITE_DOWN_IN = Manifest("phonetics/write-down-in", "1", Contract((WAVE.type(), seq_type(IPA.type())), IPA.type()))
LEVEL = Constructor("phonetics.level", "1", 0,
                    "The level of a speaker in a room: the mean and the spread of each of forty bands over stretches "
                    "of their speech.")
TAKE_LEVEL = Manifest("phonetics/level", "1", Contract((seq_type(WAVE.type()),), LEVEL.type()))
WRITE_DOWN_LEVELLED = Manifest("phonetics/write-down-levelled", "1",
                               Contract((WAVE.type(), seq_type(IPA.type()), LEVEL.type()), IPA.type()))
LISTEN = Manifest("phonetics/listen", "1", Contract((WAVE.type(),), HEARD.type()))
INTONE = Manifest("phonetics/intone", "1", Contract((WAVE.type(),), MELODY.type()))
COMPARE = Manifest("phonetics/compare", "1", Contract((PAIR.type(),), APART.type()))
READ = Manifest("phonetics/read", "1", Contract((POINTED.type(),), READING.type()))
ACT = Manifest("phonetics/act", "1", Contract((SITUATION.type(),), STEP.type()))
FIND = Manifest("phonetics/find", "1", Contract((SOUGHT.type(),), PLACE.type()))
UNDERSTAND = Manifest("phonetics/understand", "1", Contract((TAUGHT.type(), HEARD.type()), READING.type()))
MEANT = Manifest("phonetics/meant", "1", Contract((READING.type(), seq_type("?thing")), "?thing"))
LISTEN_IN = Manifest("phonetics/listen-in", "1", Contract((MARKED.type(),), HEARD.type()))
NAME_IN = Manifest("phonetics/name-in", "1", Contract((MARKED.type(),), NAMED.type()))
TELL = Manifest("phonetics/tell", "3", Contract((TOKENS.type(),), TOLD.type()))


class Listen:
    manifest = LISTEN

    def invoke(self, waveform: Any) -> np.ndarray:
        return heard(waveform)


class Intone:
    manifest = INTONE

    def invoke(self, waveform: Any) -> np.ndarray:
        return melody(waveform)


class Compare:
    manifest = COMPARE

    def invoke(self, pair: tuple[np.ndarray, np.ndarray]) -> float:
        return unlikeness(pair)


class Read:
    manifest = READ

    def invoke(self, given: tuple[Any, ...]) -> Reading:
        reader, hearings, *tunes = given
        return reader.read(list(hearings), list(tunes[0]) if tunes else None)


class Act:
    manifest = ACT

    def invoke(self, situation: Situation) -> str:
        return choose(situation)


class Find:
    manifest = FIND

    def invoke(self, given: tuple[tuple[np.ndarray, ...], np.ndarray]) -> Found:
        return find(given)


class Understand:
    """One hearing of a fresh utterance, read by what has been pointed at so far."""

    manifest = UNDERSTAND

    def invoke(self, reader: Reader, hearing: np.ndarray) -> Reading:
        return reader.read([hearing])


class Meant:
    """What the chosen thing stands for, out of one value a thing in the order the teacher numbered them. The values
    may be of any one type, so what a word means can be handed to an expert of any package."""

    manifest = MEANT

    def invoke(self, reading: Reading, things: Any) -> Any:
        return things[reading.choice]


class ListenIn:
    """The rows of a marked stretch, heard within the whole waveform it lies in."""

    manifest = LISTEN_IN

    def invoke(self, marked: tuple[Any, float, float]) -> np.ndarray:
        waveform, start, end = marked
        return between(heard(waveform), start, end)


class NameIn:
    """What the listeners take a marked stretch to be, named within the whole waveform it lies in."""

    manifest = NAME_IN

    def invoke(self, marked: tuple[Any, float, float]) -> np.ndarray:
        waveform, start, end = marked
        return between(named(waveform), start, end)


class Tell:
    """Which of two kinds a fresh sound is, from stretches as ``name-in`` gives them. Whether to answer or to ask for
    a sound said again is settled by the kernel's thinking frame, at the charge for an asking the request states. An
    asking wants such a stretch from the kernel, so any installed expert that gives a marked waveform for
    ``phonetics.say-again`` serves as the speaker.

    As installed it decides by the record and the chances this package ships. A host that hands it a ``Sureness``
    (``nca.asking``) has it learn, from the askings its requests make and with no word on what was right, how
    sure to be where it is used: it then goes on from the shipped record for each charge it meets and states its
    chances as so read."""

    manifest = TELL

    def __init__(self, sure: Sureness | None = None) -> None:
        self.sure = sure
        self._learning: dict[float, Learning] = {}

    def invoke(self, tokens: Tokens) -> Generator[Request, np.ndarray, Told]:
        if self.sure is None:
            return tell(tokens, AGAIN.type(), NAMED.type())
        charge = float(tokens.charge)
        if charge not in self._learning:
            self._learning[charge] = learner(charge, self.sure)
        return tell(tokens, AGAIN.type(), NAMED.type(), self._learning[charge])


class SoundOf:
    """What one symbol of the alphabet, with its marks, says of its sound; and what several letters say that a
    description of a language lists as one segment (``mb``, ``kp``, ``tr``)."""

    manifest = SOUND_OF

    def invoke(self, symbol: str) -> frozenset[str]:
        try:
            return alphabet.described(symbol)
        except alphabet.Unknown:
            read = segments.read(symbol)
            if len(read) != 1:
                raise alphabet.Unknown(f"{symbol!r} is a glide through {len(read)} qualities, not one sound") from None
            return read[0]


class SymbolFor:
    """The symbol for what is said of a sound."""

    manifest = SYMBOL_FOR

    def invoke(self, terms: frozenset[str]) -> str:
        return alphabet.symbol(terms)


class InWords:
    manifest = IN_WORDS

    def invoke(self, terms: frozenset[str]) -> str:
        return alphabet.label(terms)


class FromWords:
    manifest = FROM_WORDS

    def invoke(self, words: str) -> frozenset[str]:
        return alphabet.said(words)


class Transcribed:
    """A transcription as its sounds, tones and the signs between them."""

    manifest = TRANSCRIBED

    def invoke(self, text: str) -> tuple[alphabet.Token, ...]:
        return alphabet.parsed(text)


class Analysed:
    """Which sounds of a language contrast and which are one phoneme said two ways, from its transcribed words."""

    manifest = ANALYSED

    def invoke(self, words: Any) -> analysis.Analysis:
        return analysis.analysed(tuple(words))


class AnalysedFor:
    """The same for the sounds a question names, each group of them asked whether it is one phoneme."""

    manifest = ANALYSED_FOR

    def invoke(self, words: Any, groups: Any) -> analysis.Analysis:
        return analysis.analysed(tuple(words), tuple(tuple(group) for group in groups))


class Phonemic:
    """A transcribed word as its phonemes by an analysis, each written as it is said elsewhere, with a space between."""

    manifest = PHONEMIC

    def invoke(self, found: analysis.Analysis, word: str) -> str:
        return found.phonemic(word)


class SaidAs:
    """A word given by its phonemes as the rules of the analysis have it said, with a space between its sounds."""

    manifest = SAID_AS

    def invoke(self, found: analysis.Analysis, word: str) -> str:
        return found.said(word)


class ClassOf:
    """The class that some sounds are among a language's sounds, or ``no class``."""

    manifest = CLASS_OF

    def invoke(self, sounds: Any, among: Any) -> str:
        terms = alphabet.class_of(tuple(sounds), tuple(among))
        return "no class" if terms is None else alphabet.class_label(terms)


class Underneath:
    """What the parts of some words are underneath, from the words cut into their parts and the names of the parts."""

    manifest = UNDERLYING

    def invoke(self, words: Any, glosses: Any) -> alternations.Underlying:
        found = alternations.underlying(tuple(zip(words, glosses, strict=True)))
        return alternations.Underlying({}, ()) if found is None else found


class SaidOfParts:
    """A word of the parts a gloss names as it is said by their underlying forms and rules, a space between its sounds."""

    manifest = SAID_OF

    def invoke(self, found: alternations.Underlying, gloss: str) -> str:
        return found.said(gloss.split("-"))


class StressOf:
    """Where stress falls in a language, from words transcribed with their stress marked."""

    manifest = STRESS_OF

    def invoke(self, words: Any) -> stress.Placement:
        return stress.placed(tuple(words))


class StressIn:
    """A transcribed word with its stress marked where a language's placement puts it."""

    manifest = STRESS_IN

    def invoke(self, placement: stress.Placement, word: str) -> str:
        return placement.marked(word)


class ShapeOf:
    """What a syllable of a language may be, from its words in transcription."""

    manifest = SHAPE_OF

    def invoke(self, words: Any) -> shapes.Shape:
        return shapes.shape(tuple(words))


class CouldBe:
    """Those of some transcribed words that a language with this syllable could have, in the order given."""

    manifest = COULD_BE

    def invoke(self, shape: shapes.Shape, words: Any) -> tuple[str, ...]:
        return tuple(word for word in words if shape.could_be(word))


class WriteDown:
    """The sounds heard in a waveform, in order, each as a symbol of the alphabet, with a space between."""

    manifest = WRITE_DOWN

    def invoke(self, waveform: Any) -> str:
        return " ".join(writing.written(waveform))


class WriteDownIn:
    """The same, choosing among the symbols given: the sounds of the language spoken, where they are known."""

    manifest = WRITE_DOWN_IN

    def invoke(self, waveform: Any, symbols: Any) -> str:
        return " ".join(writing.written(waveform, tuple(symbols)))


class TakeLevel:
    """The level of a speaker from several stretches of their speech, to hear a short stretch by."""

    manifest = TAKE_LEVEL

    def invoke(self, waveforms: Any) -> tuple[np.ndarray, np.ndarray]:
        return level(tuple(waveforms))


class WriteDownLevelled:
    """Speech written down among the symbols given, heard by the level of more of its speaker's speech: for a word
    or two of a speaker of whom more has been heard."""

    manifest = WRITE_DOWN_LEVELLED

    def invoke(self, waveform: Any, symbols: Any, heard_by: Any) -> str:
        return " ".join(writing.written(waveform, tuple(symbols), heard_by))


class Know:
    """A language as its transcribed texts show it: which sounds it has and which follow which."""

    manifest = KNOW

    def invoke(self, texts: Any) -> writing.Known:
        return writing.Known(tuple(texts))


class WriteDownKnowing:
    """The sounds heard in a waveform, written as speech in a language known by its texts."""

    manifest = WRITE_DOWN_KNOWING

    def invoke(self, waveform: Any, known: writing.Known) -> str:
        return " ".join(writing.written_knowing(waveform, known))


def contribute(store: Store) -> Ref:
    items = (WAVE, HEARD, MELODY, PAIR, APART, POINTED, TAUGHT, READING, SITUATION, STEP, SOUGHT, PLACE, NAMED, MARKED, AGAIN, TOKENS,
             TOLD, IPA, SAID, WORDING, SOUNDS, ANALYSIS, KNOWN, LEVEL, CLASS, PHONEMES, CUT, GLOSS, UNDER, STRESS, SHAPE,
             *(Primitive(kind.manifest, f"{__name__}:{kind.__name__}", {})
               for kind in (Listen, Intone, Compare, Read, Act, Find, Understand, Meant, ListenIn, NameIn, Tell, SoundOf, SymbolFor,
                            InWords, FromWords, Transcribed, Analysed, AnalysedFor, WriteDown, WriteDownIn, Know,
                            WriteDownKnowing, TakeLevel, WriteDownLevelled, Phonemic, SaidAs, ClassOf, Underneath, SaidOfParts,
                            StressOf, StressIn, ShapeOf, CouldBe)))
    return store.put(Composite("phonetics", "31", tuple(store.put(item) for item in items)))
