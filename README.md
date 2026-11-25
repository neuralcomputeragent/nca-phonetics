# Phonetics

A listener for speech sounds, installed as an Elisa package. It turns a waveform into frames in which a phone said by
one person lies near the same phone said by another, says how unlike two heard stretches are, reads a fresh stretch
from a few that someone pointed at, and says whether to answer, hear again or ask. A learner of spoken words can
build on it instead of on raw frequency bands. Discover the `nca.packages` entry point `nca.phonetics`; the package
needs only NumPy and the core.

| Operation | Input | Result |
|---|---|---|
| `phonetics/listen` | `phonetics.waveform-16k`: finite mono samples at 16 kHz, between −1 and 1 | `phonetics.heard-frames`: one unit-length row of 64 numbers every 10 ms |
| `phonetics/compare` | `phonetics.heard-pair`: two heard stretches | `phonetics.unlikeness`: mean cosine distance along the best alignment, 0 for alike |
| `phonetics/find` | `phonetics.examples-and-longer-stretch`: heard examples of one sound, and a longer heard stretch | `phonetics.found-place`: the rows that hold the sound, its unlikeness to the nearest example, and the spread of its start and end over the examples that agree |
| `phonetics/read` | `phonetics.pointed-and-fresh`: a `Reader` holding the stretches pointed at so far, and one or more hearings of a fresh utterance | `phonetics.reading`: the thing chosen, its margin over the runner-up, and whether two readings still fit |
| `phonetics/act` | `phonetics.situation`: a reading, the hearings and utterances left, and what a hearing and a question cost | `phonetics.next-step`: `answer`, `hear again` or `ask` |

`sounding` cuts a clip padded with silence to the stretch that holds sound, `between` cuts heard rows by time, and
`warped` compares many pairs at once and gives what `phonetics/compare` gives for each.

## The listener

Forty log-mel bands every 10 ms (25 ms window), normalised over the stretch given, pass through two convolutions, a
two-layer recurrent pass in both directions, and a 64-unit layer, which is what `listen` returns. It was fitted to
name the phone of every frame in 22.8 hours of phone-aligned Common Voice speech in Catalan, English, Swahili,
Kinyarwanda, Bashkir and French (84 symbols, 6,000 updates). On speakers of those languages kept out of the fit it
names 75.6% of frames. The names are not part of this package; only the 64-unit layer is.

Read by its names in the International Phonetic Alphabet, as each corpus writes them, the fitted network names 71.5%
of speech frames in Catalan, 68.1% in Swahili and 56.3% in English for speakers kept out of the fit, and 44.0% in
Spanish and 41.8% in Italian, which it never heard (45.0% in Italian with length marks set aside). Marks are named
worse than letters: the long-vowel mark on 22% of its frames in Swahili, the nasal mark on 40% in French.

## What was measured

**Telling two phones apart across speakers.** A and B are two different phones from one speaker, each followed by
the same phone; X is one of them from another speaker. The answer is right when X lies nearer its own phone. Spanish
and Italian were heard by the listener for the first time in this test, as was the LibriSpeech corpus. Mean over the
phone pairs of a family, 2,000 triplets a direction; chance is 0.50.

| Family | Spanish | Italian | English (LibriSpeech dev-clean) |
|---|---:|---:|---:|
| voicing | 0.750 | 0.696 | 0.734 |
| place | 0.726 | 0.729 | 0.799 |
| manner | 0.716 | 0.750 | 0.863 |
| vowel quality | 0.751 | 0.737 | 0.760 |
| consonant length | | 0.554 | |
| frequency bands alone, mean of the first four | 0.604 | 0.622 | 0.664 |

No family reaches 0.90. Consonant length is not heard: the Italian score is no better than the frequency bands give.

**Learning words of an unheard language from fewer examples.** Eight Welsh and eight Ukrainian words; a teacher
points at the meaning of one spoken example at a time; after every eighth example the learner answers two blocks of
160 clips from people it has not been taught by, and has learned the words when both blocks reach 85%. The control
pools six other ways of hearing the same clips and was the strongest reader available. Mean examples needed over
sixteen teaching orders:

| Reader | Welsh | Ukrainian |
|---|---:|---:|
| control | 26.0 | 13.5 |
| this listener alone | 37.5 | 16.0 |
| control with this listener added | 17.0 | 8.5 |

Adding the listener saves 35% of the examples in Welsh and 37% in Ukrainian (95% intervals over teaching orders:
24 to 46% and 24 to 47%). Alone it is a worse reader of words than the control. The two vocabularies were answered
once, after the way of adding the listener had been chosen on four other vocabularies. The cuts between words come
from the corpus, and in Ukrainian most teaching orders already end at one example a word, the smallest count tried.

Heard through the kernel in a fresh process, a clip of about 0.4 s takes 6 ms (9 ms at the 95th percentile) and a
whole utterance 0.004 s a second of speech, two fresh processes return identical frames, and the process peaks at
372 MB with the core loaded.

**Following the convention that was taught.** Four syllables cross two distinctions, such as pa, ba, ta, da. The
same recordings are taught twice: once with the first distinction deciding what is pointed at, once with the second.
Spanish and Italian syllables cut from running speech by the corpus alignment; eight examples a syllable from one
half of the speakers, probes from the other half. Share of probes read as the taught convention requires, first
convention / second convention:

| Distinctions crossed | Spanish | Italian |
|---|---|---|
| voicing, place | 0.855 / 0.909 | 0.857 / 0.983 |
| voicing, vowel | 0.861 / 0.991 | 0.873 / 0.988 |
| place, vowel | 0.882 / 0.891 | 0.926 / 0.892 |
| manner (t, s), vowel | 0.957 / 0.907 | 0.958 / 0.856 |
| manner (n, l), vowel | 0.824 / 0.885 | 0.887 / 0.889 |
| vowel height, backness | 0.873 / 0.928 | 0.884 / 0.966 |

On raw frequency bands no set reaches 0.80 under both conventions. Consonant length fails here too: where ta
against tːa decides, Italian probes are read 0.62 right by the aligned comparison, and 0.72 once the reader may also
go by how long each stretch lasted (below).

**A distinction made by hand.** Italian pa and ba, each rendered as recorded and slowed to 0.6 of its speed with
pitch kept, so that length differs and nothing else does. Eight examples of each of the four kinds, probes from
other speakers. Where p or b decides the meaning, 0.833 right. Where length decides, 0.546 by the aligned comparison,
which stretches time and so removes what differs, and 0.775 with the duration reader: `Reader.read` compares the
lengths of two stretches beside their aligned sound, and answers by length when length accounts for what was pointed
at with at least two fewer mistakes. It compares lengths as heard, not against the speaker's own rate, which is why
it stops at 0.775.

**Finding a taught syllable in a sentence.** Eight examples of a syllable from teaching speakers; a whole Italian
sentence from another speaker is searched for it. The find is right when its middle lies inside an occurrence the
corpus alignment marks. Six sets of four syllables, 240 searches each: 62.8% found (56.7 to 65.8% by set), against
18.0% on raw frequency bands and 3.8% for a cut placed at random. In right finds the start is 10 to 20 ms and the
end 15 to 35 ms from the mark (medians), and the stated spreads hold the marked start in 76 to 84% and the end in 62
to 81% of them. Naming the marked stretch among the set's four syllables is right in 80.3%.

**Answering, hearing again, asking.** `Reader.read` marks a reading open when a reader of the early half and a
reader of the late half of the alignments both fit what was taught and choose differently. `phonetics/act` asks what
an utterance means when its reading is open and enough utterances are still to come, asks for another hearing when
the margin is one at which a hearing has gained more than it costs, and otherwise answers. Italian, streams of forty
fresh syllables, every hearing, reading and step a request to the kernel, a hearing costing 0.03 of a right answer
and a question 0.15:

| Teaching | answer at once | always hear three speakers | `phonetics/act` |
|---|---:|---:|---:|
| all four syllables pointed at: share right | 0.909 | 0.970 | 0.972, with 0.6 further hearings an utterance |
| the same, net of costs | 0.909 | 0.910 | 0.912 |
| two opposite syllables pointed at, the other two later in the stream (consonant by vowel) | 0.500 | 0.500 | 0.812, with 4 questions a stream |
| the same streams whole, net of costs | 0.738 | 0.688 | 0.776 |

Hearing again cannot settle which distinction the teacher means; a question can, and the answer decides how later
utterances are read. Limits: an open convention is noticed on about half of the fresh syllables when a consonant
and a vowel distinction are crossed, and not when both sit in the consonant or both in the vowel, where asking then
costs more than it gains (0.701 against 0.750 net); with all four syllables taught it still asks 1.5 needless
questions a stream.

## What it covers

| Family | Natural recordings | Standing |
|---|---|---|
| voicing, place, manner, vowel quality | Spanish, Italian, English: told apart across speakers; taught conventions followed | 0.70 to 0.86 across speakers, under the 0.90 aimed at; conventions 0.82 to 0.99 |
| consonant length | Italian | not told apart (0.55); followed as a convention 0.72 |
| vowel length, nasal vowels | Swahili, French: named only | marks named on 22% and 40% of frames; telling apart untested |
| aspiration, pitch and tone, stress and intonation | none heard by this listener | untested; each band is normalised over the stretch, and no tone or stress was taught |
| clicks, ejectives | no aligned recordings were available | untested |

No synthetic speech was used; the one distinction made by hand is the slowed recording above.

## Reproducing

`evaluation/teach_words.py folder deployment` runs the word test through the installed package and prints the
counts, a digest of the frames heard, the time a clip takes and the memory used. `evaluation/act_on_utterances.py
folder hear` and then `folder act` run the streams of syllables. Each docstring names the files it reads. Both need
`ffmpeg` to decode audio.
