# Phonetics

A listener for speech sounds, installed as an Elisa package. It turns a waveform into frames in which a phone said by
one person lies near the same phone said by another, and it says how unlike two heard stretches are. A learner of
spoken words can build on it instead of on raw frequency bands. Discover the `nca.packages` entry point
`nca.phonetics`; the package needs only NumPy and the core.

| Operation | Input | Result |
|---|---|---|
| `phonetics/listen` | `phonetics.waveform-16k`: finite mono samples at 16 kHz, between −1 and 1 | `phonetics.heard-frames`: one unit-length row of 64 numbers every 10 ms |
| `phonetics/compare` | `phonetics.heard-pair`: two heard stretches | `phonetics.unlikeness`: mean cosine distance along the best alignment, 0 for alike |

`sounding` cuts a clip padded with silence to the stretch that holds sound. `warped` compares many pairs at once and
gives what `phonetics/compare` gives for each.

## The listener

Forty log-mel bands every 10 ms (25 ms window), normalised over the stretch given, pass through two convolutions, a
two-layer recurrent pass in both directions, and a 64-unit layer, which is what `listen` returns. It was fitted to
name the phone of every frame in 22.8 hours of phone-aligned Common Voice speech in Catalan, English, Swahili,
Kinyarwanda, Bashkir and French (84 symbols, 6,000 updates). On speakers of those languages kept out of the fit it
names 75.6% of frames. The names are not part of this package; only the 64-unit layer is.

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

Heard through the kernel in a fresh process, a clip of about 0.4 s takes 6 ms (9 ms at the 95th percentile), two
fresh processes return identical frames, and the process peaks at 372 MB with the core loaded.

## Reproducing the word test

`evaluation/teach_words.py folder deployment` runs the test through the installed package and prints the counts,
a digest of the frames heard, the time a clip takes and the memory used. Its docstring names the files it reads.
It needs `ffmpeg` to decode the clips.
