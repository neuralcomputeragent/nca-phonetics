# Phonetics

A listener for speech sounds, installed as an Elisa package. It turns a waveform into frames in which a phone said by
one person lies near the same phone said by another, says how unlike two heard stretches are, reads a fresh stretch
from a few that someone pointed at, and says whether to answer, hear again or ask. Beside the frames it measures the
melody of the voice, which the frames do not carry. A learner of spoken words can
build on it instead of on raw frequency bands. Discover the `nca.packages` entry point `nca.phonetics`; the package
needs only NumPy and the core.

| Operation | Input | Result |
|---|---|---|
| `phonetics/listen` | `phonetics.waveform-16k`: finite mono samples at 16 kHz, between −1 and 1 | `phonetics.heard-frames`: one unit-length row of 320 numbers every 10 ms |
| `phonetics/intone` | `phonetics.waveform-16k` | `phonetics.melody`: three numbers every 10 ms, in step with the heard rows: the pitch in octaves above the stretch's median, 1 where a pitch was found, and the loudness in bels below the loudest frame |
| `phonetics/compare` | `phonetics.heard-pair`: two heard stretches | `phonetics.unlikeness`: mean cosine distance along the best alignment, 0 for alike |
| `phonetics/find` | `phonetics.examples-and-longer-stretch`: heard examples of one sound, and a longer heard stretch | `phonetics.found-place`: the rows that hold the sound, its unlikeness to the nearest example, and the spread of its start and end over the examples that agree |
| `phonetics/read` | `phonetics.pointed-and-fresh`: a `Reader` holding the stretches pointed at so far, one or more hearings of a fresh utterance, and optionally the melody of each hearing | `phonetics.reading`: the thing chosen, its margin over the runner-up, and whether two readings still fit |
| `phonetics/act` | `phonetics.situation`: a reading, the hearings and utterances left, and what a hearing and a question cost | `phonetics.next-step`: `answer`, `hear again` or `ask` |
| `phonetics/understand` | `phonetics.taught-reader`: a `Reader` holding the stretches pointed at so far; `phonetics.heard-frames` | `phonetics.reading` |
| `phonetics/meant` | `phonetics.reading`; a sequence of things of any one type, one for each thing a teacher pointed at | the thing chosen, of that type |
| `phonetics/listen-in` | `phonetics.marked-waveform`: a waveform with the start and end, in seconds, of a stretch in it | `phonetics.heard-frames`: the rows of that stretch, heard within its whole utterance |
| `phonetics/name-in` | `phonetics.marked-waveform` | `phonetics.named-frames`: for that stretch, one unit-length row every 10 ms of what the two listeners take the sound to be: the root of each one's chances over the phone symbols it was fitted to name (84 and 133), side by side |
| `phonetics/sound-of` | `phonetics.ipa`: text in the International Phonetic Alphabet, here one symbol with its marks | `phonetics.sound-terms`: what it says of its sound, as a set of terms (`voiceless`, `dental`, `plosive`) |
| `phonetics/symbol-for` | `phonetics.sound-terms` | `phonetics.ipa`: the letter that needs the fewest marks, with those marks |
| `phonetics/in-words`, `phonetics/from-words` | `phonetics.sound-terms`, or `phonetics.sound-wording` | the other of the two: `voiceless aspirated dental plosive` |
| `phonetics/transcribed` | `phonetics.ipa`: a transcription | `phonetics.transcribed-sounds`: its sounds, tones and the signs between them in order, each sound with what is said of it |
| `phonetics/analysed` | a sequence of `phonetics.ipa`: a language's words in transcription | `phonetics.phonemic-analysis`: a pair of words for every two sounds that contrast, the rules by which one phoneme is said two ways (`/s/ is [ʃ] before a close front vowel`), and the phonemes |
| `phonetics/analysed-for` | a language's words in transcription; a sequence of groups of `phonetics.ipa`: the sounds a question names | `phonetics.phonemic-analysis` of those sounds: each group asked whether it is one phoneme |
| `phonetics/phonemic` | a `phonetics.phonemic-analysis`; `phonetics.ipa`: a word in transcription | `phonetics.phonemic-form`: the word as its phonemes, each written as its phoneme is said elsewhere, with a space between |
| `phonetics/said-as` | a `phonetics.phonemic-analysis`; a `phonetics.phonemic-form` | `phonetics.ipa`: the word as the rules of the analysis have it said |
| `phonetics/class-of` | a sequence of `phonetics.ipa`: some sounds; a sequence of `phonetics.ipa`: the sounds of their language | `phonetics.sound-class`: the class they are among those sounds in a phonetician's words (`voiceless plosive`), or `no class` |
| `phonetics/underlying` | a sequence of `phonetics.cut-word`: words with a hyphen between their parts; a sequence of `phonetics.gloss`: the names of each word's parts | `phonetics.underlying-forms`: what each part is underneath, and the rules by which it is said as it is |
| `phonetics/said-of-parts` | a `phonetics.underlying-forms`; a `phonetics.gloss` | `phonetics.ipa`: the word of those parts as it is said, with a space between its sounds |
| `phonetics/stress-of` | a sequence of `phonetics.ipa`: words with their stress marked (`paˈlata`) | `phonetics.stress-placement`: where stress falls in the language, in words; no statement where it belongs to each word |
| `phonetics/stress-in` | a `phonetics.stress-placement`; a `phonetics.ipa`: a word | `phonetics.ipa`: the word with its stress marked |
| `phonetics/shape-of` | a sequence of `phonetics.ipa`: a language's words | `phonetics.syllable-shape`: what may begin and end a syllable of it |
| `phonetics/could-be-words` | a `phonetics.syllable-shape`; a sequence of `phonetics.ipa`: words | a sequence of `phonetics.ipa`: those of them the language could have |
| `phonetics/write-down` | `phonetics.waveform-16k` | `phonetics.ipa`: the sounds heard, in order, each as a symbol of the alphabet, with a space between |
| `phonetics/write-down-in` | `phonetics.waveform-16k`; a sequence of `phonetics.ipa`: the symbols to choose among, such as one language's sounds | `phonetics.ipa` |
| `phonetics/level` | a sequence of `phonetics.waveform-16k`: stretches of one speaker in one room | `phonetics.level`: the mean and the spread of each of forty bands over them |
| `phonetics/write-down-levelled` | `phonetics.waveform-16k`; a sequence of `phonetics.ipa`; `phonetics.level` | `phonetics.ipa`: the stretch written among those symbols, heard by the speaker's level and not by its own |
| `phonetics/know` | a sequence of `phonetics.ipa`: transcribed texts of one language | `phonetics.known-language`: its sounds, and how often each follows those before it |
| `phonetics/write-down-knowing` | `phonetics.waveform-16k`; `phonetics.known-language` | `phonetics.ipa`: the speech written as that language, by a search in which a sound also counts for how often the language has it there |
| `phonetics/tell` | `phonetics.tokens-of-two-kinds`: named stretches of a first kind, of a second kind and of a fresh sound, how many more of each may be asked for, and what an asking costs as a share of what a right answer is worth (0.02 unless stated) | `phonetics.told-apart`: the kind the fresh sound is, its lead, the chance that it is right, and the stretches the answer rests on |

The last two let the kernel plan from a waveform to an expert of another package: `listen`, `understand` and `meant`
turn a sound into whatever the taught word stands for, in the type that expert takes.

`tell` asks before it answers, and what decides is the kernel's thinking frame, not a rule of this package. It
compares stretches as `name-in` gives them: the naming chances keep what the listeners can name and drop the rest of
the sound, which tells two phones apart across voices better than the heard rows (and teaches a new word worse, so
words keep the heard rows). The nearer kind is the answer, and its chance is read by the kernel's calibration: the
lead goes through a temperature the kernel's rungs fitted for the input's group, which is how many stretches of each
it rests on and how far apart the sounds are (a lead between distant sounds is worth about twice one between near
sounds). Beside the answer stands one more hypothesis: asking again for the sound whose asking is worth most, with
that worth as its chance, which is what the answer after it is expected to be worth, read from a record of askings,
less the charge the request states (`nca.asking.Askings`, `Worth`, `Unsure`). The frame takes the larger. So how sure is
sure enough, and whose sound to ask for, follow from the charge and the record, and a request that states a dearer
charge asks less. The temperatures and the record are data of this package (`telling.npz`, made by `telling.fit`
from trials in which every stretch was heard), fitted on Catalan and English speakers kept out of the listeners'
fitting. An asking is a request, from inside `tell`'s own, for a named stretch for `phonetics.say-again` (which of
the three, and how many it already has). The kernel plans that request from whatever
installed expert gives a `phonetics.marked-waveform` for it, and `name-in`. The package names no such expert; a
speaker, a recording or a memory of what was said may stand behind it.

`sounding` cuts a clip padded with silence to the stretch that holds sound, `between` cuts heard rows by time, and
`warped` compares many pairs at once and gives what `phonetics/compare` gives for each, and `sung` and `stressed` compare the
pitch and the loudness of many pairs. `Reader.teach` and `Reader.read` take a stretch's melody as an optional last argument.
`Reader.overhear` keeps a stretch nobody pointed at anything for: at reading time it is read by what was pointed at
and then counts beside it under its own reading.

## The alphabet

`alphabet` holds the chart of the International Phonetic Association (2020): 107 letters, the marks, the tie bar, tone
letters and the signs between sounds. What a symbol says is a set of terms. A mark adds a term or takes the place of
one (the ring makes a voiced sound voiceless, the bridge an alveolar one dental); two letters under a tie bar are one
sound (a plosive let go as a fricative is an affricate at the fricative's place; two sounds of one manner are that
manner at both places). So a symbol nobody listed is read by its parts, and `symbol` writes the letter with the fewest
marks for anything that can be said. `sharing` gives the letters of a class (`voiced fricative`, `sibilant`,
`front rounded vowel`), `shared` what a set of symbols has in common, `difference` what two symbols differ in.
`class_of` gives the class some sounds are among the sounds of a language: the fewest terms said of each of them and
of no other sound there, so `b d ɡ` are the voiced plosives of Spanish and `p s m` are no class of it. A vowel is
then also high, mid or low, and front or back where it is nearly so, since a course's classes span two steps of the
chart; of two classes as short the one that names a kind of sound is taken, the narrower kind first. Of 24 such
questions over six languages, written before any was run, 22 were answered as a course would on the first run (it
said `voiced obstruent` for the voiced plosives of a language with no other voiced obstruent, and `continuant` for
two fricatives), and all 24 once the choice among classes as short was settled as above. With the
four operations the kernel plans from a wording to its symbol and back. The tests hold the module against a second
writing of the chart, every letter by its code point with a phonetician's wording. Of the 22,825 sounds phoneticians
marked in words of 95 languages (571 different symbols), 99.5% are read as one sound, 0.35% as a run of two (glides
written as one unit), and 0.11% use signs outside the alphabet (a dot below, a raised s).

`segments` reads a segment as a description of a language lists it. An inventory writes many of its sounds as several
letters with no tie bar, and listed as one segment they are one sound, of a kind that follows from the letters:
`mb` a prenasalized plosive, `ts` an affricate, `kp` one plosive at two places, `kɦ` a plosive let go with breathy
voice, `ŋǀ` a click with air through the nose, `ʰk` and `ˀm` sounds that begin with breath or a closed glottis,
`ai` a glide between two qualities, `tr` a plosive with a rhotic release, `tl` and `pm` with a lateral and a nasal
one, `kǃx` a click whose back closure is let go as a fricative. Of two readings a description does not tell apart
(`n̪|n`) it keeps what both say. `read` gives the terms and `said` the wording, and `phonetics/sound-of` reads a listed segment so, so the kernel
plans from `mb` to "prenasalized voiced bilabial plosive". Held against the 3,123 segments of
PHOIBLE 2.0.1 (Moran and McCloy 2019; 3,020 inventories), the alphabet alone read 47.9% of the distinct segments and
86.5% of the entries, where 85 and 97 had been said beforehand; with this module it read 87.6% and 99.3% on its first
run, 96.3% and 99.8% with releases and the clicks' second letters (96 said), and 98.2% and 99.9% with the two
signs PHOIBLE uses in its own way, looked up in its conventions and not guessed: an x below for a frictionalized
sound and an equals sign below for a non-sibilant one (98.2 said). What it says agrees with PHOIBLE's own features
in 98.5% of 14,184 answers to seven questions (vowel or consonant, air through the nose, affricate, lateral, long,
voiced, lips). Not read: capitals for a sound left partly untold, and two sounds that are not one (`st`, `xk`).
An affricate whose two letters are made at
different places (`pʃ`) is read at the fricative's place, which loses the lips.

## Analysis

`analysis.analysed` takes a language's words in transcription. Two sounds contrast where two words differ in them
alone. Two sounds that never contrast, never stand in the same surroundings and are near each other by what the
alphabet says of them may be one phoneme: one of them is then found only where its neighbours are of a class the
alphabet can name (the fewest terms said of all those neighbours and of none of the other sound's), stated in the
plainest words that fit: `/t/ is [t͡ʃ] before a close front vowel`, `/i/ is [i̥] between a voiceless sound and a
voiceless sound`, `/l/ is [ɾ] before a vowel`.

Whether they are joined is a matter of odds. The ways the meetings of the two could have been dealt out stand against
the classes tried and against how likely the change is beforehand. A change with a reason in its surroundings is
looked for in few places. A reason is had in one of two ways. By rules that hold whatever the change: each step of
it (on one scale of the chart: voicing, place, manner, height, backness, rounding, or a mark) is what is said of the
neighbours there, a stop or a trill is let through after a sound that lets the air through, a liquid has its own
way before a vowel, a sound gains what sounds gain for standing first or last in a word, a sonorant with no vowel
beside it is syllabic. What is said of a neighbour counts across vowels and consonants (`KIN`): a front vowel and a
palatal place are one gesture, a back vowel and a velar, uvular or pharyngeal one, a rounded vowel and a labial one,
so `/n/ is [ɲ] before a close vowel` has its reason though the chart says `palatal` of no vowel. Or by what a solved
problem has shown: `problems.json` is a book of 47 problems with their keys, and from each key `taught` reads
lessons, one for every step of a change with the smallest class of neighbours that tells where it happens (an
alveolar made postalveolar before a front vowel, a vowel nasalized after a nasal, a sonorant voiceless at the end
of a word); a change has a reason when every step of it was met in such surroundings in the book. So the
particular reasons are learned, and the book grows by problems; `analysed(words, known=...)` takes other lessons
than the book's. A key added to the book should be checked against the others before it is kept: a lesson read off
one key can fit an accident in another problem (a key for vowels long at the end of a word, read the other way
round, joined two vowels of another language). A change without a reason needs a hundred times the evidence, and an obstruent does not change
its manner, its voicing or the part of the mouth it is made with without one at
all. Pairs that share a step of change under one rule are one rule and their evidence counts together, which is how
fifteen words settle that `t`, `s` and `z` are each said further back before `i` when no pair could settle it alone;
once a rule is settled, a sound met too seldom to judge stands beside one that changes in exactly the same way. Two
more sounds of the same kind that differ in just that way where the rule does not hold speak against it: Russian
`tʲ` at the end of a word shows that the consonants are not palatalized by the vowel after them, so it is the vowel
that follows from the consonant. A class may stand on either side (`/q/ is [k] next to a front vowel`), of two
terms where no one term will do (`/s/ is [ʃ] next to a close front vowel`); what a solved problem has shown on one
side of such neighbours is a reason beside them. A sound is a
way of saying the nearest phoneme the rule allows and, of those as near, one whose change has its reason there; a
phoneme has one way in one place, and one said three ways has as its home the way met in the most surroundings. Two
sounds are never each the reason for the other: once a vowel is found backed beside a pharyngealized consonant, that
consonant is not then taken for a plain one pharyngealized by the vowel.

A course problem usually names the sounds to look at. `analysed(words, asked=...)` takes such groups of sounds,
looks at those only, and asks no odds of them: two named sounds are apart where two words differ in them alone, one
phoneme where they never share a place and some class tells the surroundings of one from the other's (the nearest
pair first, a reasoned class before an unreasoned one), and left apart otherwise. Two sounds that contrast and
differ as the named ones do still speak against a rule they do not keep to: German `t` and `d` contrast, so `k` at
the end of a word is not taken for a way of saying `ɡ`.

Where no class of the two neighbours tells two named sounds apart, a wider rule is looked for: one that names the
sound beyond a neighbour (`/a/ is [ʌ] where a voiceless sound follows the sound after`, `/i/ is [ɪ] before a
consonant where the sound after ends the word`), or two places joined by "or" (`/s/ is [z] before a voiced
consonant, or between a vowel and a vowel`). `Rule.holds(before, after, behind, beyond)` takes the sounds beyond the
neighbours for such rules. A wider rule fits many an accident, so it alone is asked for evidence: the meetings of
the two sounds must be such as could have been dealt out twenty ways. Of the wider rules found, the one in fewest
words is taken.

With no sound named a wider rule is stated only where it has a reason, which then stands in for the question: each
of two places joined by "or" has its own reason, or the sound beyond a neighbour is a vowel and the vowel that
changes gains a height, a backness or a rounding said of it (`/i/ is [y] where a rounded vowel follows the sound
after`). It is tried once nothing plainer is left, and asked for the odds of a reasoned rule of one more term.

Of two rules that fit the words as well, the one stated by what the sound gains, or its kin, is taken: velars are
labialized `before a rounded vowel`, not before a back one, where every rounded vowel met is back.

Which of two sounds a phoneme is written with follows from the surroundings where only one of them keeps to a place
that can be stated. Where each does (`p̚` at the end of a word, `p` before a vowel) the surroundings do not decide,
and the phoneme is written as a course writes it: with the sound that has fewer marks, the mark being what the sound
gains in its place; of two written as plainly, with the one said before a vowel, where a consonant is said in full,
unless it differs from the other only by what vowels are (a stop voiced before a vowel has taken the vowel's
voice). Against a key of the phonemes a course writes for 116 problems, that is 191 of 200 phonemes with the sounds
named and 161 of 166 with none named (179 and 150 before it), and 13 of 14 on a set written afterwards and run
once. Not reached: a sound whose place is "before a consonant or at the end of a word" (dark `l`), and voicing lost
at the end of a word, which is stated as voicing gained before a voiced sound.

In languages made with one known rule (eight kinds of rule, twenty or more languages of 600 words each) it finds that
rule and no other every time. The book's 47 problems are lists of 11 to 44 words. With the sounds named all 47 are
solved, also when a problem's own key is held out of the lessons. With no sound named 40 are solved, 33 of them from
the lessons of the other problems alone; the other seven each rest on a step that no other key shows (a vowel long
before a voiced sound, a nasal made a plosive at the beginning of a word). The seven it does not solve join or
leave apart a sound on too few words. Two problems are not in the book because no class of the neighbours states
their rule (Northern Italian `z` between vowels or before a voiced consonant; Canadian raising, which follows from
the consonant two sounds on): they are solved by a wider rule when their sounds are named; with none named the
first is solved, since each of its two places has a reason, and the second is not.

The figures that count are those of a set while still unseen, each of twelve or thirteen problems written whole and
run once. With no sound named: 3, 7, 4 and 4 for the four sets that became the book, each run before the mending
that followed it; then 8, 5, 6, 6, 8, 4, 11 and 7 of 12 on eight later sets. With the sounds named: 45 of the first 49,
then 12, 11, 12, 11, 12, 12, 12 and 12 of 12; the two misses were a slip in a key and a rule over syllables, which a wider
rule now states. The count with no sound named follows what a set happens to ask: the set of 4 was written to need
rules beyond the neighbours, the set of 11 is mostly sounds taking after their neighbours, and the package before
that day's changes scores 10 on it. Until the sixth set the particular reasons were a table written by hand. Set beside it on two unseen
sets, the lessons of the book with the general rules solved 9 and 6 where the table solved 10 and 6, so the table
was taken out. General rules added after a set's misses (the kin of vowels and consonants among them) solved eleven
more of the problems already seen and changed no answer on the two sets written after them. The wider rules, added
when three named problems were found that no class of the neighbours states, took the next set from 8 to 12. What
is still missing with no sound named is a change whose reason no key shows and no general rule covers (`r` for `l`
after coronals, a vowel creaky before a glottal stop), a rule beyond the neighbours that is no vowel taking after a
vowel (a closed syllable, the voicing of the consonant two sounds on), and two sounds the chart puts far apart (a
glide and its vowel, `t` and a tap). A fricative and an approximant count as half a step of manner apart, as a
plosive and its affricate do, which brought `v` and `w` within reach and solved two problems already seen.

An analysis also answers what a course asks next. `Analysis.phonemic` writes a word as its phonemes, and
`Analysis.said` says a word given by its phonemes: each phoneme in the way its rules give between its neighbours as
they are themselves said, so a rule that waits on another's outcome gets it (a vowel nasalized only before the velar
nasal, where the nasal is velar only before a velar). Every word of every problem on file, 5,200 readings with and
without the sounds named, comes back from its phonemic form as it was written; and of twelve phonemic words that are
in no problem's data, all twelve were said as the key has them on the first run.

## Alternations

`nca_phonetics.alternations` does the other half of a first course: words given cut into their parts with what each
part means (`rat` "wheel", `rad-əs` "wheel-of"), where a part is said more than one way, and the question what the
part is underneath and by what rule it comes to be said as it is. The two sounds are both phonemes of the language,
so the analysis of contrast has nothing to say; the reasoning is its own, on the same classes and reasons.

```python
from nca_phonetics import alternations

found = alternations.underlying([("rat", "wheel"), ("rad-əs", "wheel-of"), ("rat", "advice"), ("rat-əs", "advice-of")])
found.parts["wheel"]                         # ('r', 'a', 'd')
[alternations.worded(rule) for rule in found.rules]   # ['/d/ is [t] at the end of a word']
found.said(["wheel", "of"])                  # 'r a d ə s'
```

An account ("the part has `d`, said `t` at the end of a word") stands if its rule is true of every word given: the
places where the alternating sound is said the second way must be of a class that no place of the first sound is
of, in any word. A stem that keeps `t` between vowels is what refutes "`t` is voiced between vowels". A sound
dropped is an alternation with nothing (it is underneath, and said as nothing where no kept instance of it stands);
a sound put in has nothing underneath, and its place must be one that no two sounds standing together anywhere are
of. Two sounds of a kind that alternate where no class of their neighbours says why may follow the last of their
kind before, whatever stands between: a vowel takes after the vowel before it, and a liquid is made unlike the
liquid before it (`-alis`, `-aris` after a stem with an `l`). The ways a part is said are laid along one another
by the laying that changes least, so a suffix said `s`, `z` and `ɪz` is a vowel put in and a `z` said voiceless.
Of two alternating sounds some parts may have the one underneath and others the other, with a rule each way (an
obstruent takes the voicing of the next). Of the accounts that stand, the one that states all the alternations
with the fewest places is taken, so a pair that no stem settles goes the way of the pairs beside it; then the one
whose changes have their reasons; then the one in the plainer words. A class is stated by what names the reason:
what the sound gains there, or loses there when it is made unlike its neighbour. A rule shared by several sounds
reaches the other sounds of the plainest class it is true of, where the change gives a sound the language has. The
answer is checked: every word given, said from its parts' underlying forms by the rules, must come back, a rule
that waits on another's outcome gets it, and accounts are tried in the order of their worth until one does. Where
none does, or the words contradict one another, the answer is nothing.

Where no class of the sounds said beside an alternating sound says why, the sounds underneath are looked at in
the same way, and a rule found there is stated of them and applied by them whatever becomes of them: a nasal
takes the place of a stop that is itself dropped ("before a labial sound, by the sounds underneath"). The order of
trust for one alternation is one class of what is said, one class of what is underneath, then the wider
statements of each; of whole accounts with equally few places, the one with fewer rules of what is underneath. A
sound may follow the next of its kind after as well as the last before (a prefix sibilant like a later one), and
may join a kind because one of that kind stands earlier in the word (a lateral said nasal after a nasal anywhere).
A sound put in where no one class of either neighbour says so may stand between two sounds of one class of two
terms ("between two coronal plosive consonants"). Of a sound said three ways one way may come first: its rule is
followed wherever it holds, and the other's need only be true of the places left. `Underlying.rules` is in that
order, and of two rules that hold of one sound in one place the earlier is followed.

A sound said in several ways, each the same as the sound after it, is one rule ("/l/ is said as the next sound
before a coronal sound"), and so reaches neighbours not among the words. A sound may join what it gains because a
sound of that stands earlier in the word, whatever stands between, which is how a suffix passes over the vowels
that do not count ("/æ/ is [a] where a nonfront vowel stands earlier in the word"). Close and close-mid vowels
are tense and near-close and open-mid ones lax, the two sets a language with tongue-root harmony keeps apart. A
sound that stands only where a rule gives it, at the edge of a part past which the rule looks, has underneath the
sound the rule makes it from (a stem met only as `leta` after a vowel is `deta` after a nasal, where `l` is what
`d` is said as after a vowel); within a part it is left as said. A sound that has every class shared by the
sounds changed in one place is changed as the nearest of them is, even where the outcome is a sound not met.

Accounts are weighed in this order: the fewest places (two places joined count as two, unless they are the end of
a syllable: the end of a word, or before a consonant); the most changes that have their reasons; the least strained
rules, in the order of trust (one class of what is said; one class where two parts meet, or of what is underneath;
a statement with a sound beyond a neighbour; two places joined); then plain words. Changes alike in several sounds
are one rule: where their plain statements do not agree on a place, one statement is looked for that is true of
them all together, among the sounds underneath too (three vowels said through the nose "before a nasal consonant
where the sound after ends the word, by the sounds underneath", and so a fourth vowel not among those that
alternate). A rule may hold only where the sound and the neighbour it names belong to different parts ("/t/ is
[t͡ʃ] before a close vowel, where two parts meet", a stem's own `ti` left alone). An account whose words do not
come back is tried again with one of its rules stated in another of its places before the next account is.

Five sets of twelve problems were each written whole, with new words of the same parts as tests, and run once.
The first, on a first version that knew only one sound for another between two neighbours: 6 of 12, as said
beforehand. The second, of my own devising like the first: 10 of 12, where 9 was said. The third, from the
repertoire courses draw on: 5 of 12, where 9 was said, and two of the five were right by their tests and not by
their rules. The fourth and fifth, from the same repertoire, each after the module had been taught what the set
before wanted: 6 of 12, where 7 was said, and 8 of 12, where 7 was said, right by their rules too. Run again on the
module as it is, the five sets give 12, 12, 11, 11 and 12 (one of the third's problems had a word that
contradicted its key, set right after its first run). The two still missed are each answered by an account that
gives every word and test back but is not the key's: a prefix of two sounds said as one before a vowel (the prefix
underneath as it is said before a vowel, and a vowel put in), and a vowel put in before a consonant then said as a
vowel (the vowel underneath, and dropped). In both the words given do not refute the other account. A vowel
raised before a voiced consonant that is then said voiceless is right by its tests through a rule that is an
accident of the words given.

A sixth set, of twelve kinds none of the five had, was written whole after that and run once: 3 of 12, where 8
was said. The second runs above measured what the module had been given after each set, not what it does on a
new one; the first runs, 6, 10, 5, 6, 8 and 3, are the honest figure, and the last is the lowest because its kinds
were chosen to be new. What the misses wanted was not six more kinds but four general things, added since: what
each part has underneath is read off the one surrounding where the parts differ (a stem's nasal that takes the
place of the next stop is what the bare word says); a sound met only where a rule gives it has the rule's sound
underneath when it stands where the rule looks out of its part; a sound changed next to the very same sound is so
stated, of every sound; a sound may lose what a later sound has; and a glide put in beside the vowel of its own
gesture has its reason. With these the sixth set gives 8 and the five before it are unchanged. Still missed there:
two sounds that change places (right by its tests, as a sound dropped and a sound put in), two vowels made one,
and a suffix's tone, which follows the stem's last tone while the stem's own tones do not follow each other.

A seventh set, again of twelve new kinds, run once on the module with those statements: 5 of 12, where 6 was
said, and 7 by its tests. First runs are 6, 10, 5, 6, 8, 3, 5 (43 of 84). Three more general things were added
after it: of two accounts otherwise alike, a consonant is underneath as it is said before a vowel; a stop put in
at its neighbour's place has its reason; and a change found in several sounds is carried to a sound of the
plainest class none of which stands there unchanged, where what it would gain is borne by a sound of its manner
that the words hold (`e` long where `a`, `o` and `u` are, long vowels being met; no voiceless nasals where stops
are voiceless). Changes alike in several sounds, stated of one place where another sound of their class stands
unchanged, are stated of the narrower place that sound is not in (`p` and `k` dropped between two consonants, not
"before a consonant", since `t` stands before a consonant after a vowel), and so reach that sound too. The seven
sets then give 12, 12, 11, 11, 12, 8 and 8. Not reached in the seventh: a part said twice, a vowel put in that
copies the vowel before, a stop put in between a nasal and a liquid (right by its tests), and a nasal before
voiced stops at the beginning of a word, which the words given also allow to be a nasal dropped after a prefix.

An eighth set, run once on 0.31.0: 6 of 12, as said beforehand, so first runs are 6, 10, 5, 6, 8, 3, 5, 6: half
of 96, and the general statements have not yet moved that. Two things its misses showed were added: a neighbour
that ends a syllable (before a nasal at the end of a word, or before a nasal and a consonant) is one place, as the
end of a syllable itself is; and a sound may lose its own kind before a later sound of that kind (a nasal said as
a liquid when a nasal follows), which the statement of what a sound loses had left out for the four kinds that
have tiers. The eighth set then gives 8. One more thing was found on the way: where two classes were equally
plain, which was tried first followed the order of a set, which Python changes from run to run, so one answer in
the seventh set changed with it. Ties are now broken by name, and the figures here are the same under any seed.

A sound at the edge of a part that the words show one way only is settled by the rest of the words: where a rule
puts a sound in and the sound stands nowhere else, it is not underneath in a part met only with it; where a rule
drops a sound and nothing ever stands in surroundings of the sort the sound stands in, a part met only without
it has it. Of accounts otherwise alike, the one with fewer sounds underneath is kept (a glottal stop before every
vowel that begins a word is put in, not underneath and dropped after a prefix). The eighth set then gives 9.

A ninth set, of the plainer kinds left, run once on 0.33.0: 9 of 12, where 8 was said, and 11 by its tests; first
runs over nine sets are 58 of 108. One thing followed from it: a rule that makes a consonant fuller just before a
vowel is counted no reason, whatever the lessons say of its change, so that `t` said as a glottal stop where a
syllable ends is not turned into a glottal stop said as `t` before a vowel.

Three more statements, on 0.35.0. Accounts alike on every count are told apart by the plainer writing of what is
underneath. A slot where another sound of the same alternation is put in counts against a put-in rule, so a stop
put in after a nasal is stated by the nasal's place and not as one stop said three ways. And a vowel put in where
two consonants would else stand together at the edge of a word (before the two at its beginning, between or after
them at its end) is one place and has a reason, so it is stated by the two consonants and not by the kind of the
first. Second runs of the nine sets are then 12, 12, 11, 11, 12, 9, 9, 9, 11, the same under any seed.

A tenth set, of plain kinds not met before (one change in one place each), run once on 0.35.0: 12 of 12, where 7
was said; first runs over ten sets are 70 of 120. After it, on 0.36.0, a vowel put in only after the same vowel is
stated as the vowel before said again, which gives the vowel for stems whose vowel no word showed put in; the
seventh set then gives 10. Changes alike that no one place of what is said states are also offered one place
each by its own sound underneath (a vowel long after the same vowel, which is then dropped: two like vowels made
one), and the eighth set gives 10.

An eleventh set, of harder kinds (two rules that meet, chains, a place that is not one class), eight problems run
once on 0.36.1: 4 of 8, where 3 was said; first runs over eleven sets are 74 of 128. Two rules in order came out
where each has its own place. One thing followed: changes that differ only by a move of place within one part of
the mouth (`d` let through as a dental beside `b` and `ɡ` let through where they are) are alike, so a chain in
which voiceless stops are voiced between vowels while voiced ones are let through there is stated with stops
underneath. Not reached there: a chain of vowels at the end of a word, and a place that takes four unlike sounds.

An account's rules are also given as a phonologist states them (`nca_phonetics.stating`, since 0.40.0): rules of
several sounds with one change in one place are said once, of the class those sounds are among the sounds
underneath in the words (`voiced plosives are voiceless before a voiceless sound`, `consonants are dropped at the
end of a word`); a rule alone, or sounds that are no class, keep the words they had.

Stress (`nca_phonetics.stress`, since 0.37.0) is placed from words marked for it. The statements tried are those a
first course knows, the plainest first: a syllable counted from an edge of the word (the first, the last, the one
before the last, the second, the third from either edge); the last syllable if heavy and else the one before, the
one before the last if heavy and else the third from the end, and the three together; the first or the last heavy
syllable of the word with a counted syllable where none is heavy. A syllable is heavy by a long vowel, or by a long
vowel or a closing consonant, or (where the words have no long vowel) by a closing consonant, and a word's last
consonant may be left uncounted. Syllables are cut by the words: of the consonants between two vowels the second
vowel takes the longest run some word begins with. The first statement that places every marked word is given;
where none does, stress belongs to each word. A first set of twelve such problems, written by the hand that wrote
the list and so a check of the code more than a measure: 12 of 12.

Where words are marked with second stresses too (since 0.38.0), the statements tried first are of feet: every
second syllable counted from the beginning or the end of the word, beginning with the first or the second from it,
a syllable left alone at the far edge stressed or not, and the main stress the first or the last of them. A second
set of twelve: eight such patterns in made-up words, and Pintupi, Maranungku, Weri and Warao as the handbooks on
stress give them, a word of each kept back: 12 of 12, where 11 was said. Not stated: feet that go by weight, a main
stress placed apart from the feet, stress by the part of a word, and vowels that change with stress.

The shape of a syllable (`nca_phonetics.shapes`, since 0.39.0) is read off a language's words: a run of consonants
may begin a syllable if a word begins with it and end one if a word ends with it; one consonant between two vowels
begins a syllable; a consonant of a run of two at an edge may stand there alone; and where the first and the second
of two consonants at an edge are each a class among the language's consonants, any two of those classes may stand
there (`pr`, `tl`, `kr` let `tr` through). The module gives the shape as a course writes it (`C(C)V(C)`), says what
the pairs are (a plosive and then a liquid), and judges whether a made-up word could be the language's: each run
between its vowels must cut into an end and a beginning. A first set of eight made-up languages gave 2 of 8 where 7
was said: the module went by word edges alone, and three of my keys were at fault. Mended, a second set of eight
gave 7 of 8, as said. A run that only ever stands inside words is still refused.

Words may also be given whole (`radəs` "wheel-of"): the gloss says how many parts a word has, and
`nca_phonetics.parting` finds where they begin. The cuts sought are those under which the words are listed most
briefly, each part once as the way of saying it nearest its other ways and each other way as its change from that
one, so that a sound recurring with a part goes to that part. The count alone cannot tell a consonant that belongs
to five stems from five ways of a suffix, so the likeliest cuttings are each reasoned over as above, and the one
kept is the one whose account states the words most briefly: the sounds of the parts underneath, and for each
rule its places and its strain. The answer says how it cut the words (`found.cut`). The sixty problems above with
their hyphens taken out: 45 right on this version (46 before fewer sounds underneath were preferred), by the
same scoring. Those missed are mostly a stem whose last sound is
dropped or changed in the bare word (`pla`, `plana`), where the short stem and a longer suffix list as briefly,
and three problems where no cutting within reach has an account.

### A cause that a later rule hides

Polish says `ʒwup` "crib" and `ʒwob-i` "cribs": the vowel is raised before a voiced consonant that is itself said
voiceless at the end of the word, so nothing said aloud shows why. A search that weighs rules by what is said beside
them answers with two rules that undo each other (`u` to `o` in some places, `o` to `u` in others). `hidden.mended`
takes such an account, and only where one of the two sounds stands next to a sound that another rule alters: each
part gets the sound it has before another part, and one rule is stated among the sounds underneath, by a class of
the neighbour with the end of the word beyond it where one class alone does not serve. For the class it needs,
a consonant with no air through the nose is called *nonnasal*, a coarse term used last. The answer for Polish is
then "/o/ is [u] before a nonnasal voiced consonant where the sound after ends the word, by the sounds underneath",
with the six devoicings after it, and `vus`, `sul` for the two words it was not shown. This had been said
beforehand, with the other eleven sets unchanged (they are, under two hash seeds); set twelve stands at 7 of 8.
Hungarian, where a stop is voiced before a voiced one and voiceless before a voiceless one, has two such rules that
are both true and is left as it is: there no neighbour is altered. Catalan is still unsolved.

`hidden.inside` builds the like account where no two rules undo each other: where the search has taken a part as
it is said alone, the part as it is before another part, with a rule of the sounds underneath for each change. It
is kept only where every part has one form before other parts, where sounds changed alike are changed in one and
the same place (so that "voiced stops are voiceless at the end" is not said of three stops in three different
surroundings), and where every word comes back; rules alike are then stated of the other sounds of their kind. So
`taː`, `ta-ni`, `soː`, `so-ni` beside `kira` give short vowels underneath that are long at the end of a word of one
open syllable, and `peː` for a word shown only as `pe-ni`; and a last long vowel said short while a last short one
is weakened comes out as two rules read underneath. Said beforehand for those two problems, with the other ten
sets unchanged: sets nine and eleven stand at 12 of 12 and 6 of 8. The first writing, without the two conditions,
lost a problem in each of two other sets.

`hidden.listed` restates a rule whose place the search wrote as a list of single sounds. Where the changed sound
stands beside three or more sounds and the unchanged beside none of them, the place is named by classes instead:
at each step the class that covers most of the sounds still unnamed and holds no neighbour of the unchanged, until
all are covered, and the account is kept only if every word comes back. So `s` said `ʃ` after `i`, `u`, `r` and `k`
but not after `a`, `e`, `n` or `l` is stated "after a rhotic sound, or after a dorsal sound, or after a close
vowel", and stays `s` after an `o` it was never shown. Naming each sound by its own narrowest class instead took
`u` as a back vowel and changed the `s` after `o`; that writing was withdrawn. Said beforehand for this problem:
set eleven stands at 7 of 8, the other eleven sets unchanged under two hash seeds.

## Writing down

`writing.written(waveform)` gives the sounds heard in a stretch of speech, in order, each as a symbol of the alphabet.
A reader passes over the whole stretch both ways, given what the two listeners keep of the sound and the forty bands
beside it, and scores every 20 ms "nothing" and each of 50 terms the alphabet says of sounds (voiced, velar, plosive,
long). A symbol's score is the sum of the scores of its terms, so the symbols chosen among may be any the alphabet
can describe: `written(waveform, symbols)` chooses among those given, such as one language's sounds, whether or not
the reader was fitted on them. What is written is the best choice at each step, equal neighbours run together and
"nothing" left out. The reader was fitted on read speech of eight languages with the sequence of sounds alone as
its guide (no edges), the two listeners left as they are (4.9 hours of fitting on 150 hours of speech).

A short stretch is heard by more of its speaker. The bands are given zero mean and unit spread, by default over the
stretch itself; that suits a sentence, and takes out of a single word part of what the word is (a word of hissing
sounds and a word of open vowels come out alike in their band means). `hearing.level(waveforms)` takes a speaker's
level from several stretches, and `written(waveform, symbols, level)` and `written_knowing(waveform, known, level)`
hear by it. On one-second words of 19 languages the reader was never fitted on (1,227 words that phoneticians
transcribed, each language's own symbols to choose among) the errors fall from 57.4 to 50.2 a hundred sounds, in
every one of the 19, with nothing fitted.

A language one has been taught is written down better. `writing.Known(texts)` takes transcribed texts of a language
and counts each sound after up to seven before it; `written_knowing(waveform, known)` then searches over whole
writings in that language's sounds, a sound counting also for how often the language has it after those written
before it (0.6 of the log of that chance, and 2.5 for every sound written, since the reader alone leaves out far
more sounds than it puts in). The texts teach which sounds, syllables and words the language has; no speech of it is
needed for that, and no table is shipped: whoever has texts gives them. Texts should be in the symbols the speech
is transcribed in: an English `ɹ` given as `r` is scored as a trill and is lost. A sound set apart by spaces is read
as one sound where the alphabet reads it as one, so `ts` between spaces is the affricate.

Measured with `evaluation/write_down.py`, every utterance one request to the kernel from its mp3, on speakers the
reader never heard (60 utterances a language, 13,684 sounds; Italian and Spanish were never fitted at all). Errors
for every hundred sounds of a transcript:

| | Catalan | Belarusian | French | German | English | Italian | Spanish |
|---|---|---|---|---|---|---|---|
| the language's sounds to choose among | 16.3 | 20.3 | 25.8 | 31.7 | 35.7 | 38.4 | 48.8 |
| the language known by its texts | 11.1 | 15.1 | 22.2 | 22.8 | 30.2 | 27.3 | 45.4 |

A request takes 0.07 to 0.10 s. Spanish had 637 texts and is hardly helped by them; the others had 4,700 to
16,300.

### The larger reader

The reader in the distribution is the largest that fits the format's limit for a file there. A reader fitted on more
speech (four recurrent layers 384 wide, 58,000 updates; 25.6 MB) is named in `writing.READER` by its SHA-256 and read
from the agent's files (`nca.agents.blob`) where the agent holds it; where it does not, the reader in the
distribution answers, so nothing else changes. On speaker group 19, mp3 through the kernel, in errors for every
hundred sounds, 16.5 having been said beforehand for the mean with texts:

| | be | ca | de | en | fr | mean |
|---|---|---|---|---|---|---|
| reader in the distribution, the language's symbols | 20.3 | 16.3 | 31.7 | 35.7 | 25.8 | 26.0 |
| larger reader, the language's symbols | 12.6 | 11.0 | 21.0 | 25.7 | 17.7 | 17.6 |
| reader in the distribution, the language's texts | 20.2 | 11.1 | 29.3 | 30.2 | 22.2 | 22.6 |
| larger reader, the language's texts | 9.5 | 7.9 | 16.1 | 21.8 | 15.6 | 14.2 |

A request takes 0.05 s. The group's speakers were in no fitting; the group has been measured on before, so this is a
comparison and not a first look.

## The listener

Two listeners hear forty log-mel bands every 10 ms (25 ms window), normalised over the stretch given, and `listen`
returns what both keep, side by side: each part is brought to unit length and the row is divided by √2, so the cosine
of two rows is the mean of the two listeners' cosines.

- The first sweeps the whole stretch: two convolutions, a two-layer recurrent pass in both directions, and a 64-unit
  layer. It was fitted to name the phone of every frame in 22.8 hours of phone-aligned Common Voice speech in
  Catalan, English, Swahili, Kinyarwanda, Bashkir and French (84 symbols, 6,000 updates, an hour on a laptop). On
  speakers of those languages kept out of the fit it names 75.6% of frames.
- The second looks 180 ms to either side of a frame: five convolutions of five frames, the taps 1, 2, 4, 1 and 1
  frames apart, and a 256-unit layer. It was fitted the same way to 201.5 hours from 3,380 speakers (the same speech
  and 179 hours more in Bashkir, Belarusian, Catalan, German, English, French and Kinyarwanda; 133 symbols, 20,261
  updates, four minutes on one rented graphics card).

The names are not part of this package; only the two layers are. Alone, the second listener tells phones apart
better (0.781, 0.784 and 0.827 on the three tests below, mean of four families, against 0.736, 0.728 and 0.789 for
the first) and the first reads words better; side by side they keep both (0.781, 0.777, 0.830). Five seconds of
sound take 41 ms, 5 ms of it the second listener.

Hear a sound in its context. Every band is normalised over the stretch given to `listen`, so a steady sound heard
alone is the same in every frame and is erased: two made vowels heard alone are told apart at chance, and inside a
short carrier at 0.96. Hear the utterance and cut the stretch from its rows with `between`.

Read by its names in the International Phonetic Alphabet, as each corpus writes them, the first listener's network names 71.5%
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
| voicing | 0.781 | 0.731 | 0.770 |
| place | 0.784 | 0.789 | 0.861 |
| manner | 0.769 | 0.802 | 0.900 |
| vowel quality | 0.791 | 0.786 | 0.788 |
| consonant length | | 0.575 | |
| frequency bands alone, mean of the first four | 0.604 | 0.622 | 0.664 |
| the first listener alone (version 0.6), mean of the first four | 0.736 | 0.728 | 0.789 |

Manner in LibriSpeech reaches 0.90; no other family does. Consonant length is not heard: the Italian score is
hardly better than the frequency bands give (0.558). With X from the speaker who gave A and B the four families
score 0.908, 0.860 and 0.904 in mean (0.84 to 0.94 by family): the change of voice costs 7 to 13 points, and is
what keeps the score under 0.90. The test itself allows the bar: the first listener names 0.83 of the speech
frames of speakers it was fitted on and 0.67 of a stranger's, and among fitted Catalan speakers it tells sounds apart
across two voices at 0.89 to 0.94 in all four families by its naming chances (0.86 in mean among Catalan speakers
kept out of the fit). In 20-second fits of a listener, leaving a language out costs its speakers a further 3.5 to
5.6 points, and fitting on seven other languages in place of four does not buy that back.

**Telling apart when the speakers may be asked again.** The same question as one request for `phonetics.told-apart`,
with an expert installed beside the package that answers `phonetics.say-again` from the two speakers' other tokens
of the same sound before the same following phone (`evaluation/tell_apart.py`). Trials are drawn where both
speakers have five such tokens; every stretch asked for counts as one unit of the speakers' effort. Voicing, place,
manner, vowel quality, and their mean:

| Speech | one stretch of each | asking, at the default charge | further stretches a trial | all five of each (12 further) |
|---|---|---|---:|---|
| Catalan, speakers kept out of the listeners' fit | 0.887 | 0.946 (0.944 0.941 0.972 0.928) | 1.25 | 0.962 (0.959 0.946 0.992 0.953) |
| English, speakers kept out of the listeners' fit | 0.801 | 0.904 (0.852 0.955 0.957 0.853) | 1.85 | 0.949 (0.919 0.989 0.983 0.903) |
| Spanish | 0.809 | 0.903 (0.865 0.926 0.921 0.899) | 2.19 | 0.936 (0.903 0.943 0.953 0.946) |
| Italian | 0.823 | 0.912 (0.910 0.938 0.910 0.890) | 2.03 | 0.948 (0.956 0.966 0.948 0.922) |
| English (LibriSpeech dev-clean) | 0.852 | 0.930 (0.912 0.969 0.975 0.862) | 1.85 | 0.956 (0.945 0.986 0.987 0.904) |

These are counts over 5,520 to 16,200 trials from stored frames. The first two rows are the speakers the
temperatures and the record of askings were fitted on; the other three never were. The default charge is 0.02: a
question costs a fiftieth of what a right answer is worth. Asking gains 6 to 10 points for 1.3 to 2.2 stretches,
and a third to a half of the trials ask nothing.

**What the charge does.** The request states it, and nothing else changes. On the same counts, further stretches a
trial and the share right at three charges, and how far the chance stated is from the share right at the default
(the gaps of ten bands of stated chance, weighted by their trials; the mean stated less the share right):

| Speech | charge 0.005 | charge 0.02 | charge 0.08 | stated chance at 0.02 |
|---|---|---|---|---|
| Spanish | 3.41, 0.908 | 2.19, 0.903 | 0.83, 0.875 | 1.8 points (−1.0) |
| Italian | 3.20, 0.922 | 2.03, 0.912 | 0.74, 0.883 | 1.0 (−0.9) |
| LibriSpeech | 3.05, 0.935 | 1.85, 0.930 | 0.64, 0.902 | 1.9 (−1.8) |
| Catalan, speakers set aside | 1.93, 0.943 | 1.12, 0.938 | 0.34, 0.916 | 0.7 (+0.6) |
| English, speakers set aside | 2.99, 0.910 | 1.85, 0.903 | 0.56, 0.866 | 1.2 (+0.9) |
| French, speakers set aside | 2.27, 0.956 | 1.31, 0.951 | 0.36, 0.928 | 1.2 (−1.2) |
| Belarusian, speakers set aside | 2.17, 0.962 | 1.21, 0.957 | 0.36, 0.933 | 2.4 (−2.4) |
| German, speakers set aside | 2.99, 0.891 | 1.83, 0.881 | 0.56, 0.848 | 2.4 (+2.3) |

The last five rows are speakers set aside before the listeners were fitted, heard with the two listeners refitted
without them (240 s each; the shipped weights had heard them) and with temperatures and a record fitted for those
listeners on the same Catalan and English trials. A dearer question is asked less and the answers are right less
often, in every corpus and at every one of nine charges from 0 to 0.15; a question not asked costs 1.3 to 1.8
points. With one stretch of each and no leave to ask, the stated chance is within 3 points of the share right in
seven of the eight and 3.3 under it in Belarusian. What the record promises a trial is worth at its first place is
within 2 points of what is paid in Spanish, Italian, LibriSpeech and Catalan, and off by up to 3.5 in German: the
chance does not read which sounds are being told apart, and German voicing is right 0.76 of the time however sure
the lead looks. Fitting the temperatures on five languages' kept-out speakers in place of two did not mend that
(German went to 3.3 points at the default charge) and is not shipped.

**Against the rule this replaces.** Version 0.11 asked while 1 / (1 + exp(−(2.0 n + 2.4) · lead)) was under 0.9, the
fresh sound first and then one of each kind. At as many questions as that rule asked, the frame is right −0.03 to
+0.57 points as often in the eight corpora above (mean +0.31), and it reaches that rule's score with 12% to 25%
fewer questions in seven of them (French needs 5% more).

Answered from sound through the kernel in a fresh process, on the trials version 0.11 had answered the same way
(242 to 800 a corpus, 3,105 in all): at as many questions the frame is right 0.9087 of the time where that rule was
right 0.9059, corpus by corpus between 1.0 point under and 1.5 over, which is two to five trials; at its default
charge it is right 0.9042 for 1.78 further stretches where the rule asked 2.06. With one stretch of each the two
versions give the same answers. So few trials do not decide the stated chance: over ten bands it reads 1.6 to 5.2
points where chance alone gives 1.7 to 2.6 on as many trials, which `evaluation/tell_apart.py` prints beside it.

**One asker over the speakers and a person.** The frame that decides inside `tell` also decides for a host that
holds the inquiry itself and may ask more than this package serves (`evaluation/ask_around.py`): a stretch said
again, at 0.02, or a person who says which kind it is and is right 0.98 of the time, at 0.15, each a request to the
kernel served by its own expert. The chance is this package's reading, joined with the person's verdict once given;
the record of what each asking is worth is begun empty and learned from the askings the frame itself makes, with
nobody saying what was right. On 6,800 stored trials of the choosing groups of Catalan and English the one asker is
paid 0.9171 (right 0.956 of the time for 1.39 stretches and 0.10 questions to the person a trial), where an asker
left only the speakers is paid 0.9090, one left only the person 0.9087, and one that may not ask 0.8554; paid is a
right answer less the charge of each asking. With the person three times as dear the person is asked 0.003 times a
trial. From sound through the kernel on reserved speakers the one asker is paid 0.9175 in Catalan (345 trials;
0.9085 and 0.9075 for the two single askers) and 0.8934 in English (319 trials; 0.8614 and 0.8882).

**How sure to be, learned where the teller is used.** The stated chance was fitted on two languages and is off in
others by an amount no single request shows (Belarusian is 3 points too modest with one stretch, German 3 too
sure). A run of requests shows it with nobody saying what was right: a right chance of the answer held does not
move in the mean when a further stretch is heard, a too modest one rises and a too sure one falls. `Tell` handed
the kernel's `Sureness` (`Tell(Sureness(SHRINK))`) follows that chance over the askings its own requests make and
reads its chances through the power, nearest one, that those askings do not contradict by two standard errors; the
installed teller is as it was. On stored trials, each corpus run through in order and its second half scored, the
gap between stated chance and share right (ten bands, one stretch of each) goes from 3.64 points to 1.31 in
Belarusian, 2.13 to 0.58 in French, 2.24 to 0.64 in LibriSpeech and 2.20 to 1.88 in Spanish, stays as it was in
Italian, Catalan and English (1.51, 0.46, 1.36), and is 3.02 against 3.08 in German, whose drift is too slight to
clear two standard errors before the end of its 9,000 trials. What is paid is within 0.05 points everywhere and
0.3 higher in Belarusian for a quarter fewer stretches asked. It needs askings: a setting whose chance is 3 points
off is mended from some 800 askings on, one that is 1 point off after thousands, and until then nothing changes.
From sound, as kernel requests, that is what the plans show: over 800 trials of the reserved speakers German's
power stays one for its 1,405 askings and Belarusian's leaves one only at about 1,000, so both are answered as by
the installed teller to the digit; over LibriSpeech's 318 trials, 3 points too modest with one stretch, the power
is 0.86 after 588 askings, the same answers are right, and the gap with one stretch goes from 2.97 to 2.64. The
size of the mending is established on stored trials only. `SHRINK` (0.75) was chosen on the speakers kept for
choosing in five languages.

Those figures are of corpora seen before `SHRINK` was chosen. The clean scoring is of a speaker group set aside
beforehand and scored once (27 November), heard by listeners fitted without it: the power lies on the right side
of one in all five languages; the gap with one stretch goes from 2.97 points to 1.67 in English (too sure) and
from 2.07 to 0.72 in French (too modest), stays under 1 point in Catalan and Belarusian (0.66 to 0.79, 0.99 to
0.70) and is 2.84 against 3.24 in German, whose final answers stay 5.2 points too sure. No gap is worse by more
than 0.3 points. What is paid is level or higher in four languages and 0.19 points lower in German, which asks
more once it knows it is too sure and gains nothing by it, its record promising 7 points more than is paid.

**Whom to trust, with nothing practised.** `evaluation/whom_to_trust.py` is the one asker with no practice trials:
the inquiry says what the teller and the person said, and the kernel's `Trust` (`nca.asking`, §76.17) makes the
chances from it, the teller at a weight that begins at nought, taught only by the person's answers on the trials
where the frame itself asked for one. On the same 6,800 stored trials it is paid 0.9091 after 1,000 trials and 590
answers of the person and 0.9163 after 6,800 trials and 1,681 answers (the teller's weight 0.91), against 0.9171
for the asker whose person was weighed on 6,800 practice trials with names; a decision takes 0.15 ms.

**A person asked only so often, and what the record promises.** `evaluation/what_is_promised.py` adds, each from
the kernel: a limit of 5 answers of the person a hundred trials, kept by a price on that asking (§76.18); the
teller as a source apart in three bands of its own chance; `Sureness` beside the names; and each trial's promise,
what the record says following the rule will be paid, given less the mean by which promises have stood above what
their last places then held (`Promise`, §76.19). Learned on one half of a language's stored trials with nothing
practised and scored on the other, at three charges for a stretch, the promise is within 2 points of what is paid
in 14 of 15 cells of five languages on the speakers kept for choosing (12 for the installed teller with its shipped
record) and in 10 of 15 on speaker group 18 (9), where the largest miss goes from 7.2 points to 3.1 and what is
paid is higher than the installed teller's in 12 cells, by 1.2 points in German. It is not within 2 points
everywhere. What is left of each miss is how far the final chances are from the share right, and the few hundred
names a language allows place that to about 2.5 points; and once the record is frozen the price no longer moves,
so the person was asked up to 8.9 times a hundred trials in four cells. Group 18 had been looked at before this
was built, and no speaker group set aside was scored for it. A decision takes 0.2 ms (1.9 at the 95th
percentile) and the process 320 MB.

What asking does not buy: with A, B and X all from one speaker and five stretches of each, compared by the heard
rows, Catalan s/z (0.83), o/u (0.87) and m/n (0.87) and English t/d (0.87) stay under 0.90 while every other pair is
at 0.95 or above, so in those places the speakers do not keep apart what the corpus writes apart. Across two voices
English a/o loses 13 points and s/z 8 at five stretches of each: accents place those sounds differently.

Naming a marked stretch within its utterance takes 26 to 32 ms in the median (39 to 53 ms at the 95th percentile).
A request with one stretch of each takes 0.9 ms in the median (1.2 ms at the 95th percentile); the thinking frame,
the calibrated reading and the worth of asking are 0.04 to 0.07 ms of that and 6 MB of memory, measured against
version 0.11 on identical requests, and the rest is warping the stretches onto each other. With asking at the
default charge a request takes 47 ms in the median and 203 ms at the 95th percentile (Spanish, alone in a fresh
process), nearly all of it naming the stretches asked for. Peak memory is 354 MB with a working memory for each
trial; one working memory kept over hundreds of trials holds every waveform it was given and grows by about 2 MB a
trial.

**The same across 95 languages, and what is not heard.** Word recordings of the UCLA Phonetics Lab Archive with
phone intervals cut by hand (VoxAngeles), none of them in the fit. A and B are two sounds from one language, X is one
of them from another language; neighbouring sounds are free. Mean over base sounds, 1,000 triplets a direction:

| Family | this listener | frequency bands | duration alone |
|---|---:|---:|---:|
| voicing | 0.792 | 0.683 | 0.528 |
| place | 0.749 | 0.539 | 0.516 |
| manner | 0.839 | 0.677 | 0.520 |
| vowel quality | 0.743 | 0.579 | 0.511 |
| vowel length (a, aː) | 0.509 | 0.472 | 0.586 |
| consonant length (t, tː) | 0.503 | 0.480 | 0.698 |
| aspiration (t, tʰ) | 0.567 | 0.493 | 0.490 |
| nasality (a, ã) | 0.549 | 0.507 | 0.504 |
| ejectives (k, kʼ; four base sounds, two or three languages each) | 0.573 | 0.482 | 0.524 |
| implosives (b, ɓ) | 0.506 | 0.506 | 0.475 |

The listener tells which phone it is in languages it never met, and little that its source languages do not write
as a different phone: length and implosives are at chance, aspiration, nasality and ejectives a few points above it.

**Tone.** Mandarin syllables read alone by six voices (Tone Perfect), four tones. A and B are one syllable in two
tones from one voice, X the same syllable in one of them from another voice; tone pairs with at least 100 triplets:

| Compared by | mean | tone 1 / 3 | 1 / 4 | 2 / 4 |
|---|---:|---:|---:|---:|
| the heard frames | 0.711 | 0.586 | 0.692 | 0.854 |
| frequency bands | 0.752 | 0.906 | 0.622 | 0.729 |
| melody (`sung`) | 0.810 | 0.609 | 0.866 | 0.955 |
| all three, each saying how much nearer X is, added | 0.881 | 0.773 | 0.899 | 0.972 |

Melody fails where the low tone goes creaky and the pitch is lost; the spectrum hears the creak. Taught as a
convention through `Reader`, fourteen sets of four syllables crossing a consonant with a tone (cai1, sai1, cai4,
sai4), three voices teaching one example a syllable each and the other voices probed:

| Reader given | the consonant decides | the tone decides | sets at 0.80 under both |
|---|---:|---:|---:|
| heard frames only | 0.937 | 0.830 | 7 of 14 |
| heard frames and melody | 0.937 | 0.930 | 12 of 14 |

From 32 labelled clips (24 seconds) of three voices, the same reader names the IPA tone letter of the other three
voices' syllables at 0.919 with melody (˥ 0.999, ˧˥ 0.942, ˨˩˦ 0.798, ˥˩ 0.939) and at 0.469 from the frames alone.

**Stress.** English two-syllable words cut from LibriSpeech, stressed on the first or the second syllable; sixteen
words of each pattern from 40 speakers are pointed at and 226 words from 33 other speakers are read, twenty draws.
The reader given frames only is right in 0.677, with pitch 0.677, with pitch and loudness 0.697. Where a whole
word is loud or high says little about which of its syllables is stressed; stress is not mastered.

**Intonation.** Catalan sentences ending in a question mark against statements, 309 of each from 237 speakers, the
last second of each; sixteen of each kind pointed at, other speakers' sentences read, eight draws. The reader is
right in 0.499 from frames and 0.558 with melody; one number alone, the pitch of the last 100 ms against the 300 ms
before, in 0.675. The melody carries the difference and the reader does not yet look at the end; intonation is not mastered.

**One property at a time.** Twelve made voices (a harmonic source through formants, differing in pitch, tract
length, tilt and rate), each token in a carrier said by its own voice; A and B from one voice, X from another:

| Contrast made | heard frames | frequency bands | the measurement meant for it |
|---|---:|---:|---|
| vowel quality (five formant patterns) | 0.963 | 0.953 | |
| voicing (a hiss with or without a voice bar) | 0.940 | 1.000 | |
| place (a hiss at 3 or 5.5 kHz) | 1.000 | 1.000 | |
| manner (a stop against a fricative) | 1.000 | 1.000 | |
| aspiration (20 or 80 ms of breath) | 0.980 | 0.833 | |
| length (80 or 160 ms) | 0.932 | 0.343 | duration 0.990 |
| pitch direction (a third of an octave) | 0.588 | 0.748 | pitch 0.992 |
| stress (6 dB on the first or second vowel) | 0.847 | 0.942 | loudness 1.000 |

Made voices differ in ways a spectrum can undo, so the bands do as well here; on natural speech they do not.

**Learning words of an unheard language from fewer examples.** Eight Welsh and eight Ukrainian words; a teacher
points at the meaning of one spoken example at a time; after every eighth example the learner answers two blocks of
160 clips from people it has not been taught by, and has learned the words when both blocks reach 85%. The control
pools six other ways of hearing the same clips and was the strongest reader available. Mean examples needed over
sixteen teaching orders:

| Reader | Welsh | Ukrainian |
|---|---:|---:|
| control | 26.0 | 13.5 |
| this listener alone | 21.0 | 10.0 |
| control with this listener added | 15.5 | 9.0 |
| the first listener alone (version 0.6) | 37.5 | 16.0 |
| control with the first listener added (version 0.6) | 17.0 | 8.5 |

Adding the listener saves 40% of the examples in Welsh and 33% in Ukrainian, and alone it now needs fewer examples
than the control, which the first listener did not.

A learner that also hears the rest of the teaching clips with no meaning given, reads each with what it knows so
far and takes its own readings as if they had been pointed at, needs fewer pointed-at examples still, at no more
of the teacher's effort:

| Reader | Welsh: pointing only | also hearing the rest | Ukrainian: pointing only | also hearing the rest |
|---|---:|---:|---:|---:|
| control | 26.0 | 18.5 | 13.5 | 10.0 |
| control with this listener added | 15.5 | 12.0 | 9.0 | 8.0 |

In Ukrainian every one of the sixteen orders is then learned from one example a word, the smallest count tried, and
in Welsh ten of sixteen. Against the control given the same hearing the listener saves 35% in Welsh and 20% in
Ukrainian, where the count can fall no further; against the control as it was, 54% and 41%. The learner's own
readings of the unexplained clips are right in 0.92 and 0.99. Each arrangement was answered once on these two vocabularies,
after it had been chosen on three other vocabularies. The cuts between words come
from the corpus, and in Ukrainian most teaching orders already end at one example a word, the smallest count tried.

Heard through the kernel in a fresh process, a clip of about 0.4 s takes 6 ms (9 ms at the 95th percentile) and a
whole utterance 0.009 s a second of speech, and two fresh processes return identical frames. The word test peaks at
520 to 680 MB with the core loaded (372 MB when rows were 64 numbers wide): it keeps every clip's rows, and they
are five times as wide.

**Following the convention that was taught.** Four syllables cross two distinctions, such as pa, ba, ta, da. The
same recordings are taught twice: once with the first distinction deciding what is pointed at, once with the second.
Spanish and Italian syllables cut from running speech by the corpus alignment; eight examples a syllable from one
half of the speakers, probes from the other half. Share of probes read as the taught convention requires, first
convention / second convention:

| Distinctions crossed | Spanish | Italian |
|---|---|---|
| voicing, place | 0.869 / 0.949 | 0.898 / 0.987 |
| voicing, vowel | 0.875 / 0.996 | 0.921 / 0.989 |
| place, vowel | 0.892 / 0.911 | 0.938 / 0.917 |
| manner (t, s), vowel | 0.965 / 0.936 | 0.975 / 0.893 |
| manner (n, l), vowel | 0.859 / 0.919 | 0.920 / 0.926 |
| vowel height, backness | 0.882 / 0.942 | 0.896 / 0.969 |

Averaged over the sets and both conventions, one example a syllable gives 0.824 in Spanish and 0.834 in Italian,
two 0.873 and 0.887, four 0.900 and 0.916; ten of the twelve sets reach 0.80 under both conventions with one or two
examples a syllable. On raw frequency bands no set reaches 0.80 under both conventions. Consonant length fails here too: where ta
against tːa decides, Italian probes are read 0.62 right by the aligned comparison, and 0.72 once the reader may also
go by how long each stretch lasted (below; both measured with the first listener's rows, and 0.70 for the second
figure with both listeners').

**A distinction made by hand.** Italian pa and ba, each rendered as recorded and slowed to 0.6 of its speed with
pitch kept, so that length differs and nothing else does. Eight examples of each of the four kinds, probes from
other speakers. Where p or b decides the meaning, 0.829 right. Where length decides, 0.546 by the aligned comparison,
which stretches time and so removes what differs, and 0.775 with the duration reader: `Reader.read` compares the
lengths of two stretches beside their aligned sound, and answers by length when length accounts for what was pointed
at with at least two fewer mistakes. It compares lengths as heard, not against the speaker's own rate, which is why
it stops at 0.775.

Hearing a difference better makes its use quicker to learn. Eight ways of hearing the same Spanish, from raw
bands to four fitted listeners, ranked by how well they tell two phones apart across speakers (0.604 to 0.768),
follow a taught convention in the same order: rank correlation 1.000 at one example a syllable and 0.857 at four,
with a point of telling apart worth about 1.1 points of convention followed. The two listeners shipped here continue
the line: 0.781 at telling apart, 0.824 of probes read as taught from one example a syllable, where the first
listener alone gave 0.736 and 0.783. They reach 0.80 under both conventions in all six Spanish sets with one to four
examples a syllable; the bands in none.

**Finding a taught syllable in a sentence.** Eight examples of a syllable from teaching speakers; a whole Italian
sentence from another speaker is searched for it. The find is right when its middle lies inside an occurrence the
corpus alignment marks. Six sets of four syllables, 240 searches each: 71.7% found (65.4 to 76.7% by set), against
18.0% on raw frequency bands and 4.0% for a cut placed at random. In right finds the start is 10 to 20 ms and the
end 15 to 35 ms from the mark (medians), and the stated spreads hold the marked start in 77 to 90% and the end in 62
to 81% of them. Naming the marked stretch among the set's four syllables is right in 85.0%.

**Answering, hearing again, asking.** `Reader.read` marks a reading open when a reader of the early half and a
reader of the late half of the alignments both fit what was taught and choose differently. `phonetics/act` asks what
an utterance means when its reading is open and enough utterances are still to come, asks for another hearing when
the margin is one at which a hearing has gained more than it costs, and otherwise answers. Italian, streams of forty
fresh syllables, every hearing, reading and step a request to the kernel, a hearing costing 0.03 of a right answer
and a question 0.15:

| Teaching | answer at once | always hear three speakers | `phonetics/act` |
|---|---:|---:|---:|
| all four syllables pointed at: share right | 0.935 | 0.984 | 0.980, with 0.3 further hearings an utterance |
| the same, net of costs | 0.935 | 0.924 | 0.918 |
| two opposite syllables pointed at, the other two later in the stream (consonant by vowel) | 0.500 | 0.500 | 0.894, with 5 questions a stream |
| the same streams whole, net of costs | 0.742 | 0.690 | 0.780 |

Hearing again cannot settle which distinction the teacher means; a question can, and the answer decides how later
utterances are read. Limits: when all four syllables were taught, answering at once is now the best net of costs:
the reader still marks one reading in twenty open and `phonetics/act` asks 1.8 needless questions a stream, which
costs more than its further hearings gain. An open convention is noticed on about half of the fresh syllables when a
consonant and a vowel distinction are crossed, and not when both sit in the consonant or both in the vowel, where
asking costs more than it gains (0.679 against 0.742 net). The gains `phonetics/act` weighs were measured on Spanish
with these rows.

**From a spoken word to another expert's act.** Four words of an unheard language are taught as the four headings
the orientation expert of the grid-navigation package takes (`relay.orient`: a panel seen and a heading to a
stride). For every clip of those words from people the teaching never used, one request gives the waveform, the
taught reader, the four headings and a panel, and wants a stride. From the manifests alone the kernel plans
`phonetics/listen`, `phonetics/understand`, `phonetics/meant`, `relay.orient`; both packages are installed from
wheels in a fresh process and the script imports neither expert. Share of requests whose stride is the one the
orientation expert gives for the true heading (chance 0.25; 320 clips, four teaching orders):

| Pointed-at examples a word | Welsh | Ukrainian |
|---|---:|---:|
| 1 | 0.898 | 0.930 |
| 1, also overhearing fifteen unexplained clips a word | 0.922 | 0.963 |
| 2 | 0.920 | 0.968 |
| 2, also overhearing | 0.925 | 0.972 |
| 4 | 0.966 | 0.973 |
| 8 | 0.978 | 0.986 |

A request takes 8 to 13 ms (21 ms at the 95th percentile), 17 ms with overhearing. Taught again from the same audio with the headings of two
words exchanged, every one of 1,254 fresh utterances that had been acted on rightly gives the other stride: what
the teacher pointed at decides the act. The vocabularies are the third ones of the word test above.

## What it covers

| Family | Natural recordings | Standing |
|---|---|---|
| voicing, place, manner, vowel quality | Spanish, Italian, English: told apart across speakers; taught conventions followed | 0.73 to 0.90 across speakers, eleven of twelve under the 0.90 aimed at (eight of twelve at it when two to three further stretches are asked for, all twelve with five of each); conventions 0.86 to 1.00 |
| the same four across languages | 95 languages, hand-cut | 0.74 to 0.84 with X from another language |
| consonant length | Italian; 95 languages | not told apart (0.58; 0.50 across languages); followed as a convention 0.70 |
| vowel length, nasality, aspiration | 95 languages | not told apart (0.51, 0.55, 0.57) |
| ejectives, implosives | a few languages of the 95 | not told apart (0.57, 0.51), on few tokens |
| pitch and tone | Mandarin, six voices, syllables read alone | 0.81 by melody, 0.88 with the spectrum; as a convention 0.93 |
| stress | English, 73 speakers | 0.70 as a convention over different words (chance 0.50) |
| clicks, ejectives in running speech | Nǁng and Sanzhi Dargwa narratives, five or six speakers each | not told apart (0.56 to 0.72; frequency bands 0.51 to 0.70) |
| intonation | Catalan questions and statements, 237 speakers | 0.56 as a convention, 0.68 by the final rise alone |

On made voices with one property changed every contrast above is told apart at 0.90 or better by the measurement
meant for it; natural speech is the harder and separate column. Tone in running speech is untested.

## Reproducing

`evaluation/tell_apart.py plan.json audio-folder [seconds] [charges] [kept.npz]` answers the asking trials through the
installed package, at each charge given; with `kept.npz` by a teller that learns how sure to be, the chances it has
followed read from and written to that file. `telling.fit` makes what `telling.npz` holds from trials in which every stretch was heard.
`evaluation/ask_around.py learn record.npz collection.npz...` learns the record of askings for the speakers and a person on
such trials and scores it, and `evaluation/ask_around.py run record.npz plan.json audio-folder [seconds]` answers a plan
from sound with it. `evaluation/whom_to_trust.py collection.npz...` is that asker with no practice trials, and
`evaluation/what_is_promised.py collection.npz...` scores what its record promises on one corpus's stored trials.
`evaluation/teach_words.py folder deployment` runs the word test through the installed package and prints the
counts, a digest of the frames heard, the time a clip takes and the memory used. `evaluation/act_on_utterances.py
folder hear` and then `folder act` run the streams of syllables, and `evaluation/act_through_another_expert.py folder
deployment` the requests that end in the grid-navigation package's expert, which must be installed beside this one.
Each docstring names the files it reads. All need
`ffmpeg` to decode audio.
