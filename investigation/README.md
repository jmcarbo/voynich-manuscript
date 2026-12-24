# How was the Voynich manuscript written, and does it mean anything?

Three rounds of expert tests, each followed by three adversarial reviews. December 2026.

## The answer

**How it was written: fairly clear.** One practised procedure, applied line by line, on folded sheets
that were apparently worked one at a time. The procedure governs how words begin and end, how a word
follows its neighbour, and how each line starts. It is neither ordinary prose nor casual gibberish.

**Whether it means anything: not settled, and probably not settleable from the text alone.** We found
no positive sign of a message. Most of the simple ciphers we could test are ruled out, mainly for the
pages in the dialect called Currier B, and for messages carried by nearly every word under one key. Some laborious
or thinner ones are not, and with today's models no statistic can tell those from no message at all.

The last three reviewers put the odds at about two in three that there is no message:

| Outcome | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| A message that could still be recovered | 12–20% | 11–12% | 10–13% |
| A message that is lost or beyond recovery | 20–25% | 19–30% | 21–25% |
| No message | 55–68% | 58–70% | 62–66% |

These are judgements, not measurements. The case against a message is that there is no positive sign of
one, that every surviving cipher is laborious or lossy and must add the writing habits on top, and that
a century of attempts has produced no confirmed reading. One reviewer set against this the cost of
making such a book. All reviewers were AI agents built on the same model, so their agreement is weaker
evidence than three people agreeing.

## How it was written

ZL and IT are two separate transcriptions of the same pages. Agreement between them guards against
reading errors; it is not a second experiment. Counts below are from ZL unless stated.

| Finding | Evidence | Confidence |
|---|---|---|
| The skins date from about 1404–1438 | Four radiocarbon samples agree. They date the skin, not the ink | High |
| Drawing outlines came first; the text was fitted round them with few corrections | Expert descriptions, plus 17 page images viewed by one untrained viewer | Medium to high |
| The folded sheet was the unit of work | In the first hand's plant pages, two separated leaves of one sheet share word preferences (0.31; IT 0.30) far more than neighbouring leaves of different sheets (0.05; IT 0.12). Ink density matches across the sheet too. The effect is weaker elsewhere | High |
| **Rule 1:** the last sign of a word shapes the first sign of the next, typically *y* then *qo* | Reported by several groups; stops at line breaks and is weaker across drawings | High |
| **Rule 2:** a word starting *sh* tends to be followed by one starting *q* | 896 cases, twice the 448 that word frequencies predict and still about 1.3–1.6 times what the other known habits allow. The reverse order is not raised (485 against 461). On the same page, with the rest of the word identical, the odds are 2.1–2.2 times those after *ch* | High |
| Rule 2 shows no sign of crossing a line break | Across breaks: 17 cases against 19 expected. A weak carry-over cannot be excluded | Medium to high |
| Some neighbours are avoided | *sh* then *ch*, *sh* then *l*, and *q* then a tall sign occur at about 0.55–0.7 of the expected rate | High |
| A line avoids starting like the line above | 227 matches against 429 expected (ratio 0.53). In 23 ordinary texts laid out the same way the ratio is 0.73–1.24. [Kummervold](https://arxiv.org/abs/2612.17262) reports the same for lines starting *qo* | High |
| Words are almost never split over a line end | At most about 1.5% of line breaks | High |
| Writers were not copying, exactly or nearly, the word directly above | At most about 2% of words. Copying from elsewhere on the page is not limited by this | High |
| It is not untrained improvisation | Four of five chosen habits appear together in 0–2 of 37 volunteers' invented texts, against 30 of 35 manuscript samples. The habits were picked because the manuscript has them, and the volunteers wrote short texts in Latin letters | Medium to high |
| Several people wrote it | Expert judgement ([Davis](https://muse.jhu.edu/article/754633) proposes five hands). Others, including Timm, argue for one. We found no published blind test | Medium |

A plausible picture: a writer takes a folded sheet that already has its drawings and fills each line as
a unit. Each word is chosen to suit the ending and beginning of the one before, the edge of the line
and the words used recently. Habits then shift a little from sheet to sheet. No program we tested,
with or without a message, reproduces all of this at once.

## Does it carry a message?

### Ruled out, within the limits stated

| Idea | Why it fails |
|---|---|
| One sign per letter of a European language | The next sign is too predictable: 2.1–2.5 bits, against 2.9–3.4 in the European texts tested |
| Letters sorted into a fixed order within each word | Patterns that sorting would forbid occur in 17% of words |
| Readable prose about the plant on each page | On the first hand's plant pages, 5–8 of 95 have a repeated word of their own, no more than chance. Readable one-plant-per-page texts typically give 26–43. One transcription shows a small excess of rare words, so up to half or two thirds of such wording could still be there. Verse is only partly excluded |
| Readable prose recipes, one per starred paragraph | The paragraphs have no detectable vocabulary of their own |
| A code book with one code word for every word | Word pairs recur far too rarely, even allowing several codes for common words |
| Letter pairs coded as whole words, in every word | Rejected in both directions of a fit-on-half, test-on-half contest |
| Letter pairs spelled out by the first and last signs of every word, without merging letters | Rejected in the same contest |
| One letter per word, set by the first and last signs (alone or with a tall sign), or by the last sign and the word's length | A codebreaking attack detected every large test cipher that had few errors, and read 88–99% of letters when only the first and last signs were used. It found nothing here |
| One letter per word, set by differences of sign sums, with a single code per letter | An attack detected every large test cipher and recovered the exact key in one. It found nothing here |
| The [Naibbe cipher](https://doi.org/10.1080/01611194.2025.2566408) as published | Fails at least five measured habits. Press reports quote its author saying it was almost certainly not the method |
| A cipher whose word-to-word links run straight across line ends | Rules 1 and 2 do not carry on at full strength across line breaks |

The code book, letter pair and contest results cover the 18,900 words of Currier B we tested, about
half the running text. The attacks also ran on the first hand's plant pages, the first of them there only
in its first-and-last-sign form and in Latin. Both assume one fixed key and a message letter in at least
about 80% of words; the first also assumes Latin, Italian or German.

### Not ruled out

- **One letter per word with many alternative codes.** We built one: add up numbers assigned to a
  word's signs, and let the difference between neighbouring words give the letter. It decodes perfectly
  with its key, could hold about 19,000 letters in Currier B, and did as well in the contest as text
  with no message. Our attacks cannot see it. It is costly: a sum for every word, hundreds of
  possible words per letter, and no precedent we know of before about 1467. Two simpler relatives, plain sign sums
  and a table assigning whole words to letters, were never attacked.
- **A message in only about half the words.** At that rate code books and most letter ciphers fit.
- **A thin message in the first and last signs.** If only 15–30% of words count (15% for English), such
  a cipher usually passes our two-sided tests. A program that has the key and knows which words count
  recovers 80–87% of its words in Latin, Italian or English. One reviewer showed this; the other two
  still judged such messages lossy.
- **A lossy shorthand.** A program with the key recovers at most about 40–75% of the words from the
  denser versions that fit. Whether a person could read them is untested.
- **Letter ciphers whose key changes by sheet**, scrambled letter order, or a wordier cipher with the
  habits added.
- **Text unrelated to the pictures.** The page-topic tests say nothing about it.

### Why the text alone probably cannot decide

If the habits were known exactly, a hidden message of the first kind would stand out by about 7–8
standard deviations. But every model we built, with or without a message, misses the manuscript by more
than 30. The error in modelling the habits swamps the signal. For the same reason, "passing the contest"
means only passing within a wide margin of error.

An independent study reached a compatible result by another route. [Zhang and
Sheng](https://arxiv.org/abs/2610.34499) find that copying without a message predicts held-out
statistics better than any one-key cipher, but that two-key ciphers, or ciphers that encode only word
classes, do equally well. They also find that recurring word pairs, present in all 28 texts in 16
languages they tested, appear in the manuscript at only half the strength of the weakest. Word codes
fall that low only with heavy miscopying or a source such as abbreviated Latin.

## Popular arguments that do not hold up

- **"Topic words prove meaning"** ([Montemurro and Zanette](https://doi.org/10.1371/journal.pone.0066344)).
  Message-free copying scores as high as real languages, and a genuinely enciphered Latin text scores zero.
- **"Similar words nearby prove copying"** ([Timm and Schinner](https://doi.org/10.1080/01611194.2019.1596999)).
  Most ordinary texts show the same closeness at a distance of a line or more. Immediate neighbours are
  more alike than in any language we tested, but a cipher with copying habits can do that too.
- **"It looks like gibberish"** ([Gaskell and Bowern](https://ceur-ws.org/Vol-3313/paper4.pdf), who say they
  do not attempt to prove this). Our simplified rebuild of their method says the same of an enciphered
  Latin text.
- **"The ring on f57v is the key."** It is one 17-sign sequence written four times. It lacks eight of the
  commonest signs in the text, and uses some that the text almost never does.
- **"The notes show someone could read it."** The note on f116v contains two Voynich words, but nothing
  pairs them with a translation. It shows writing, not reading.
- **Announced decipherments.** None we found has independent confirmation.

## What went wrong along the way

- One round 2 script swapped two axes and printed Rule 2 backwards. All three reviewers caught it, and
  separate code confirmed the correct direction. The script is fixed; `rounds/round2.json` keeps the
  original wording.
- Round 2 seemed to exclude a message in half the words of Currier B. That disappeared once
  every model had Rule 2, an adjustable line-edge habit and the same freedom to choose words.
- Round 3 claimed that no edge cipher readable at 80% fits, and that one mid-sized edge cipher was firmly
  excluded. One reviewer overturned both by fitting the models more fairly. The other two did not run
  that check and kept the original claims, so both are treated as open here.
- A fact-check of this report's first draft found six statements that went beyond the record. They are
  corrected.
- A test of where the pen was refilled failed its own check and was dropped.

## Why we stopped

Conclusions on meaning have not changed since round 1. Some bounds became sharper and others were
withdrawn. All three final reviewers advised stopping. They expected the tests they could still name to
move the odds by at most five points and to change no conclusion. The largest is a single message-free model with every measured
habit. That is a modelling project, not another round.

What could change the answer:

1. **Outside evidence:** a key, a parallel text, or a reader's note.
2. **A writing experiment:** about ten people writing 5,000 or more words each over weeks, half of them
   enciphering a real text, then scored blind.

Ink analysis sheet by sheet, with the library's instruments, would test how it was written but not what
it means.

## Limits

- Experts and reviewers were AI agents. They read each other's code and re-ran many scripts, but share
  blind spots.
- Section, writer and dialect are tangled together in the book, so some contrasts cannot be separated.
- Exclusions hold for the cipher families we modelled, mostly in Currier B. The contest says nothing
  about the first hand's plant pages, mainly because one key statistic there rests on very few words.
- No cipher we tried gave the writer a free choice at the start of each line.
- Hundreds of statistics were tried. Isolated results near p = 0.01 should not be trusted. The line-start
  finding was unplanned, though another study reports it too.
- Most 2026 papers cited are unreviewed preprints, and several were read only in part.

## Files

| Path | Contents |
|---|---|
| `lead_checks.py` | Headline counts redone separately from the agents' tests, using only the shared loader |
| `common.py` | Loads the manuscript and puts every comparison text into its page and line layout |
| `r1_*.py`, `r2_*.py`, `r3_*.py` | Expert tests by round; `*_review_*` are the reviewers' own checks |
| `results/` | Stored output of most scripts |
| `rounds/round1.json` to `round3.json` | All 100 claims with evidence, confidence and every reviewer verdict. A claim there may have been narrowed or refuted, so read it with its verdicts |

## Reproduce

Fetch the transcriptions as described in the main `README.md`, then run from the repository root:

```sh
export VOYNICH_CONTROLS=/path/to/control-texts     # see common.py for the expected file names
export NAIBBE_CLONE=/path/to/naibbe-cipher         # github.com/greshko/naibbe-cipher
export TIMM_CLONE=/path/to/selfcitationtextgenerator  # github.com/TorstenTimm/SelfCitationTextgenerator
python -m investigation.lead_checks
```

Third-party texts are not included here. Large intermediate files go to `build/investigation`, or to
`VOYNICH_SCRATCH` if it is set. Scripts that need page images or intermediate files must be run after
the script that makes them.
