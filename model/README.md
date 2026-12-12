# Replay the two generators

Both programs produce synthetic text on the same page plan. To check every
line against the six archived output digests, run this from the repository root
with NumPy installed.

```sh
python3 -m unittest discover -s tests -p test_model.py -v
```

The [tests](../tests/test_model.py) hash the complete output before any masking
for the paper. Each line is a Python `json.dumps` record in insertion order,
encoded in UTF-8 and terminated by LF. The keys are `folio`, `section`,
`currier`, `hand`, `line_type` and `tokens`. All records remain in memory.

| Replay | Input | Mechanism |
| --- | --- | --- |
| [V12 r7](continuous.py) | [Parameters](parameters.json), seeds 20261202 through 20261206 | Sample correlated sheet and page effects, then words from character transitions and local reuse pools. Adjust choices at line boundaries. |
| [V13 r4](replay.py) | [Cards](cards.json) | Advance table positions for each hand, combine word parts and reuse stored forms. The code supplies routing and retry rules in addition to the tables. |

```python
from model import continuous, digest, replay

rows, counts = replay.run()
print(len(rows), counts, digest(rows))
print(digest(continuous.generate(20261202)))
```

The integer replay uses the standard library. The continuous replay also uses
NumPy for random draws and matrix operations. The reference checks passed with
Python 3.14.6 and NumPy 2.5.1. Different numerical libraries could change
the stochastic output even with identical seeds.

## Where the layout comes from

[Layout](layout.json) retains the fields used by the programs from a prior
analysis of [Zandbergen–Landini 3b](https://www.voynich.nu/data/ZL3b-n.txt).
The 227 page identifiers include foldout panels. Quire, bifolium, hand,
Currier class and section come from the corresponding IVTFF page headers.
Sheet numbers enumerate distinct quire–bifolium pairs in order of appearance.

The earlier analysis discarded empty lines after cleaning. It removed inline
markup including drawing interruptions before dividing words, which can join
the forms on either side of a gap. The paper's [reader](../corpus.py) preserves
those interruptions. For comparisons of line statistics the analysis uses
the same retained ZL positions in the real and synthetic streams.

Paragraphs start on an opening marker (`<%>`, `@`, `*`) or when the previous
paragraph has closed. They close on `<$>`, an `=` tag, a new opening or a page
boundary. The code retains a legacy flag called `is_true_para_start`. It marks
an explicit `start` line or the first nonfinal row in a new paragraph unless
tagged `end`. It marks 755 rows among 783 paragraphs.

| Input supplied to both models | Lines |
| --- | ---: |
| Maximum of this line's width and those of its immediate neighbors in the same paragraph | 3,346 |
| Actual width of the final line in each paragraph | 783 |
| Actual number of words on each non-paragraph line | 1,216 |

Width counts the units returned by [the shared tokenizer](__init__.py) plus
one per interword space. These widths derive from the transcription. They
are proxies for space on the page and carry information about the target text.

## What the replay establishes

The input files preserve the original fitted model states from 177 ZL pages.
The earlier experiment reserved quires C and E and sheets M2, M4, T3 and T5
for repeated evaluation. Two label-only pages lay outside the fitting sample.
The release starts from these fixed states. It does not rerun fitting, model
selection or the exploratory evaluation batteries. A matching digest verifies
regeneration of one archived synthetic stream. It provides no evidence of
historical use, independent validation or the meaning of the text.
