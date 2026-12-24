# Word order and shared vocabulary in the Voynich manuscript

[Read the six-page working paper](paper/manuscript.pdf) · [LaTeX source](paper/manuscript.tex) · [Numerical results](results.json) · [Generator inputs and limitations](model/README.md)

On folio 15 verso, a short line ends in **cthy qokaiin**. How much does that
pairing tell us about the order of the text?

In the Zandbergen–Landini transcription, a token ending in `y` precedes one
starting with `qo` 2,961 times on the selected lines. Keeping the first and
last tokens of each line fixed and shuffling the interior gives an expectation
of 1,968.35. In a separate comparison, the two leaves of the same sheet share
slightly more vocabulary than matched alternatives. Both findings recur in
Takahashi's transcription of the same manuscript.

**The evidence leaves meaning unresolved.** Section 7 proves that if arbitrary
encodings are allowed, exactly the same visible texts can arise with or
without a recoverable natural-language message. This logical limit supplies
no historical evidence for a particular encoding. The study is exploratory.

## Can pictures identify words in the Voynich manuscript?

[Read the separate seven-page article](visual/article.pdf) · [LaTeX source](visual/article.tex) · [Pilot study](grounding.md)

A hook-shaped root appears on f18v and f102r2. Could the writing beside one
lead us to the other? Across eight proposed picture pairs, **no label shared
a complete word with any of the eight target passages** in either reading.
The article proves why rearranging those pictures cannot rescue this specific
rule. It also examines a rare word on both bull panels and tests a spatial
prediction on f82. These findings leave the broader question of meaning open.

After setting up Python as below, run `make verify-visual` to test the
[plant search](retrieval.py), write every label's candidate pages and both
matrices to `build/retrieval.json`, and compare the numerical replay to
[the pilot results](grounding-results.json). The [proof checks](tests/test_visual_article.py)
exercise finite examples. General proofs are in the article. Run `make visual`
with TeX Live to verify and cache [six Yale image regions](visual/plates.py),
generate the four tables and typeset the second paper. The first paper
has its own independent build.

## How was it written, and does it mean anything?

[Read the report](investigation/README.md) · [Every claim and review](investigation/rounds)

Three rounds of tests and hostile reviews by AI agents. The text follows one
practised procedure, applied line by line on folded sheets. **No positive sign
of a message was found, and the text alone probably cannot settle the question.**

## Reproduce the study

Use Python 3.14 and Make. The reference environment used CPython 3.14.6
and NumPy 2.5.1. From the repository root on macOS or Linux, run

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make verify
```

This downloads the two [IVTFF transcriptions](https://www.voynich.nu/transcr.html)
from their publisher, verifies their SHA-256 digests, runs the tests, regenerates
all six synthetic texts and compares a fresh analysis with [results.json](results.json).
An empty diff means the numerical output agrees. `make test` runs offline and
includes the six generator digest checks. Numerical libraries on other platforms
can affect the stochastic runs.

The two inputs are [ZL3b-n.txt](https://www.voynich.nu/data/ZL3b-n.txt) and
[IT2a-n.txt](https://www.voynich.nu/data/IT2a-n.txt). The reader checks existing
files in `data/` and never overwrites them. If a link changes, only an edition
matching the digests in [corpus.py](corpus.py) can reproduce these results.

To typeset the paper from the saved evidence, run `make paper` with a full
TeX Live installation including latexmk and pdfLaTeX. The table builder reads
the saved JSON. Temporary output goes into `build/`.

## Follow a claim to its evidence

| Question | Paper | Computation and result keys |
|---|---|---|
| Which records and gaps count? | Tables 1–2 | [Reader](corpus.py), [position counts](analysis.py) · ZL and IT, including `positions` |
| What if the words on each line stayed the same? | Propositions 1–2, Table 3 | [Order nulls](ordering.py) · `primary` and `strict` |
| What if every word kept its ordinal position? | Proposition 3, Table 4 | [Matched swaps](analysis.py) · `swaps` |
| Do paired leaves share vocabulary? | Proposition 4, Table 5 | [Exact enumeration](sheets.py) · `sheets`, including all strata and exclusions |
| What do fitted generators reproduce? | Table 6 | [Replay](model/README.md) · `V12` and `V13` |
| How many streams preserve these summaries? | Proposition 5, Figure 1 | [Multinomial count](analysis.py) · `log2_floor` |
| Can the visible text alone disprove a message? | Proposition 6 | [Constructive proof](paper/manuscript.pdf#page=6) and [finite examples](tests/test_proofs.py) |

This repository contains the paper and the materials needed to check its
claims. The generator study begins with saved states. It excludes historical
fitting runs, earlier exploratory scorecards, manuscript images and third-party
language corpora. See the [review ledger](plan/2026-12-12-public-paper-ledger.md)
for changes from the earlier draft.
