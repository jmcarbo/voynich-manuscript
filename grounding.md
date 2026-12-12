# What can a picture tell us about the words beside it?

**Start with a relation a reader can check.** A small drawing on a shelf may show part of a plant drawn elsewhere. If the nearby writing links the two, someone who sees only the writing should be able to pick the matching plant entry from several plausible alternatives. That would be a useful result even if we could give the plant no modern name.

Two pilot tests below explain why a match needs an independent check. Both are exploratory. Each uses the Zandbergen–Landini (ZL) and Takahashi (IT) transcriptions of the same physical manuscript. Agreement checks the reading. It supplies no additional manuscript.

## One sign on two panels

[Open Yale's scan of the four panels](https://collections.library.yale.edu/iiif/2/1006203/full/2200,/0/default.jpg). The two on the left show bulls. Each has 15 star holders and 15 short labels. Each also carries a May annotation in a hand distinct from the main writing. Elsewhere, the two ram panels on f70v1 and f71r have 15 labels apiece. See the [folio inventory](https://www.voynich.nu/q11/index.html#f71v) and [ordinary-script annotations](https://www.voynich.nu/writing.html).

A cautious reading of the layout is **“two groups of fifteen under the same sign.”** There is already a falsifiable implication. Suppose every day of a full 31-day civil May has exactly one distinct figure, with no omission or extra figure across these two panels. This requires a bijection between 31 days and 15 + 15 = 30 figures. No such bijection exists. A division into thirty degrees is compatible with the total, as are other schemes. The count cannot select one.

### Does the writing repeat with the picture?

Look at the middle word in each crop of the circular writing. The crops are rotated for reading. Neither word sits directly on the bull.

| [f71v, record 1](https://collections.library.yale.edu/iiif/2/1006203/630,1920,530,425/full/143/default.jpg) | [f72r1, record 1](https://collections.library.yale.edu/iiif/2/1006203/3580,510,560,550/full/310/default.jpg) |
| --- | --- |
| ![Faint writing above one figure on the first bull panel](https://collections.library.yale.edu/iiif/2/1006203/630,1920,530,425/full/143/default.jpg) | ![Darker writing above two figures on the second bull panel](https://collections.library.yale.edu/iiif/2/1006203/3580,510,560,550/full/310/default.jpg) |
| ZL and IT `okeodaly` | ZL and IT `okeodaly` |
| Claston `ohco8ae9` | Claston `ohco7ae9` |

These are the only two occurrences of the normalized token `okeodaly` in each complete file under the study's reader. The [Claston transcription](https://www.voynich.nu/data/GC2a-n.txt) distinguishes two sign forms here. Its 8 and 7 are transcription symbols. Whether the distinction changes the reading remains open. The panels share a physical sheet, so local copying is a rival explanation.

**Why even an exact match cannot decide between “Taurus” and “May.”** On these twelve panels, let T and M be the sets showing a bull and bearing the May annotation, respectively. T = M. For every set W of panels bearing a proposed word, both intersections W ∩ T and W ∩ M are identical, as are their complements relative to W. Hence any test using only this word's presence against either category has the same contingency table. This proves a limit of the evidence even with error-free transcription. It says nothing about whether the original writer intended either reading.

To break the tie, first have readers classify the disputed glyphs among anonymized control crops. Freeze the spelling rule. Then seek a separately identified calendar or diagram in the same writing where the bull and May occupy **different** positions. Specify the location of the predicted sign title and month title from the layout before reading either slot. The sign reading predicts the bull slot, the month reading the May slot. Both, neither or an uncertain alignment leave the question open. A different sign must repeat the result on a fresh sheet. There is no third exact occurrence in these two files to serve this purpose.

### How unusual is the pair?

For each of 12 panels take the first circular record (`C`), excluding the small figure labels. Retain the distinct normalized words present in that record in both editions. Score two panels by their shared types divided by their combined distinct types (Jaccard similarity). The counts below include the chosen pair and all ties.

| Comparison | Shared / combined | At least as similar among 66 pairs | Among 11 neighbors |
| --- | ---: | ---: | ---: |
| Bulls | 5 / 52 | 1 | 1 |
| Bulls, deleting `okeodaly` throughout | 4 / 51 | 11 | 3 |
| Rams | 1 / 44 | 54 | 11 |

The other four shared bull words are `aiin`, `al`, `cheol` and `oteey`. Each occurs at least 140 times in each file. Using a single edition, 5 of 66 pairs reach the bull score in ZL and 1 in IT. Two of six generated texts put the bull pair among the top three by this single-stream measure. Each generator has only one reading per run.

Both split signs deserve equal consideration. Sum the ram and bull similarities. Of the 11 adjacent pairs in linear panel order there are 55 ways to choose two, of which 10 overlap in one panel. **22 of the remaining 45** reach the observed sum, rising to 26 without the candidate. The location, spelling and comparison were examined after seeing the material. These are descriptive ranks. No significance level follows from them.

## Is nearby prose about the nearest picture?

On [f82r](https://collections.library.yale.edu/iiif/2/1006222/full/900,/0/default.jpg) and [f82v](https://collections.library.yale.edu/iiif/2/1006223/full/900,/0/default.jpg), individual vessels appear above a large shared basin. Both sides were selected because the earlier whole-page comparison missed them. Does lower prose sound more like other shared-basin pages? See [the illustrated quire](https://www.voynich.nu/q13/index.html#f82r).

We reused the project’s earlier two picture ratings. Across 20 faces, the readers agreed on 10 with people sharing a pool or enclosure and 5 without. Five were unresolved. [The page assignments](grounding.py) preserve those exclusions. Withhold the folded sheet containing f77 and f82. This leaves eight positives and three negatives, all negatives on one other sheet, including the text-only f76r.

For a passage, take the mean cosine similarity of its word counts to the positive pages and subtract the mean similarity to the negative pages. Compare the last quarter with the first quarter of nonempty paragraph records, rounding down to eight at each end on each face. Reading order approximates vertical position. Individual words were never registered to image coordinates. The prediction required a positive change on both faces in both editions.

| Lower minus upper | f82r | f82v |
| --- | ---: | ---: |
| ZL | −0.039067 | −0.029740 |
| IT | −0.050540 | −0.014143 |

**The prediction failed in all four comparisons.** Two of six [fitted synthetic streams](model/README.md) passed on both faces, V12 seed 20261202 and V13. These generators use layout and manuscript-derived inputs without being given plaintext. They are related controls. Two successes cannot estimate a general false-positive rate. Both real faces belong to one selected leaf, so the results also cannot rule out other image–text links.

For context, withhold each entire folded sheet in turn and score each rated face using all nonempty paragraph records. Count a tie as half correct and average the two class accuracies. Vocabulary gives 65% in ZL and 85% in IT. Choosing the nearer class mean of log(1 + word count) gives 60% in both. Reassigning the five four-face rating blocks gives 5! / 2! = 60 arrangements since two blocks are identical. In 29 and 23 respectively, the vocabulary advantage over length reaches the observed one. Reassignment moves unresolved faces as well. These comparisons describe a small, unbalanced design.

## Can we connect a specimen to a passage without knowing its name?

Compare the two offset tufts on [f48v](https://collections.library.yale.edu/iiif/2/1006169/685,1250,1715,2330/full/0/default.jpg) and [specimen 54 on f89v2](https://collections.library.yale.edu/iiif/2/1006234/3020,185,950,1205/full/0/default.jpg). Then compare the hook and short spikes on [f18v](https://collections.library.yale.edu/iiif/2/1006109/830,2480,1780,1180/full/0/default.jpg) and [specimen 212 on f102r2](https://collections.library.yale.edu/iiif/2/1006251/5220,2470,1610,980/full/0/default.jpg). These are familiar examples for training readers. See [the specimen inventory](https://www.voynich.nu/q15/index.html#f89v2) and [earlier observations of recurring designs](https://www.voynich.nu/illustr.html). An English gloss for the **visual relation** is “this entry shows part of the plant drawn there.” Neither the plant's use nor the text's subject is established.

**A feasibility check.** The [catalogue](https://www.voynich.nu/q19/index.html#f102r2) pairs specimens 212 and 213 with f18v and f23r. In both editions the specimen labels at f102r2.21–22 read `koldarod` and `odalydary`. Neither survives as a complete normalized token anywhere in the paragraph records. Thus an exact-word search ties both assignments at zero on this known example. A picture match can be persuasive even when the words offer no way to choose the right page.

### How to test a more limited claim

1. **Calibrate on a readable book.** Use illustrated entries in [British Library Egerton MS 747, *Tractatus de herbis*](https://searcharchives.bl.uk/catalog/032-001983805). Reserve the plant headword as the query. Hide the heading, shelf mark and page number from each candidate description. Apply the same arbitrary one-to-one symbol substitution to letters in both query and body. Compare exact words with a fixed partial-word rule, such as the fraction of the query's distinct three-letter sequences also present within words in the description. Choose one rule on training material. Check it on unseen entries against shuffled queries and matched alternatives. If both rules fail, stop. A useful separate check comes from the [Scorpio wheel in the Castilian *Astromagia*](https://digi.vatlib.it/view/MSS_Reg.lat.1283.pt.A/0024). The [edition at XVII](https://hispanicseminary.org/t%26c/ac/pic/txt-pic1.htm#1094) and [at XXV](https://hispanicseminary.org/t%26c/ac/pic/txt-pic1.htm#1104) repeats the caption *figura de un aldib*. Yet the [first](https://hispanicseminary.org/t%26c/ac/pic/txt-pic1.htm#1032) and [second](https://hispanicseminary.org/t%26c/ac/pic/txt-pic1.htm#1050) predictions differ. A method should allow the same pictured subject to recur with different surrounding claims. This is a control for what a caption can do. No shared source with the Voynich manuscript is assumed.
2. **Build the answer key from images alone.** Two readers independently match unlabeled shelf specimens to whole plants using the shape of the roots, branching and leaf edges. Offer plausible alternatives and “uncertain.” Keep only agreed, unambiguous matches with a single adjoining caption. Exclude every example already used to develop the method. If none remain, report that there is no blind test set.
3. **Make the text choose between two drawings.** Pair two specimens A and B on one shelf with their proposed plant pages X and Y, matched for hand, gathering and similar text length. Remove illustrations and page identifiers from the material shown to the text analyst. Fix extraction rules, spelling variants and the similarity measure on the readable control before opening the Voynich key. Keep all paragraph text in this manuscript since there are no independently identified plant headings to remove. A partial match is vulnerable to common endings. Compare with controls preserving word length and endings.
4. **Score the crossed comparison.** Let s(A,X) be that frozen score. Compare s(A,X) + s(B,Y) with s(A,Y) + s(B,X). An advantage for the true pairing counts one, a tie half. Any additive preference for a particular caption or a particular page cancels because each occurs once on each side. Interactions such as vocabulary specific to one scribe can remain. Use disjoint physical sheets across trials, including both source and target sheets. Reassign whole pairings within trials, repeat on the layout-based generators and publish every miss. With k independent, exchangeable binary trials, flipping the pairing gives 2ᵏ equally likely assignments under that null. Even a perfect run needs at least five untied trials to fall below 0.05 on a single prespecified one-sided test, since 1/16 > 0.05 > 1/32. Both editions place every plant-fragment label (record type `Lf`) on just **three folded sheets** (O2, S1 and S2). Even three perfect independent binary trials can only reach 1/8. This design can serve as a pilot.

   **A more informative design for these three sheets** would offer four plausible herbal pages for one previously unseen specimen per sheet. Choose the three distractors blind to word scores from a prespecified matched set. Use each comparison sheet once. Under independent, uniform assignment of the correct page among four choices, three unique correct choices have probability (1/4)³ = 1/64. This is a design calculation, conditional on genuine exchangeability and three eligible sheets. Shuffling display order alone cannot ensure either. Treat ties as misses, keep the same choices across editions and reject any shortcut that succeeds on layout or suffixes alone.
5. **Raise the claim one step at a time.** A repeatable advantage in both editions beyond matched controls would support a link between writing and the depicted object. An English word needs more. Predict another occurrence, in a different context, where a plant name, a plant part and a preparation call for different readings. A bilingual gloss or an independently aligned parallel passage could adjudicate. Without it, preserve the narrower reading.

The blind retrieval experiment is a proposal. The known drawings cannot count as new successes. A shortage of independent pairs is a reason to look for further illustrated witnesses, with no change to the threshold after seeing results.

## Reproduce the pilot tests and feasibility check

Use the [paper environment](README.md#reproduce-the-study). The scripts read the two checksum-verified IVTFF files. [grounding.py](grounding.py) contains the ratings and window rule. [rings.py](rings.py) gives the panel order, word counts and ranks. The handwritten variants are a separate manual cross-check of records f71v.1 and f72r1.1 in GC2a-n.txt, SHA-256 `b09570cb6c993bc2d87134d115e60a978650a8a6495483ddbb1f6005a586096f`.

```sh
make fetch test
mkdir -p build
python3 grounding.py > build/grounding-results.json
diff -u grounding-results.json build/grounding-results.json
```

[Saved scores for all streams](grounding-results.json) · [Test cases](tests/test_grounding.py) · [Analysis plan and later amendment](plan/2026-12-12-visual-grounding-plan.md) · [Verification record](plan/2026-12-12-visual-grounding-ledger.md)
