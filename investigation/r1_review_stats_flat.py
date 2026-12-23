"""Reviewer check of prior-3: the fair reference for ONE manuscript is ONE window per stratum.

prior-3 compares the manuscript's three-stratum mean gap log2(phi_mid/phi_top) with per-text averages
over up to twelve windows, which hides window-to-window spread. Here each draw takes one random window of
one text for each stratum (random offset, bound order or sheet by sheet) and averages the three gaps.
Reported: share of draws at or below the manuscript, overall and per text; also restricted to draws whose
phi_top is in the manuscript's own range (0.2-0.7 mean), because the ratio is only comparable there."""
import numpy as np
from investigation.common import natural_names, natural_text, save, tokens, voynich, words, wrap
from investigation.r1_prior_topics import STRATA
from investigation.r1_review_stats_sheet import ratio

rng = np.random.default_rng(5); F = {k: voynich(**w) for k, w in STRATA.items()}; need = {k: int(1.15 * len(words(f))) for k, f in F.items()}
for ed in ("ZL", "IT"):
    r = [ratio(voynich(ed, **w)) for w in STRATA.values()]; print(ed, r, "mean gap", np.mean([x[2] for x in r]).round(2), "mean phi_top", np.mean([x[0] for x in r]).round(3), "mean phi_mid", np.mean([x[1] for x in r]).round(3))
out, allg = {}, []
for n in natural_names():
    t = tokens(natural_text(n)); g = []
    if len(t) < max(need.values()): continue
    for _ in range(25):
        x = [ratio(wrap(t[(o := rng.integers(0, len(t) - need[k] + 1)):o + need[k]], f)) for k, f in F.items()]
        g.append((np.mean([v[2] for v in x]), np.mean([v[0] for v in x]), np.mean([v[1] for v in x])))
    g = np.array(g); allg.append(g); out[n] = dict(gap_quantiles=np.quantile(g[:, 0], [0, .1, .5, .9]).round(2).tolist(), share_le_1p06=float((g[:, 0] <= 1.06).mean()), phi_top=float(np.median(g[:, 1])), phi_mid=float(np.median(g[:, 2])))
    print(n, out[n], flush=True)
A = np.concatenate(allg); m = (A[:, 1] > .2) & (A[:, 1] < .7)
out["summary"] = dict(texts=len(allg), draws=len(A), share_le_manuscript=float((A[:, 0] <= 1.06).mean()), texts_with_any=int(sum((g[:, 0] <= 1.06).any() for g in allg)), in_range_draws=int(m.sum()), in_range_share=float((A[m, 0] <= 1.06).mean()), in_range_min=float(A[m, 0].min()))
print(out["summary"]); save("r1_review_stats_flat", out)
