"""At what scale are the 15 commonest words uneven, inside one variety, hand and section?

Covariance of relative page rates, cov_w(j,k) = (r_wj - p_w)(r_wk - p_w) / p_w^2, averaged over
words (weight p_w) and over pairs of units at a given separation. No noise term needed, since
the two units share no words, so this also checks that phi_TOP is not local clumping.
Pairs: odd against even lines of one page; two sides of a leaf; two leaves of a sheet;
sheets of one quire; different quires.
  Topic per page (one plant a page), S within a page: odd/even high, leaf and beyond near 0.
  Writer drift, batches, sub-dialects: covariance shared by leaf and sheet, falling with separation.
  Fixed letter cipher: ~0 everywhere (see r1_prior_cipher).
Intervals: sheets resampled. Second part: gap = log2(phi_MID/phi_TOP) per control TEXT, averaged
over its windows and the three strata, against the manuscript's average.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from investigation.common import generated, save, voynich, words, wrap
from investigation.r1_prior_topics import STRATA, by_plant, natural_names, natural_text, tokens


def scale(lines, top=15, boot=500):
    types, n = np.unique(words(lines), return_counts=True)
    best = np.argsort(-n)[:top]
    col = {types[b]: i for i, b in enumerate(best)}
    p = n[best] / n.sum()
    half = defaultdict(lambda: [np.zeros(top), 0, None])
    for i, x in enumerate(lines):
        h = half[(x.page, i % 2)]
        for w in x.words:
            if w in col:
                h[0][col[w]] += 1
        h[1] += len(x.words)
        h[2] = (x.meta.get("Q"), x.meta.get("B"), x.page.rstrip("0123456789")[:-1] if x.page[-1].isdigit() else x.page[:-1])
    pages = sorted({k[0] for k in half})
    full, meta, both = [], [], []
    for g in pages:
        a, b = half.get((g, 0)), half.get((g, 1))
        full.append((sum(h[0] for h in (a, b) if h) / sum(h[1] for h in (a, b) if h) - p) / p)
        meta.append((a or b)[2])
        both.append(None if not (a and b) or min(a[1], b[1]) < 15 else np.sum(p / p.sum() * ((a[0] / a[1] - p) / p) * ((b[0] / b[1] - p) / p)))
    full = np.array(full)
    cov = (full * p / p.sum()) @ full.T
    sheets = [m[:2] for m in meta]
    kinds = defaultdict(list)
    for i in range(len(pages)):
        if both[i] is not None:
            kinds["odd/even lines"].append((sheets[i], sheets[i], both[i]))
        for j in range(i):
            k = ("leaf" if meta[i] == meta[j] else "sheet" if sheets[i] == sheets[j] else
                 "quire" if sheets[i][0] == sheets[j][0] else "other quire")
            kinds[k].append((sheets[i], sheets[j], cov[i, j]))
    rng, ids = np.random.default_rng(0), sorted(set(sheets), key=str)
    out = {}
    for k, v in kinds.items():
        bs = []
        for _ in range(boot):
            w = dict(zip(ids, np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))))
            wt = np.array([w[a] if a == b else w[a] * w[b] for a, b, _ in v], float)
            if wt.sum():
                bs.append(np.average([c for *_, c in v], weights=wt))
        out[k] = [float(np.mean([c for *_, c in v])), *map(float, np.quantile(bs, [.025, .975])), len(v)]
    return out


def main():
    res = {"docstring": __doc__}

    def show(name, r):
        res[name] = r
        print(f"{name:22s}", "  ".join("%s %.3f [%.3f,%.3f] n=%d" % (k, *r[k]) for k in
              ("odd/even lines", "leaf", "sheet", "quire", "other quire") if k in r), flush=True)

    for ed in ("ZL", "IT"):
        for k, where in STRATA.items():
            show(f"{ed}/{k}", scale(voynich(ed, **where)))
    fr = voynich(**STRATA["A1H"])
    show("macer_by_plant A1H", scale(by_plant(fr)))
    for n in ("en_culpeper_herbal", "la_pliny", "nl_cruydeboeck", "la_vulgate_nt"):
        show(n + " A1H", scale(wrap(tokens(natural_text(n))[5000 if n != "nl_cruydeboeck" else 0:], fr)))
    for n in ("naibbe_pliny", "timm"):
        show(n + " A1H", scale(wrap(words(generated(n)), fr)))
    phi = json.loads((Path(__file__).parent / "results/r1_prior_topics.json").read_text())["phi"]
    ratio = lambda r: np.log2(max(r["mid"], 1e-2) / max(r["top"], 1e-2))
    per = {n: [ratio(r) for k in STRATA for m, r in phi[f"ZL/{k}"].items() if m.split("#")[0] == n and "#" in m] for n in natural_names()}
    means = {n: float(np.mean(v)) for n, v in per.items() if v}
    mine = {ed: float(np.mean([ratio(phi[f"{ed}/{k}"]["VOYNICH"]) for k in STRATA])) for ed in ("ZL", "IT")}
    print("mean gap: manuscript", mine, "| per text", sorted((round(v, 2), n) for n, v in means.items()))
    print("generators", {n: round(float(np.mean([ratio(phi[f'ZL/{k}'][n]) for k in STRATA])), 2) for n in ("timm", "v12", "v13")})
    res["gap_per_text"], res["gap_voynich"] = means, mine
    save("r1_prior_scale", res)


if __name__ == "__main__":
    sys.exit(main())
