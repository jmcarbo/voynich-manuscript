"""Adversarial check of seman-7 (page as unit of composition) from the no-message side.

Two confounds the original test does not remove:
 1 LAYOUT. Pairs that straddle a page cut always join the last lines of one page to the
   first line of the next. Page-first lines are idiosyncratic (gallows, unique first words),
   so they match little with anything; that alone lowers the next-page rate and makes a
   'jump' that the sliding-cut null cannot reproduce, because slid cuts fall mid-text.
   Check: repeat the test on body text only (drop paragraph-first lines, paragraph-last
   lines, and the first and last word of every line).
 2 TOPIC VERSUS SITTING. In Herbal A each SIDE shows its own plant. A topic per page predicts
   the same jump at a recto->verso cut (same leaf) as at a verso->next recto cut (other leaf).
   Drift by sheet or sitting predicts a smaller jump inside a leaf.
Statistic as r1_seman_pagejump.jump: Mantel-Haenszel ratio over distances 5..80, same page
against next page, split by the kind of cut that follows the earlier token's page.
Intervals: 300 bootstrap resamples of pages (anchor pages).
"""
import re
from collections import Counter

import numpy as np

from investigation.common import Line, generated, macer, save, tokens, voynich
from investigation.r1_seman_pagejump import near_codes

rng = np.random.default_rng(5)
CLASSES = (("all cuts", None), ("same leaf", 0), ("other leaf", 1))


def body(lines):
    out = []
    for x in lines:
        if x.start or x.end:
            continue
        out.append(Line(x.page, x.para, x.words[1:-1], x.start, x.end, x.meta, x.clean))
    return out


def units(lines):
    d = {}
    for x in lines:
        d.setdefault(x.page, []).extend(x.words)
    names = [p for p, w in d.items() if w]
    return names, [d[p] for p in names]


def kind(a, b):
    fa, fb = re.match(r"f(\d+)", a), re.match(r"f(\d+)", b)
    if fa and fb and fa[1] == fb[1]:
        return 0  # same leaf (recto -> verso, or panels of one leaf)
    return 1  # other leaf


def jump(names, U, dmin=5, dmax=80, boot=300):
    toks = [w for u in U for w in u]
    uid = np.repeat(np.arange(len(U)), [len(u) for u in U])
    f = Counter(toks); vocab = sorted(f); ix = {w: i for i, w in enumerate(vocab)}
    w = np.array([ix[x] for x in toks]); V = len(vocab); fr = np.array([f[x] for x in vocab])
    near = near_codes(vocab)
    cls = np.array([kind(names[i], names[i + 1]) for i in range(len(U) - 1)] + [-1])
    n_u = len(U); D = dmax - dmin + 1
    kinds = ("all", "near", "nearrare")
    M = {k: np.zeros((2, D, n_u)) for k in kinds}; N = np.zeros((2, D, n_u))
    for t, d in enumerate(range(dmin, dmax + 1)):
        a, b = w[:-d], w[d:]; rel = uid[d:] - uid[:-d]
        eq = a == b; nr = np.isin(a.astype(np.int64) * V + b, near); rare = (fr[a] <= 12) & (fr[b] <= 12)
        for r in (0, 1):
            s = rel == r; u = uid[:-d][s]
            N[r, t] = np.bincount(u, minlength=n_u)
            for k, m in zip(kinds, (eq, nr, nr & rare)):
                M[k][r, t] = np.bincount(u, m[s], minlength=n_u)

    def rr(sel):
        n = N[:, :, sel].sum(-1); T = n.sum(0); ok = (n[0] > 0) & (n[1] > 0); o = {}
        for k in kinds:
            m = M[k][:, :, sel].sum(-1)
            x = (m[0] * n[1])[ok] / T[ok]; y = (m[1] * n[0])[ok] / T[ok]
            o[k] = x.sum() / y.sum() if y.sum() else np.nan
        return o
    out = {}
    for tag, c in CLASSES:
        idx = np.where(cls >= 0)[0] if c is None else np.where(cls == c)[0]
        est = rr(idx); bs = {k: [] for k in kinds}
        for _ in range(boot):
            r = rr(rng.choice(idx, len(idx)))
            for k in kinds:
                bs[k].append(r[k])
        out[tag] = {k: [round(float(est[k]), 3), *np.nanpercentile(bs[k], [2.5, 97.5]).round(3).tolist()] for k in kinds}
        out[tag]["cuts"] = int(len(idx))
    return out


def show(name, r):
    print(f"{name:34s}", " | ".join(f"{t} n={v['cuts']}: " + " ".join(f"{k} {v[k][0]:.2f}[{v[k][1]:.2f},{v[k][2]:.2f}]" for k in ("all", "near", "nearrare")) for t, v in r.items()), flush=True)


if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        L = voynich(ed, L="A", H="1", I="H")
        for tag, ls in (("raw", L), ("body only", body(L))):
            res[f"{ed} HerbalA {tag}"] = r = jump(*units(ls)); show(f"{ed} HerbalA {tag}", r)
    ok = [x for x in generated("v12") if x.meta.get("L") == "A" and x.meta.get("H") == "1" and x.meta.get("I") == "H"]
    for tag, ls in (("raw", ok), ("body only", body(ok))):
        res[f"NONE v12 {tag}"] = r = jump(*units(ls)); show(f"NONE v12 {tag}", r)
    # Macer, one plant per page side, page names and sizes of Herbal A
    names, U = units(voynich("ZL", L="A", H="1", I="H"))
    ent = [tokens(b) for b in macer().values()]
    keep = [(p, e[:len(u)]) for p, u, e in zip(names, U, ent)]
    res["MSG macer one plant per side"] = r = jump([p for p, _ in keep], [e for _, e in keep]); show("MSG macer one plant per side", r)
    save("r1_review_nomsg_pagejump", res)
