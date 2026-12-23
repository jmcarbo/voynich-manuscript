"""Published claim 2: Timm (2014), Timm & Schinner (2020): each word was made by copying and
altering a word a few lines above, so similar words sit near each other. They reported raw
proximity, without a null that keeps the page's own vocabulary.

For relation r in {same word, one edit apart} and line distance d, R_r(d) = word pairs in
relation r between lines d apart / expected if the lines of that page were in random order
(analytic; pair counts proportional to line lengths; paragraph-first lines left out). A page's
topic, hand and dialect are held fixed, so only recency INSIDE the page is left.
P_r = pair density inside a page / between pages of the same variety, hand and section.
V = share of related pairs at d=1-3 standing within one place of each other in the line,
divided by the same share at d>=4 (copying by eye from straight above).
  S   R(1-3) > 1 for both relations, falling with d. P > 1 for both. V > 1.
  N,K topics drift slowly: R slightly > 1 for the same word, by inflection only for one edit.
  C   (Naibbe) homophones drawn at random: R = P = V = 1.
  T   R = P = 1 unless the grille moves in small steps.  G  unknown: volunteers measured.
Planted controls: page lines shuffled (R = 1 by construction), then a share q of words replaced
by a copy of a word 1-3 lines above, half exact and half one edit away. This turns R into the
share of words that recent copying could account for. Pages are resampled for intervals.
Words shorter than 4 characters are ignored for the one-edit relation.
"""

import sys
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from investigation.common import (Line, TIMM, generated, gibberish, natural, natural_names,
                                  save, voynich, words)
from investigation.r1_prior_topics import STRATA, delta_i


def edit1(types):
    """Sparse symmetric matrix of type pairs exactly one insertion, deletion or change apart."""
    slot, pairs = {}, set()
    index = {t: i for i, t in enumerate(types)}
    for i, t in enumerate(types):
        if len(t) < 4:
            continue
        for k in range(len(t)):
            slot.setdefault((k, t[:k] + t[k + 1:]), []).append(i)
            j = index.get(t[:k] + t[k + 1:])
            if j is not None and len(types[j]) >= 4:
                pairs |= {(i, j), (j, i)}
    for g in slot.values():
        pairs |= {(a, b) for a in g for b in g if a != b}
    if not pairs:
        return csr_matrix((len(types), len(types)))
    a, b = np.array(sorted(pairs)).T
    return csr_matrix((np.ones(len(a)), (a, b)), shape=(len(types),) * 2)


D = 8


def analyse(lines, boot=400, seed=0):
    lines = [(i, x) for i, x in enumerate(lines)]
    types = sorted({w for _, x in lines for w in x.words})
    idx, near = {t: i for i, t in enumerate(types)}, None
    near = edit1(types)
    pages = {}
    for i, x in lines:
        pages.setdefault(x.page, []).append((i, x))
    obs, exp, inside, vert = [], [], [], []
    bag, sizes = [], []
    for xs in pages.values():
        start = xs[0][0]
        xs = [(i - start, x.words) for i, x in xs if not x.start]
        if len(xs) < 6:
            continue
        ids = np.array([idx[w] for _, ws in xs for w in ws])
        line = np.array([i for i, ws in xs for _ in ws])
        slot = np.array([k for _, ws in xs for k in range(len(ws))])
        dist = line[None] - line[:, None]
        up = dist > 0
        rel = [ids[None] == ids[:, None], near[ids][:, ids].toarray() > 0]
        o, e, v = np.zeros((2, D + 1)), np.zeros((2, D + 1)), np.zeros((2, 4))
        every = up.sum()
        close = abs(slot[None] - slot[:, None]) <= 1
        for r, m in enumerate(rel):
            m = m & up
            rate = m.sum() / every
            for d in range(1, D + 1):
                at = dist == d
                o[r, d], e[r, d] = m[at].sum(), at.sum() * rate
            n3, far = m & (dist <= 3), m & (dist >= 4)
            v[r] = (n3 & close).sum(), n3.sum(), (far & close).sum(), far.sum()
        obs.append(o), exp.append(e), vert.append(v)
        inside.append([[m[up].sum() for m in rel], [every, every]])
        bag.append(np.bincount(ids, minlength=len(types))), sizes.append(len(ids))
    obs, exp, vert, inside = map(np.array, (obs, exp, vert, inside))
    bag, sizes = np.array(bag), np.array(sizes)
    total = bag.sum(0)
    # pairs of words on two different pages, per relation
    cross = [total @ total - (bag ** 2).sum(), total @ (near @ total) - np.einsum("ij,ij->", bag, (near @ bag.T).T)]
    allx = sizes.sum() ** 2 - (sizes ** 2).sum()

    def stats(k):
        o, e, v, s = obs[k].sum(0), exp[k].sum(0), vert[k].sum(0), inside[k].sum(0)
        with np.errstate(all="ignore"):
            return np.concatenate([
                o[:, 1:4].sum(1) / e[:, 1:4].sum(1),
                (v[:, 0] / v[:, 1]) / (v[:, 2] / v[:, 3]),
                s[0] / s[1] / (np.array(cross) / allx),
                (o[:, 1:] / e[:, 1:]).ravel()])

    n = len(obs)
    point = stats(np.arange(n))
    rng = np.random.default_rng(seed)
    b = np.array([stats(rng.integers(0, n, n)) for _ in range(boot)])
    lo, hi = np.nanquantile(b, [.025, .975], 0)
    names = ["R_same", "R_edit", "V_same", "V_edit", "P_same", "P_edit"]
    out = {k: [float(point[i]), float(lo[i]), float(hi[i])] for i, k in enumerate(names)}
    out["R_same_by_d"], out["R_edit_by_d"] = point[6:6 + D].tolist(), point[6 + D:].tolist()
    return out | dict(pages=n, words=int(sizes.sum()))


def planted(lines, q, seed, reach=3):
    rng = np.random.default_rng(seed)
    types = sorted({w for x in lines for w in x.words})
    freq = Counter(words(lines))
    near = edit1(types)
    index = {t: i for i, t in enumerate(types)}
    pages, out = {}, []
    for x in lines:
        pages.setdefault(x.page, []).append(x)
    for xs in pages.values():
        body = [x.words for x in xs if not x.start]
        body = iter([body[i] for i in rng.permutation(len(body))])
        done = []
        for x in xs:
            ws = list(x.words if x.start else next(body))
            if done and not x.start:
                pool = [w for y in done[-reach:] for w in y]
                for i in range(len(ws)):
                    if rng.random() < q:
                        w = pool[rng.integers(len(pool))]
                        options = near[index[w]].indices
                        if len(options) and rng.random() < .5:
                            p = np.array([freq[types[j]] for j in options], float)
                            w = types[rng.choice(options, p=p / p.sum())]
                        ws[i] = w
            done.append(ws)
            out.append(Line(x.page, x.para, ws, x.start, x.end, x.meta))
    return out


def timm_own_lines():
    """The published sample with its own line breaks and its stated 29 lines per page."""
    rows = [x.split() for x in (TIMM / "executable/generate/generated_text.txt").read_text().splitlines()
            if x and not x.startswith("#")]
    return [Line(str(i // 29), i // 29, w, False, False) for i, w in enumerate(rows)]


def show(name, r):
    f = lambda k: "%.2f [%.2f,%.2f]" % tuple(r[k])
    print(f"{name:24s}", *(f(k) for k in ("R_same", "R_edit", "V_same", "V_edit", "P_same", "P_edit")), r["pages"], flush=True)


def main():
    res = {"docstring": __doc__}
    print(" " * 24, "R_same R_edit V_same V_edit P_same P_edit pages")

    def run(name, lines, boot=300):
        res[name] = analyse(lines, boot)
        show(name, res[name])

    for ed in ("ZL", "IT"):
        run(f"{ed}/all", voynich(ed))
        for k, where in STRATA.items():
            run(f"{ed}/{k}", voynich(ed, **where))
    for k in ("ZL/all", "ZL/A1H", "ZL/B3S", "ZL/B2B"):
        print(k, "same by d", np.round(res[k]["R_same_by_d"], 2), "edit by d", np.round(res[k]["R_edit_by_d"], 2))
    run("timm own lines", timm_own_lines())
    for n in ("naibbe_pliny", "v12", "v13"):
        run(n, generated(n))
    run("gibberish volunteers", [Line(n, i, w, False, False) for i, (n, t) in enumerate(gibberish().items()) for w in t])
    for n in natural_names():
        run(n, natural(n), 100)
    for k, where in STRATA.items():
        for q in (0, .05, .1, .2, .4):
            rs = [analyse(planted(voynich("ZL", **where), q, s), 2) for s in range(3)]
            res[f"planted/{k}/{q}"] = {m: [float(np.mean([r[m][0] for r in rs])), float(min(r[m][0] for r in rs)),
                                           float(max(r[m][0] for r in rs))] for m in ("R_same", "R_edit", "V_same", "V_edit", "P_same", "P_edit")} | {"pages": rs[0]["pages"]}
            show(f"planted {k} q={q}", res[f"planted/{k}/{q}"])
    save("r1_prior_copying", res)


if __name__ == "__main__":
    sys.exit(main())
