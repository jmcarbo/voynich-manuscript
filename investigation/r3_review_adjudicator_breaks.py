"""Round 3 adjudicator, independent check of breaks-1 (Rule 2 within lines and across line breaks) and breaks-5
(line starts avoid the start of the line above). Uses common.voynich (corpus.parse lines), not r3_breaks_lib.

Rule 2: next word starts q- after an sh- word, against words that start neither sh- nor q-. Mantel-Haenszel odds
ratio stratified by (Currier language, hand, last glyph of the first word). Only clean lines (no gap, no unreadable).
Pairs: within a line; across a line break inside a paragraph (last word of line k, first of line k+1).
Column: consecutive lines of one paragraph, line k >= 2 (paragraph-first lines excluded), same start class.
Three nulls: permute starts among such lines of the same page (A), of the same paragraph (B), of the same page
and the same line-number bin (C, as the author). Exact first glyph unit as a second classing.
Run: python -m investigation.r3_review_adjudicator_breaks
"""
import re
from collections import defaultdict

import numpy as np

from investigation.common import voynich, save

U = re.compile(r"c[tkpf]h|[cs]h|.")


def cls(w):
    u = U.match(w)[0]
    return u if u in ("q", "sh", "ch", "o", "d", "y", "s", "l") else "gal" if u in ("k", "t", "p", "f", "cth", "ckh", "cph", "cfh") else "rest"


def mh(rows):
    """rows: (stratum, exposed 0/1, outcome 0/1)."""
    T = defaultdict(lambda: np.zeros((2, 2)))
    for s, x, y in rows:
        T[s][x, y] += 1
    num = den = o = e = v = 0.0
    for t in T.values():
        n = t.sum()
        if n < 2:
            continue
        num += t[1, 1] * t[0, 0] / n; den += t[1, 0] * t[0, 1] / n
        r, c = t[1].sum(), t[:, 1].sum(); o += t[1, 1]; e += r * c / n
        if n > 1:
            v += r * (n - r) * c * (n - c) / (n * n * (n - 1))
    orr = num / den if den else float("nan")
    se = None
    return dict(OR=round(orr, 2), obs=int(o), exp=round(e, 1), z=round((o - e) / v ** .5, 1) if v else 0.0,
                n_sh=int(sum(t[1].sum() for t in T.values())))


def boot_or(rows, pages, rng, B=400):
    by = defaultdict(list)
    for r, p in zip(rows, pages):
        by[p].append(r)
    K = list(by); out = []
    for _ in range(B):
        rr = [r for j in rng.integers(len(K), size=len(K)) for r in by[K[j]]]
        out.append(mh(rr)["OR"])
    return [round(float(x), 2) for x in np.nanpercentile(out, [2.5, 97.5])]


def run(ed, rng):
    L = voynich(ed); res = {}
    within, wpg, across, apg = [], [], [], []
    for i, x in enumerate(L):
        st = lambda a: (x.meta.get("L"), x.meta.get("H"), a[-1])
        if x.clean:
            for a, b in zip(x.words, x.words[1:]):
                if cls(a) != "q":
                    within.append((st(a), int(cls(a) == "sh"), int(cls(b) == "q"))); wpg.append(x.page)
        if i + 1 < len(L) and L[i + 1].para == x.para and x.page == L[i + 1].page and x.clean and L[i + 1].clean:
            a, b = x.words[-1], L[i + 1].words[0]
            if cls(a) != "q":
                across.append((st(a), int(cls(a) == "sh"), int(cls(b) == "q"))); apg.append(x.page)
    res["rule2 within"] = {**mh(within), "page_boot95": boot_or(within, wpg, rng, 200)}
    res["rule2 across break"] = {**mh(across), "page_boot95": boot_or(across, apg, rng, 400)}
    # column
    rows = []
    k = 0
    for i, x in enumerate(L):
        k = 0 if (i == 0 or L[i - 1].para != x.para) else k + 1
        rows.append((x.page, x.para, k, cls(x.words[0]), U.match(x.words[0])[0]))
    pairs = [(i, i + 1) for i in range(len(rows) - 1) if rows[i][1] == rows[i + 1][1] and rows[i][2] >= 1]
    idx = sorted({j for p in pairs for j in p})
    binf = lambda k: 0 if k == 1 else 1 if k == 2 else 2 if k < 5 else 3 if k < 8 else 4
    for which, col in (("class", 3), ("first glyph", 4)):
        f = np.array([rows[i][col] for i in range(len(rows))], object)
        obs = sum(f[a] == f[b] for a, b in pairs)
        for nm, key in (("A page", lambda i: rows[i][0]), ("B paragraph", lambda i: rows[i][1]), ("C page+linebin", lambda i: (rows[i][0], binf(rows[i][2])))):
            grp = defaultdict(list)
            for i in idx:
                grp[key(i)].append(i)
            sims = []
            for _ in range(300):
                g = f.copy()
                for ii in grp.values():
                    g[ii] = f[rng.permutation(ii)]
                sims.append(sum(g[a] == g[b] for a, b in pairs))
            sims = np.array(sims, float)
            res[f"column {which}, null {nm}"] = dict(pairs=len(pairs), same=int(obs), exp=round(sims.mean(), 1), ratio=round(obs / sims.mean(), 2), z=round((obs - sims.mean()) / sims.std(), 1))
    # contribution without q starts
    fq = [(rows[a][3], rows[b][3]) for a, b in pairs]
    res["q->q, o->o, s->s raw"] = [sum(1 for a, b in fq if a == b == c) for c in ("q", "o", "s")]
    return res


if __name__ == "__main__":
    out = {}
    for ed in ("ZL", "IT"):
        out[ed] = run(ed, np.random.default_rng(3))
        for k, v in out[ed].items():
            print(ed, k, v, flush=True)
    save("r3_review_adjudicator_breaks", out)
