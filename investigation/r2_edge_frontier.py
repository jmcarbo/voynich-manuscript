"""How many bits per token can a message carried in first and last glyphs hold and still match the
manuscript's edge statistics? Frontier of rate against fit.

Frame: the ZL lines of hand blocks A1, B2, B3 (all tokens, own line breaks). Sheets are split once into
a tuning half (0) and a held-out half (1), balanced by size within each block (r2_edge_lib.sheet_half).

Constructions (one plaintext, Latin letters, spaces dropped, reading order, continuous across lines;
one token = one pair of letters (a, b): a sets the FIRST-glyph class, b the LAST-glyph class):
  kF/kL   letters folded by frequency rank onto kF first classes and kL last classes; the manuscript's 16
          commonest first glyphs are shared out among the kF classes (16/kF homophones), its 8 commonest
          last glyphs among the kL classes. A class is decodable, so homophones cost no rate.
  beta    the writer picks the homophone that suits the previous last glyph: weight p(g) G(prev, g)^beta,
          G the manuscript's touching-pair ratio on the TUNING half (a boundary rule in the free choice).
  q       share of null tokens (edges drawn from the manuscript margins, same euphonic choice).
  sheet   letter-to-class key re-drawn on every folded sheet.
  trans   letters scrambled within each page before writing (a transposition key; limiting case).
Rate = (1 - q) H(F class, L class) over message tokens: plaintext bits kept per token, round 1's
definition (an upper bound on true information, since language is redundant).

Fit statistics, page-excess (round 1's null: permute the free member inside page x condition), block-weighted:
  F1  I(F[i+1]; F[i] | L[i])     L1  I(L[i]; L[i+1] | F[i+1])     T  I(L[i]; F[i+1])
  F1s F1 with the sheet added to the condition (sees sheet keys)
  O1  I(F[i]; L[i+1] | L[i], F[i+1]), null inside sheet x condition (the outer pair crypt1 edge 1 sees)
crypt1 at edge 1 is run on realised words for the frontier points only (r2_edge_crypt1).

MATCH RULE, fixed before looking at the manuscript's values: on a half, a construction matches if
  F1, F1s, L1, O1 <= manuscript + max(3 sd, 25% of manuscript), and |T - T_ms| <= 25% of T_ms.
Frontier = largest rate among matching constructions, per language, chosen on half 0, re-checked on half 1.
PREDICTIONS: un-transposed letter ciphers reach the manuscript's F1 only with heavy folding or nulls,
so their frontier lies well below the 6.5 bits per token of round 1's E3 (guess: 1-3 bits); transposed
ciphers match at any rate the inventory allows, which would mean local statistics cannot bound the channel.
Run: python -m investigation.r2_edge_frontier [quick]
"""
import itertools
import sys
from collections import Counter

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation import r2_edge_lib as E
from investigation.common import natural_text, save, voynich

LANGS = ["la_pliny", "it_dante", "de_herbarium", "en_culpeper_herbal"]
STATS = ("F1", "F1s", "L1", "O1", "T")


def trip(t, s, rows):
    r, i = E.slots(t, 1, rows)
    F0, F1, L0, L1 = t.F[r, i], t.F[r, i + 1], t.L[r, i], t.L[r, i + 1]
    return r, {"F1": (F0, F1, L0), "F1s": (F0, F1, L0 + 20 * t.sheet[r]), "L1": (L1, L0, F1),
               "O1": (F0, L1, L0 * 20 + F1), "T": (L0, F1, 0 * L0)}[s]


def excess(t, s, rows, rng, reps=10):
    r, (x, y, z) = trip(t, s, rows)
    z = np.unique(z, return_inverse=True)[1]
    unit = t.sheet[r] if s == "O1" else t.page[r]
    g = unit * 100000 + z
    obs = E.mi(x, y, z)
    null = np.array([E.mi(x[E.page_shuffle(g, rng)], y, z) for _ in range(reps)])
    return np.array([obs - null.mean(), null.std(ddof=1)])


def stats(t, rows, rng):
    return {s: [round(float(v), 1) for v in E.by_block(t, lambda r: excess(t, s, r & rows, rng))] for s in STATS}


def taste(t, rows):
    r, (x, y, _) = trip(t, "T", rows)
    c = np.zeros((E.NL + 1, E.NF + 1)) + 0.5
    np.add.at(c, (x, y), 1)
    return np.log(c * c.sum() / c.sum(1, keepdims=True) / c.sum(0, keepdims=True))


def cipher(t, text, kF, kL, beta, q, sheet, trans, G, seed=1):
    rng = np.random.default_rng(seed)
    pF = np.bincount(t.F[t.mask], minlength=E.NF + 1)[:E.NF].astype(float)
    pL = np.bincount(t.L[t.mask], minlength=E.NL + 1)[:E.NL].astype(float)
    letters = lib.latin_letters(text)
    rank = {x: i for i, (x, _) in enumerate(Counter(letters).most_common())}
    ntok = int(t.mask.sum())
    null = rng.random(ntok) < q
    m = int((~null).sum())
    a = np.array([rank[x] for x in letters[:2 * m]]).reshape(-1, 2)
    tok_sheet, tok_page = np.repeat(t.sheet, t.n), np.repeat(t.page, t.n)
    slots_ = np.nonzero(~null)[0]
    if trans:  # scramble the pairs among the message slots of each page
        for p in np.unique(tok_page[slots_]):
            k = np.nonzero(tok_page[slots_] == p)[0]
            a[k] = a[rng.permutation(k)]
    keys = {s: (rng.permutation(64) if sheet else np.arange(64)) for s in np.unique(tok_sheet)}
    cF, cL = np.full(ntok, -1), np.full(ntok, -1)
    for j, s in enumerate(slots_):
        k = keys[tok_sheet[s]]
        cF[s], cL[s] = k[a[j, 0]] % kF, k[a[j, 1]] % kL
    rate = (1 - null.mean()) * H(Counter(zip(cF[slots_], cL[slots_])))
    gF, gL = np.arange(E.NF), np.arange(E.NL)
    F, L, prev, j = np.zeros(ntok, int), np.zeros(ntok, int), None, 0
    starts = set(np.cumsum(t.n)[:-1].tolist()) | {0}
    for s in range(ntok):
        if s in starts:
            prev = None
        okF = gF if cF[s] < 0 else gF[gF % kF == cF[s]]
        w = pF[okF] * (np.exp(beta * G[prev, okF]) if prev is not None else 1)
        F[s] = okF[rng.choice(len(okF), p=w / w.sum())] if len(okF) > 1 else okF[0]
        okL = gL if cL[s] < 0 else gL[gL % kL == cL[s]]
        L[s] = okL[rng.choice(len(okL), p=pL[okL] / pL[okL].sum())] if len(okL) > 1 else okL[0]
        prev = L[s]
    Fa, La = np.zeros(t.shape, int), np.zeros(t.shape, int)
    Fa[t.mask], La[t.mask] = F, L
    return E.from_codes(t, Fa, La), rate


def H(c):
    p = np.array(list(c.values()), float)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def match(s, ms):
    ok = all(s[k][0] <= ms[k][0] + max(3 * ms[k][1], 0.25 * abs(ms[k][0])) for k in ("F1", "F1s", "L1", "O1"))
    return bool(ok and abs(s["T"][0] - ms["T"][0]) <= 0.25 * ms["T"][0])


GRID = [dict(kF=kF, kL=kL, beta=b, q=q, sheet=sh, trans=False)
        for (kF, kL), b, q, sh in itertools.product(
            [(16, 8), (8, 8), (8, 4), (4, 4), (4, 2), (2, 2), (2, 1)], [1, 2], [0, 0.6], [False, True])]
GRID += [dict(kF=16, kL=8, beta=0, q=q, sheet=sh, trans=False) for q in (0, 0.6) for sh in (False, True)]
GRID += [dict(kF=kF, kL=kL, beta=2, q=0, sheet=False, trans=True) for kF, kL in [(16, 8), (8, 4), (4, 2)]]

if __name__ == "__main__":
    quick = "quick" in sys.argv
    rng = np.random.default_rng(2)
    t = E.Text(voynich("ZL"))
    half = E.sheet_half(t)
    rows = [half == 0, half == 1]
    G = taste(t, rows[0])
    res = {"ZL": [stats(t, r, rng) for r in rows], "IT": [stats(E.Text(voynich("IT")), r, rng) for r in rows]}
    print("ZL tune", res["ZL"][0], "\nIT tune", res["IT"][0], flush=True)
    langs = LANGS[:1] if quick else LANGS
    grid = GRID[::9] if quick else GRID
    for lang in langs:
        text = natural_text(lang)
        rows_out = []
        for c in grid:
            ct, rate = cipher(t, text, G=G, **c)
            s0 = stats(ct, rows[0], rng)
            rows_out.append({**c, "rate": round(rate, 2), "tune": s0, "match_tune": match(s0, res["ZL"][0])})
        ok = [r for r in rows_out if r["match_tune"]]
        best = {}
        for tr in (False, True):
            cand = [r for r in ok if r["trans"] == tr]
            if cand:
                b = max(cand, key=lambda r: r["rate"])
                ct, _ = cipher(t, text, G=G, **{k: b[k] for k in ("kF", "kL", "beta", "q", "sheet", "trans")}, seed=7)
                b["held"] = stats(ct, rows[1], rng)
                b["match_held"] = match(b["held"], res["ZL"][1])
                b["match_held_IT"] = match(b["held"], res["IT"][1])
                best["trans" if tr else "plain"] = b
        res[lang] = {"grid": rows_out, "best": best}
        print(lang, "matching on tune:", len(ok), "of", len(rows_out), flush=True)
        for k, b in best.items():
            print("  best", k, {x: b[x] for x in ("kF", "kL", "beta", "q", "sheet", "rate", "tune", "held", "match_held", "match_held_IT")}, flush=True)
    res["held_ms"] = {"ZL": res["ZL"][1], "IT": res["IT"][1]}
    save("r2_edge_frontier" + ("_quick" if quick else ""), res)
