"""Line starts read down the page: does the first glyph of a line depend on the first glyph of the line above?

ORIGIN: unplanned. r3_breaks_anatomy tried other reading orders and r3_breaks_map found strong cells. All sheets have been
seen, so this file adds what can still fail: matching on the line's number in its paragraph, distances 2-4, other columns,
each hand, each half of the sheets, and texts of other origin. v12 and v13 are NOT message-free nulls here: v12's code
has a fitted kernel from the line above.
Statistic: number of times a line and the line k below it (same paragraph, neither paragraph-first) start with the same
class; ratio to its mean when line starts are permuted among lines of the same page and the same bin of line number
(2, 3, 4-5, 6-8, 9+), and z. MI = plug-in information between the two starts minus the permuted mean, bits per line.
Columns: first word; second word; last word (its last glyph).
PREDICTIONS. Text poured into lines (any prose, Naibbe): ratio 1 at every distance in every column. A writer who looks at
or remembers the start of the line above: ratio far from 1 at distance 1 only, or a fading alternation. Markov check:
the ratio at distance 2 against the square of the distance-1 table.
Run: python -m investigation.r3_breaks_column
"""
import json
import warnings

import numpy as np

from investigation import common as c
from investigation import r3_breaks_lib as B

warnings.filterwarnings("ignore")
C = B.CLASSES; NC = len(C); BIN = lambda k: 0 if k == 1 else 1 if k == 2 else 2 if k < 5 else 3 if k < 8 else 4


def natural_classes(words):
    """Ten classes of first letters of similar sizes to the manuscript's: the nine commonest and the rest."""
    from collections import Counter
    top = [x for x, _ in Counter(w[0] for w in words).most_common(NC - 1)]
    return lambda w: top.index(w[0]) if w[0] in top else NC - 1


def columns(rows, first, last):
    """rows: (page, sheet, block, para, line number in paragraph, words). Returns arrays."""
    pg = {}; out = []
    for p, s, b, q, k, w in rows:
        out.append((pg.setdefault(p, len(pg)), s, b, q, k, first(w[0]) if w[0] else -1, first(w[1]) if len(w) > 2 and w[1] else -1, last(w[-1]) if len(w) > 1 and w[-1] else -1))
    return out


def test(col, which, lag, keep=lambda r: True, reps=400, seed=1):
    rng = np.random.default_rng(seed); r = [x for x in col if x[4] > 0 and keep(x)]
    if not r: return None
    p, q, k, f = (np.array([x[i] for x in r]) for i in (0, 3, 4, which)); at = {(a, b): i for i, (a, b) in enumerate(zip(q, k))}
    pr = np.array([(i, at[a, b + lag]) for (a, b), i in at.items() if (a, b + lag) in at and f[i] >= 0 and f[at[a, b + lag]] >= 0])
    if len(pr) < 50: return None
    g = p * 10 + np.array([BIN(x) for x in k]); g = np.where(f < 0, -1 - np.arange(len(f)), g)
    n = np.zeros((reps + 1, NC, NC))
    for j in range(reps + 1):
        h = f
        if j:
            a = np.argsort(g, kind="stable"); b = np.lexsort((rng.random(len(g)), g)); h = np.empty_like(f); h[a] = f[b]
        np.add.at(n[j], (h[pr[:, 0]], h[pr[:, 1]]), 1)
    d = n.trace(axis1=1, axis2=2)
    P = n / len(pr); mi = np.nansum(np.where(P > 0, P * np.log2(P / (P.sum(2, keepdims=True) * P.sum(1, keepdims=True))), 0), (1, 2))
    return {"pairs": len(pr), "same": int(d[0]), "expected": round(float(d[1:].mean()), 1), "ratio": round(float(d[0] / d[1:].mean()), 2), "z": round(float((d[0] - d[1:].mean()) / d[1:].std()), 1),
            "MI excess bits, z": [round(float(mi[0] - mi[1:].mean()), 3), round(float((mi[0] - mi[1:].mean()) / mi[1:].std()), 1)], "_n": n}


def ms(ed):
    out, q, k = [], 0, 0; prev = None
    for r in B.rows(ed):
        w = [x for p in r.parts for x in p]
        if not w or "=" in r.tag[0]: prev = None; continue
        if prev is None or r.start or prev.end or prev.page != r.page or prev.index + 1 != r.index:
            q += 1; k = 0 if (r.start or prev is None or prev.end or prev.page != r.page) else 1
        else: k += 1
        out.append((r.page, r.sheet, r.block, q, k, w)); prev = r
    return out


def poured(lines):
    out, k, q = [], 0, None
    for x in lines:
        k = 0 if x.para != q else k + 1; q = x.para
        out.append((x.page, f"{x.meta.get('Q')}{x.meta.get('B')}", B.block(x.meta), q, k, x.words))
    return out


def main():
    out = {}; first, last = lambda w: C.index(B.cls(w)), lambda w: "ynrlmos*".index(B.last(w))
    strip = lambda d: {k: v for k, v in d.items() if k != "_n"} if d else None
    for ed in ("ZL", "IT"):
        col = columns(ms(ed), first, last); o = out[ed] = {}
        for lag in (1, 2, 3, 4): o[f"first word, distance {lag}"] = strip(test(col, 5, lag))
        for nm, w in (("second word", 6), ("last glyph of last word", 7)): o[f"{nm}, distance 1"] = strip(test(col, w, 1))
        for b in ("A1", "B2", "B3", "Bx"): o[f"first word, {b}"] = strip(test(col, 5, 1, lambda r: r[2] == b))
        sh = sorted({r[1] for r in col}); half = {s: i % 2 for i, s in enumerate(sh)}
        for h in (0, 1): o[f"first word, sheets half {h}"] = strip(test(col, 5, 1, lambda r: half[r[1]] == h))
        o["first word, only lines 4 and later"] = strip(test([r for r in col if r[4] >= 3], 5, 1))
        n1, n2 = test(col, 5, 1)["_n"], test(col, 5, 2)["_n"]; e, sd = n1[1:].mean(0), np.sqrt(np.maximum(n1[1:].var(0), .25 * n1[1:].mean(0)))
        o["table, obs/exp (row = line above)"] = {C[i]: {C[j]: f"{int(n1[0][i, j])}/{e[i, j]:.0f}" for j in range(NC) if e[i, j] >= 5} for i in range(NC)}
        T = n1[0] / np.maximum(n1[0].sum(1, keepdims=True), 1); pred = (n2[0].sum(1)[:, None] * (T @ T)).trace()
        o["same class at distance 2: observed, first-order chain, permuted"] = [int(n2[0].trace()), round(float(pred), 1), round(float(n2[1:].mean(0).trace()), 1)]
        print(ed, *[f"\n   {k}: {v}" for k, v in o.items()], flush=True)
    con = {}
    for nm in c.natural_names():
        ws = c.tokens(c.natural_text(nm))
        if len(ws) < 15000: continue
        L = c.wrap(ws); fc = natural_classes(ws); con[nm] = test(columns(poured(L), fc, lambda w: 0), 5, 1, reps=150)
    for nm in ("naibbe_pliny", "timm", "v12", "v13"):
        con[nm] = test(columns(poured(c.generated(nm)), first, last), 5, 1, reps=150)
    con = {k: strip(v) for k, v in con.items() if v}; out["controls, first word, distance 1"] = con
    for k, v in con.items(): print("  ", k, v)
    nat = np.array([v["z"] for k, v in con.items() if k in c.natural_names()]); mz = np.array([v["ratio"] for k, v in con.items() if k in c.natural_names()])
    out["natural texts: n, z range, ratio range"] = [len(nat), float(nat.min()), float(nat.max()), float(mz.min()), float(mz.max())]; print(out["natural texts: n, z range, ratio range"])
    c.save("r3_breaks_column", json.loads(json.dumps(out, default=float)))


if __name__ == "__main__":
    main()
