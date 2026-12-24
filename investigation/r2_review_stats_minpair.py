"""Reviewer check of the sh- then q- rule by minimal pairs, no fitted null at all. For words shX and chX with the SAME tail X
(shedy / chedy ...), in the same hand block, is the next word more often q-? Cochran-Mantel-Haenszel over tail x block,
touching glyphs and word shape held exactly. Also the word BEFORE (is the previous word q- more often?). Sheet bootstrap."""
import re
from collections import defaultdict
import numpy as np
from investigation.common import voynich, generated, Line
from investigation.r1_crypt_lib import glyphs as G
def grp(m):
    L, H, I = m.get("L"), m.get("H"), m.get("I")
    if L == "A" and H == "1": return "A1herbal" if I == "H" else "A1other*"
    if L == "B" and H == "2": return "B2bio" if I == "B" else "B2other*"
    if L == "B" and H == "3" and I == "S": return "B3stars"
    if L == "B": return "Bother*"
def data(src):
    out = []
    for x in src:
        g = grp(x.meta)
        if not g or not x.clean: continue
        w = [G(v) for v in x.words]
        for i, v in enumerate(w):
            if v[0] in ("sh", "ch") and len(v) > 1:
                pos = min(i, 3)
                if i + 1 < len(w): out.append((g, x.meta["Q"] + x.meta["B"], "next", "".join(v[1:]), pos, v[0] == "sh", w[i + 1][0] == "q"))
                if i > 0: out.append((g, x.meta["Q"] + x.meta["B"], "prev", "".join(v[1:]), pos, v[0] == "sh", w[i - 1][0] == "q"))
    return out
def cmh(rows):
    T = defaultdict(lambda: np.zeros((2, 2)))
    for g, _, _, X, pos, s, q in rows: T[g, X, pos][int(s), int(q)] += 1
    num = den = a = e = v = 0
    for t in T.values():
        n = t.sum(); r1, c1 = t[1].sum(), t[:, 1].sum()
        if n < 2 or r1 in (0, n) or c1 in (0, n): continue
        num += t[1, 1] * t[0, 0] / n; den += t[1, 0] * t[0, 1] / n; a += t[1, 1]; e += r1 * c1 / n; v += r1 * (n - r1) * c1 * (n - c1) / (n * n * (n - 1))
    return num / max(den, 1e-9), (a - e) / np.sqrt(max(v, 1e-9)), a, e
rng = np.random.default_rng(1)
for name, src in (("ZL", voynich("ZL")), ("IT", voynich("IT")), ("v12", [Line(x.page, x.para, y.words, x.start, x.end, x.meta, x.clean) for x, y in zip(voynich(), generated("v12"))])):
    D = data(src)
    for side in ("next", "prev"):
        for lab, f in (("all", lambda g: True), ("unused by discovery", lambda g: g.endswith("*")), ("Currier A", lambda g: g[0] == "A"), ("Bio", lambda g: g == "B2bio"), ("Stars", lambda g: g == "B3stars")):
            R = [r for r in D if r[2] == side and f(r[0])]; o = cmh(R); by = defaultdict(list)
            for r in R: by[r[1]].append(r)
            k = list(by); bs = [cmh([r for j in rng.integers(len(k), size=len(k)) for r in by[k[j]]])[0] for _ in range(100)]
            print(f"{name:4s} {side} {lab:20s} OR {o[0]:.2f} [{np.percentile(bs,2.5):.2f},{np.percentile(bs,97.5):.2f}] z {o[1]:.1f} obs {o[2]:.0f} exp {o[3]:.0f}", flush=True)
