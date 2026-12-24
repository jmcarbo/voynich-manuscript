"""Joined contest, side check: what does every cell of the family miss in the manuscript?

r3_contest_sharp ms: with 10 tuned habits both no message and Eh@1.0 stay about 15 text-sds short on three statistics
that were never in the contest: word-length correlation of neighbours, information between neighbouring middles, and between
two glyphs before and after a space. Question: is that a link between NEIGHBOURS, or only pages and sections with different
average words, or the known edge rules acting on length?
Test: middle length (glyph units between first and last glyph) of word i and of word i+d in one segment, d = 1..4.
 raw correlation; excess over a null that shuffles middles among words with the same page, first glyph, last glyph and place
 (start / inside / end of segment). The null keeps page style, both edges and so every edge rule. 200 shuffles.
 The same for v12 and Timm (no message), Naibbe (message), one no-message text of the fitted family.
RULE: a neighbour link if excess at d=1 has z >= 4 in ZL and IT, in at least 2 of the 3 Currier B blocks, and exceeds d=3.
Exploratory: prompted by the misfit just seen.
"""
import json
import sys

import numpy as np

from investigation import common as c
from investigation import r3_contest_lib as X
from investigation.r1_prod_edges import segments
from investigation.r2_contest_lib import FRAMES, U
from investigation.r3_contest_outside import outside


def arrays(segs):
    key = lambda x: (x.meta.get("H"), x.meta.get("L"), x.meta.get("I")); rows = []; pg = {}
    for s, x in enumerate(segs):
        if x.clean and key(x) in FRAMES["B"]:
            for j, w in enumerate(x.words):
                g = U.findall(w); rows.append((s, FRAMES["B"].index(key(x)), pg.setdefault(x.page, len(pg)), hash(g[0]) % 9973, hash(g[-1]) % 9973, 0 if j == 0 else 2 if j == len(x.words) - 1 else 1, max(len(g) - 2, 0)))
    return np.array(rows)


def test(a, rng, B=200):
    seg, st, m = a[:, 0], a[:, 1], a[:, 6].astype(float); k = np.unique(a[:, 2:6], axis=0, return_inverse=True)[1].ravel(); o = np.argsort(k, kind="stable"); out = {}
    P = {d: np.where(seg[:-d] == seg[d:])[0] for d in (1, 2, 3, 4)}; mb = {b: st == b for b in range(3)}
    cor = lambda m, i, d: np.corrcoef(m[i], m[i + d])[0, 1]; G = [(f"d{d}", P[d], d) for d in P] + [(f"d1 block{b}", P[1][mb[b][P[1]]], 1) for b in mb]
    obs = {n: cor(m, i, d) for n, i, d in G}; nul = {n: [] for n in obs}
    for _ in range(B):
        r = np.argsort(k + rng.random(len(k)) * .999, kind="stable"); s = np.empty_like(m); s[o] = m[r]
        for n, i, d in G:
            nul[n].append(cor(s, i, d))
    return {n: dict(raw=round(float(obs[n]), 3), excess=round(float(obs[n] - np.mean(nul[n])), 3), z=round(float((obs[n] - np.mean(nul[n])) / np.std(nul[n])), 1)) for n in obs}


if __name__ == "__main__":
    rng = np.random.default_rng(3); src = {"ZL": lambda: segments("ZL"), "IT": lambda: segments("IT"), "V12": lambda: outside("V12"), "TIMM": lambda: outside("TIMM"), "NAIBBE": lambda: outside("NAIBBE")}; res = {}
    for n, f in src.items():
        res[n] = test(arrays(f()), rng); print(n, res[n], flush=True)
    # guard: a wrongly split word leaves two short neighbours. Keep only pairs of words with at least 4 glyph units each.
    for n in ("ZL", "IT"):
        a = arrays(src[n]()); a = a.copy(); short = a[:, 6] < 2; a[short, 0] = -np.arange(1, short.sum() + 1); res[n + " long words only"] = test(a, rng); print(n, "long words only", res[n + " long words only"], flush=True)
    from investigation import r3_contest_run as R
    C = R.corpus(); M = json.loads((X.OUT / "ms_ZL0.json").read_text())["cells"]; w = iter(C.make(np.array(M["none"]["theta"]), X.CELL["none"], 77))
    order = [i for i in range(C.N)]; seg = C.f["seg"]; g = [U.findall(C.types[j]) for j in w]; H = lambda i: 0 if C.f["st"][i] else 2 if C.f["en"][i] else 1
    a = np.array([(seg[i], C.f["str"][i], C.f["page"][i], C.a["A"][0] * 0 + hash(g[i][0]) % 9973, hash(g[i][-1]) % 9973, H(i), max(len(g[i]) - 2, 0)) for i in order]); a = a[C.f["clean"] == 1]
    res["family none"] = test(a, rng); print("family none", res["family none"]); (X.OUT / "middle.json").write_text(json.dumps(res))
