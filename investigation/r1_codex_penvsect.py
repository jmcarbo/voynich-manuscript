"""Pen or section: which one predicts word-building? Follow-up to r1_codex_hands.

Predictions: independent improvisers (G) or one private key per scribe (some C): same pen,
different section is CLOSER than same section, different pen. Shared exemplar, language, key,
table, or copying from neighbouring pages (N,K,C,S,T): the reverse.
Distance: Jensen-Shannon of glyph bigrams between samples of 150 tokens drawn from one page (or
page pair of a sheet) against another sheet. Intervals: bootstrap over sheets. All cells use
Currier B so that A/B never enters. Hands from Davis via the IVTFF headers.
Also: f115r lines 1-12 (Hand 2) on an axis trained WITHOUT the balneological pages, i.e.
Hand 2 herbal + f85-86 versus Hand 3 stars.
"""
import sys, io, contextlib
import numpy as np
from collections import defaultdict
from investigation.common import *
with contextlib.redirect_stdout(io.StringIO()):
    import importlib.util, pathlib
    src = pathlib.Path(__file__).with_name("r1_codex_hands.py").read_text().rsplit("\nmain()", 1)[0]
    exec(compile(src, "r1_codex_hands", "exec"))

def cells(ed):
    c = defaultdict(lambda: defaultdict(list))
    for x in voynich(ed):
        m = x.meta
        if m.get("L") != "B" or x.page in ("f115r", "fRos"): continue
        sec = {"H": "herbal", "B": "bio", "S": "stars", "T": "bio" if x.page == "f76r" else "text", "C": "text"}[m["I"]]
        c[m["H"], sec][m["Q"], m["B"]] += x.words
    return {k: {s: w for s, w in v.items() if len(w) >= 80} for k, v in c.items()}

def main2():
    out = {}
    for ed in ("ZL", "IT"):
        rng = np.random.default_rng(3); C = cells(ed); n = 80; r = {}
        draw = lambda w: [w[i] for i in rng.permutation(len(w))[:n]]
        D = {}
        S = [(k, s) for k in C for s in C[k]]
        for i, a in enumerate(S):
            for b in S[i + 1:]:
                D[a, b] = D[b, a] = np.mean([dist(draw(C[a[0]][a[1]]), draw(C[b[0]][b[1]])) for _ in range(8)])
        def mean(k1, k2, s1, s2):
            v = [D[(k1, a), (k2, b)] for a in s1 for b in s2 if (k1, a) != (k2, b) and a != b]
            return np.mean(v) if v else np.nan
        keys = sorted(C); r["sheets"] = {f"{k}": len(C[k]) for k in keys}
        def est(k1, k2):
            s1, s2 = list(C[k1]), list(C[k2]); bs = []
            for _ in range(500):
                a = [s1[i] for i in rng.integers(len(s1), size=len(s1))]; b = a if k1 == k2 else [s2[i] for i in rng.integers(len(s2), size=len(s2))]
                bs.append(mean(k1, k2, a, b))
            return [round(float(mean(k1, k2, s1, s2)), 4), *[round(float(x), 4) for x in np.nanpercentile(bs, [2.5, 97.5])]]
        for k1, k2 in [(("2", "herbal"),) * 2, (("2", "bio"),) * 2, (("3", "stars"),) * 2, (("2", "herbal"), ("2", "bio")), (("2", "herbal"), ("2", "text")), (("2", "text"), ("2", "bio")),
                       (("2", "herbal"), ("3", "herbal")), (("2", "herbal"), ("5", "herbal")), (("3", "herbal"), ("3", "stars")), (("3", "herbal"), ("5", "herbal")), (("2", "text"), ("3", "stars")), (("2", "bio"), ("3", "stars"))]:
            if k1 in C and k2 in C: r[f"{k1[0]}-{k1[1]} v {k2[0]}-{k2[1]}"] = est(k1, k2)
        V = voynich(ed); p = [x for x in V if x.page == "f115r"]
        h2 = [x for x in V if x.meta["H"] == "2" and (x.meta["I"] == "H" or x.page[:3] in ("f85", "f86"))]
        r["axis_hand2_nonbio_vs_hand3_stars"] = axis(h2, voynich(ed, I="S", H="3", L="B"), {"f115r_1-12_hand2": p[:12], "f115r_13-_hand3": p[12:], "bio_hand2": voynich(ed, I="B", H="2"),
             "herbal_hand3": voynich(ed, I="H", H="3", L="B"), "herbal_hand5": voynich(ed, I="H", H="5")}, rng)
        out[ed] = r
        print(ed); [print(" ", k, v) for k, v in r.items() if k[:4] != "axis"]; [print("   ", k, v) for k, v in r["axis_hand2_nonbio_vs_hand3_stars"].items()]
    save("r1_codex_penvsect", out)
main2()
