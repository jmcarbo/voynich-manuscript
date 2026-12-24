"""Reviewer spot checks, each with its own code.
 1 ling-3 / crypt5 / prod-6: identical neighbours over the page bag at distance 1-3, every hand x section with
   enough text, both editions; and without the five most repeated words.
 2 prod-3: slope of line width on next first-word length with rough ink widths instead of EVA letters, and a
   within-page permutation p; also slope on the FIRST word's length two lines down (should be 0).
 3 seman-3: late herbal sheets against main herbal and pharma, whole-vocabulary and glyph-level match rates.
 4 codex-2: f115r lines 1-12, whole-word unigram likelihood under Hand 2 bio, Hand 2 herbal, Hand 3 stars.
"""
from collections import Counter, defaultdict

import numpy as np

from investigation.common import save, voynich, words
from investigation.r1_prod_edges import segments

out = {}; rng = np.random.default_rng(2)
S = {"HerbA h1": dict(L="A", H="1", I="H"), "Pharma h1": dict(L="A", H="1", I="P"), "HerbB h2": dict(L="B", H="2", I="H"), "Bio h2": dict(L="B", H="2", I="B"), "Stars h3": dict(L="B", H="3", I="S")}


def repeats(L, drop=()):
    pg = defaultdict(list)
    for x in L: pg[x.page].append(x)
    T = np.zeros((len(pg), 6))
    for r, xs in enumerate(pg.values()):
        c = Counter(w for x in xs for w in x.words if w not in drop); n = sum(len(x.words) for x in xs); q = sum(v * (v - 1) for v in c.values()) / (n * (n - 1))
        for k in (1, 2, 3):
            P = [(a, b) for x in xs if x.clean for a, b in zip(x.words, x.words[k:])]
            T[r, k - 1] = sum(a == b and a not in drop for a, b in P); T[r, k + 2] = q * len(P)
    b = rng.integers(0, len(T), (1000, len(T))); B = T[b].sum(1); s = T.sum(0); return [[round(float(s[k] / s[k + 3]), 2), *np.percentile(B[:, k] / B[:, k + 3], [2.5, 97.5]).round(2).tolist(), int(s[k])] for k in range(3)]


for ed in ("ZL", "IT"):
    for n, w in S.items():
        L = voynich(ed, **w); r = repeats(L); c = Counter(a for x in L if x.clean for a, b in zip(x.words, x.words[1:]) if a == b); d = [w for w, _ in c.most_common(5)]
        out[f"repeat {ed} {n}"] = dict(lag123=r, without_top5=repeats(L, d)[0], top5=c.most_common(5)); print(ed, n, out[f"repeat {ed} {n}"])

INK = {"i": .5, "e": .7, "n": .8, "m": 1.4, "h": 1.0, "c": .7, "s": .9, "k": 1.4, "t": 1.4, "p": 1.7, "f": 1.6, "o": .9, "a": .9, "y": .9, "d": .9, "l": .9, "r": .8, "q": .9}
for ed in ("ZL", "IT"):
    seg = segments(ed)
    for name, W in (("EVA", lambda w: len(w)), ("ink", lambda w: sum(INK.get(c, 1) for c in w))):
        for tag, off in (("next line", 1), ("two lines on", 2)):
            for sub in ("all", "A", "B"):
                g = defaultdict(list)
                for i in range(len(seg) - off):
                    x, y = seg[i], seg[i + off]
                    if x.clean and y.clean and x.start and x.end and y.start and x.para == y.para and x.meta["edge"] == "break" and (sub == "all" or x.meta.get("L") == sub): g[x.page].append((sum(map(W, x.words)) + .8 * (len(x.words) - 1), W(y.words[0])))
                D = []
                for v in g.values():
                    a = np.array(v)
                    if len(a) < 4: continue
                    a = a[abs(a[:, 0] - np.median(a[:, 0])) < .25 * np.median(a[:, 0])]
                    if len(a) >= 4: D.append(a - a.mean(0))
                num = np.array([(a[:, 0] * a[:, 1]).sum() for a in D]); den = np.array([(a[:, 1] ** 2).sum() for a in D]); b = rng.integers(0, len(D), (1000, len(D)))
                nul = [sum((rng.permutation(a[:, 0]) * a[:, 1]).sum() for a in D) / den.sum() for _ in range(300)]; o = num.sum() / den.sum()
                out[f"slope {ed} {name} {tag} {sub}"] = [round(float(o), 3), *np.percentile(num[b].sum(1) / den[b].sum(1), [2.5, 97.5]).round(3).tolist(), "perm p two-sided", round(float((1 + sum(abs(z) >= abs(o) for z in nul)) / 301), 3), sum(map(len, D))]
                print(f"slope {ed} {name} {tag} {sub}", out[f"slope {ed} {name} {tag} {sub}"])

for ed in ("ZL", "IT"):
    G = defaultdict(list)
    for x in voynich(ed, L="A", H="1"): G[x.meta["I"], x.meta["Q"], x.meta["B"]] += x.words[1:-1]
    late = [k for k in G if k[0] == "H" and k[1] in "OPQ"]; main = [k for k in G if k[0] == "H" and k not in late]; ph = [k for k in G if k[0] == "P"]
    for mode in ("word", "glyph"):
        U = {k: Counter(v) if mode == "word" else Counter(s[i:i + 2] for w in v for s in ["^" + w + "$"] for i in range(len(s) - 1)) for k, v in G.items() if len(v) >= 40}
        ks = sorted(set().union(*U.values())); t = np.array([sum(c[k] for c in U.values()) for k in ks], float); t /= t.sum(); V = {k: (np.array([c[x] for x in ks], float) / sum(c.values()) - t) / np.sqrt(np.maximum(t, 1e-4)) for k, c in U.items()}
        m = lambda A, B: np.mean([V[a] @ V[b] for a in A for b in B if a[1:] != b[1:]])
        r = {str(k[1:]): (round(float(m([k], main)), 3), round(float(m([k], ph)), 3), len(G[k])) for k in late}; r["main x main"] = round(float(m(main, main)), 3); r["pharma x pharma"] = round(float(m(ph, ph)), 3); r["main x pharma"] = round(float(m(main, ph)), 3)
        r["main sheets nearer pharma"] = f"{sum(m([k], ph) > m([k], main) for k in main)}/{len(main)}"; out[f"late herbal {ed} {mode} (to main, to pharma, n)"] = r; print(ed, mode, r)

for ed in ("ZL", "IT"):
    V = voynich(ed); top = words([x for x in V if x.page == "f115r"][:12]); rest = words([x for x in V if x.page == "f115r"][12:]); pools = {"bio h2": words(voynich(ed, H="2", I="B")), "herb h2": words(voynich(ed, H="2", I="H")), "stars h3 (no f115)": words([x for x in voynich(ed, H="3", I="S", L="B") if x.page not in ("f115r", "f115v", "f104r", "f104v")])}; m = min(map(len, pools.values()))
    r = {}
    for k, p in pools.items():
        z = []
        for _ in range(20):
            c = Counter(p[i] for i in rng.permutation(len(p))[:m]); f = lambda ws: np.mean([np.log2((c[w] + .2) / (m + .2 * 8000)) for w in ws]); z.append((f(top), f(rest)))
        r[k] = np.mean(z, 0).round(3).tolist()
    out[f"f115r {ed} bits/word (1-12, 13-)"] = r; print(ed, r)
save("r1_review_stats_misc", out)
