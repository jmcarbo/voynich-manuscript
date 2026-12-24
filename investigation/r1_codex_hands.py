"""When the pen changes hands, do the words change with it?

Facts used (Davis 2020/2022): folio 115r lines 1-12 are in Hand 2, the rest of the page and
of its quire in Hand 3. Hand 3 also wrote f58 (header: Currier A) and herbal pages f94-95.
Predictions, fixed before running
 G  several improvisers: each has a private style, so the words switch at f115r.13 and
    Hand 2's lines there look like Hand 2 elsewhere. Volunteers' gibberish calibrates this.
 S  hands copying words from the page or stack in view: words follow the neighbours, so
    lines 1-12 look like the quire. Starting a page may import Hand 2's own habits.
 N,C,K,T  scribes sharing one exemplar, key or table: words follow the section, not the pen.
    A private dialect or a private key per scribe would predict a switch, as under G.
So a switch would favour G (or private keys); no switch disfavours independent improvisers
only. It cannot tell a shared message from a shared procedure.
Statistic 1: per-token log-likelihood ratio, stars (Hand 3) minus balneological (Hand 2), from
glyph trigrams, equal training sizes, whole sheets held out; ~12-line blocks.
Statistic 2: glyph-bigram distance between the first 12 lines and the rest of each page of
the quire, no labels used. Rank of f115r among 23 pages. Same for poured readable texts.
Four labelled axes and two distances are examined: treat single small p with care.
"""
import re
import numpy as np
from collections import Counter, defaultdict
from investigation.common import *

UN = {"cth": "T", "ckh": "K", "cph": "P", "cfh": "F", "ch": "C", "sh": "S"}
def g(w):
    for a, b in UN.items(): w = w.replace(a, b)
    return "^" + w + "$"
def grams(ws, n):
    c = Counter()
    for w in ws:
        s = "^" * (n - 2) + g(w)
        for i in range(len(s) - n + 1): c[s[i:i + n]] += 1
    return c

class LM:
    """Witten-Bell style interpolated trigram model of glyphs inside a token."""
    def __init__(s, ws):
        s.c = {n: grams(ws, n) for n in (1, 2, 3)}
        s.ctx = {n: Counter() for n in (2, 3)}; s.typ = {n: Counter() for n in (2, 3)}
        for n in (2, 3):
            for k, v in s.c[n].items(): s.ctx[n][k[:-1]] += v; s.typ[n][k[:-1]] += 1
        s.N = sum(s.c[1].values()); s.V = 40
    def p(s, k):
        q = (s.c[1][k[-1]] + .5) / (s.N + .5 * s.V)
        for n in (2, 3):
            h = k[-n:-1]; q = (s.c[n][k[-n:]] + (s.typ[n][h] + 1) * q) / (s.ctx[n][h] + s.typ[n][h] + 1)
        return q
    def ll(s, w):
        x = "^" + g(w); return sum(np.log(s.p(x[i:i + 3])) for i in range(len(x) - 2))

def block(lines, k=12):
    """k-line blocks inside a page; a remainder under k/2 lines joins the last block"""
    by = defaultdict(list)
    for x in lines: by[x.page].append(x)
    out = []
    for p, xs in by.items():
        cut = list(range(0, len(xs), k))
        if len(cut) > 1 and len(xs) - cut[-1] < k / 2: cut.pop()
        out += [xs[a:b] for a, b in zip(cut, cut[1:] + [len(xs)])]
    return [b for b in out if len(words(b)) >= 40]

def balanced(a, b, rng):
    n = min(len(a), len(b)); f = lambda x: [x[i] for i in rng.permutation(len(x))[:n]]
    return LM(f(a)), LM(f(b))

def axis(neg, pos, others, rng):
    """held-out LLR per token; positive = like pos"""
    sh = lambda x: (x.meta["Q"], x.meta["B"]); res = {}
    for name, ls in (("neg", neg), ("pos", pos)):
        v = []
        for s in sorted({sh(x) for x in ls}):
            a, b = balanced(words(x for x in neg if sh(x) != s), words(x for x in pos if sh(x) != s), rng)
            v += [np.mean([b.ll(w) - a.ll(w) for w in words(bl)]) for bl in block([x for x in ls if sh(x) == s])]
        res[name] = np.array(v)
    a, b = balanced(words(neg), words(pos), rng)
    for name, ls in others.items():
        res[name] = np.array([np.mean([b.ll(w) - a.ll(w) for w in words(bl)]) for bl in block(ls, 12)])
    auc = np.mean(res["pos"][:, None] > res["neg"][None]); t = (np.median(res["pos"]) + np.median(res["neg"])) / 2
    out = {"auc_heldout": round(float(auc), 3), "midpoint": round(float(t), 3)}
    for k, v in res.items():
        if len(v): out[k] = dict(blocks=len(v), mean=round(float(v.mean()), 3), sd=round(float(v.std(ddof=1)), 3) if len(v) > 1 else None,
             share_pos_side=round(float(np.mean(v > t)), 2), pct_in_neg=round(float(np.mean(res["neg"] < v.mean())), 2), pct_in_pos=round(float(np.mean(res["pos"] < v.mean())), 2))
    return out

def dist(a, b):
    """Jensen-Shannon distance of glyph bigrams, minus nothing; sizes matched across pages by subsampling"""
    ca, cb = grams(a, 2), grams(b, 2); ks = sorted(ca.keys() | cb.keys())
    p = np.array([ca[k] for k in ks], float); q = np.array([cb[k] for k in ks], float); p /= p.sum(); q /= q.sum(); m = (p + q) / 2
    h = lambda x: np.sum(x[x > 0] * np.log2(x[x > 0] / m[x > 0])); return (h(p) + h(q)) / 2

def splitrank(lines, rng, n=100, reps=20):
    by = defaultdict(list)
    for x in lines: by[x.page].append(x)
    d = {}
    for p, xs in by.items():
        a, b = words(xs[:12]), words(xs[12:])
        if min(len(a), len(b)) < n: continue
        d[p] = np.mean([dist([a[i] for i in rng.permutation(len(a))[:n]], [b[i] for i in rng.permutation(len(b))[:n]]) for _ in range(reps)])
    return d

def main():
    out = {}
    for ed in ("ZL", "IT"):
        rng = np.random.default_rng(5); V = voynich(ed); f = lambda **k: [x for x in voynich(ed, **k)]
        p115 = [x for x in V if x.page == "f115r"]; top, rest = p115[:12], p115[12:]
        bio = f(I="B", H="2") + [x for x in V if x.page == "f76r"]; stars = f(I="S", H="3", L="B")
        o = {"f115r_1-12_hand2": top, "f115r_13-_hand3": rest, "herbal_hand2": f(I="H", H="2"), "herbal_hand3": f(I="H", H="3", L="B"),
             "herbal_hand5": f(I="H", H="5"), "text_hand2_f85-86": [x for x in V if x.page[:3] in ("f85", "f86") and x.meta["H"] == "2"],
             "f58_hand3": [x for x in V if x.page[:3] == "f58"], "herbal_hand1": f(I="H", H="1")}
        r = {"axis_bio_hand2_vs_stars_hand3": axis(bio, stars, o, rng)}
        o2 = {"f58_hand3": o["f58_hand3"], "herbal_hand3": o["herbal_hand3"], "herbal_hand5": o["herbal_hand5"], "bio_hand2": bio, "stars_hand3": stars,
              "astro_hand4": f(H="4"), "pharma_hand1": f(I="P", H="1")}
        r["axis_herbal_A_hand1_vs_herbal_B_hand2"] = axis(o["herbal_hand1"], o["herbal_hand2"], o2, rng)
        d = splitrank(stars + p115, rng); v = np.array(list(d.values()))
        r["split12"] = dict(pages=len(d), f115r=round(float(d["f115r"]), 4), mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4), rank_from_top=int(np.sum(v >= d["f115r"])))
        out[ed] = r; print(ed, json.dumps(r, indent=1))
    # controls: one text poured through, no change of source at f115r.13
    rng = np.random.default_rng(6); ranks = {}
    for nme in ["naibbe_pliny", *natural_names()]:
        T = generated(nme) if nme == "naibbe_pliny" else natural(nme)
        d = splitrank([x for x in T if x.meta["Q"] == "T"], rng, reps=5)
        if "f115r" in d: ranks[nme] = [int(sum(v >= d["f115r"] for v in d.values())), len(d)]
    out["split12_poured_controls"] = ranks; print(ranks)
    # controls: people improvising. 60 tokens against 60 tokens, same person or two people
    G = {k: [w for l in v for w in l] for k, v in gibberish().items()}; G = {k: v for k, v in G.items() if len(v) >= 200}
    same, diff, hit, tot = [], [], 0, 0; ks = sorted(G)
    for i in ks:
        a, b = G[i][:100], G[i][100:200]; same.append(dist(a, b))
        diff += [dist(a, G[j][100:200]) for j in ks if j != i]
        lms = {j: LM(G[j][:100]) for j in ks} if i == ks[0] else lms
        s = {j: sum(lms[j].ll(w) for w in b) for j in ks}; hit += max(s, key=s.get) == i; tot += 1
    # same measure on the manuscript, 100 v 100: same page, versus Hand 2 bio page v Hand 3 stars page
    out["gibberish_volunteers"] = dict(n=len(ks), same_person=round(float(np.mean(same)), 4), two_people=round(float(np.mean(diff)), 4),
        auc_two_vs_same=round(float(np.mean(np.array(diff)[:, None] > np.array(same)[None])), 3), attributed_to_right_person_of_n=[int(hit), tot])
    bp = defaultdict(list)
    for x in voynich(): bp[x.page] += x.words
    pg = lambda t: [p for p in bp if t(p) and len(bp[p]) >= 200]
    M = {x.page: x.meta for x in voynich()}
    B, S = pg(lambda p: M[p].get("I") == "B"), pg(lambda p: M[p].get("I") == "S" and M[p]["H"] == "3" and M[p]["L"] == "B")
    w = lambda P: np.mean([dist(bp[p][:100], bp[q][100:200]) for p in P for q in P if p != q])
    out["manuscript_100v100"] = dict(same_page=round(float(np.mean([dist(bp[p][:100], bp[p][100:200]) for p in B + S])), 4), hand2_bio_pages=round(float(w(B)), 4), hand3_star_pages=round(float(w(S)), 4),
        hand2_bio_v_hand3_stars=round(float(np.mean([dist(bp[p][:100], bp[q][100:200]) for p in B for q in S] )), 4))
    print(out["gibberish_volunteers"], out["manuscript_100v100"]); save("r1_codex_hands", out)
main()
