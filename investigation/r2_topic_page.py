"""Follow-up to r2_topic_herbal, written after its result: within a leaf, rare words are not clearly page-bound, but near-forms, all words,
edge sequences (`skel`) and above all glyph sequences (`gram`, z about 12) are. Is that a subject, or handwriting habit?

T1 LAYOUT. Pages with short lines hold more line-edge words, which are spelt differently. Repeat on interior words only
   (first and last word of every line and words touching a drawing gap dropped by dropping unclean lines' edges; first lines of paragraphs kept
   in their own class). If the effect is layout it disappears.
T2 STEP OR SLOPE. Lines at equal distance d (1-12 lines, body lines only) on one page against across the side turn of the same leaf.
   A page-bound habit or subject gives a step (ratio > 1); smooth drift or resemblance of neighbouring lines gives 1.
   The null slides the cut: the same ratio at a false cut in the middle of each page (between its upper and lower half).
T3 SEQUENCE. `skel` can rise only because a page favours certain word edges. Shuffle the words within each page (first, inner and last places
   apart): R1 of the shuffled page is what composition alone gives. seq = R1(real) / mean R1(shuffled). A message in the edges must
   give seq > 1, since repeated words are repeated sequences.
Decision rule: a message in word edges with one entry per page is favoured if seq > 1 at p<.01 in both halves and both editions, and rejected for a text
if the manuscript's seq lies below the 2.5% point of that text's edge-cipher draws. Predictions: seq about 1 in v12, v13; > 1 in the edge cipher.
T4 KEYS with dilution: pages owning a word (2+ of its lines, nowhere else in the section) minus the within-leaf shuffle, against the controls.
Run: python -m investigation.r2_topic_page habit | seq | keys
"""
import sys

from investigation.common import generated, save
from investigation.r2_topic_herbal import *


def inner(lines):
    return [Line(x.page, x.para, x.words[1:-1], x.start, x.end, x.meta, x.clean) for x in lines if len(x.words) > 3]


def step(lines, kind, dmax=12, rng=None, n=400, false_cut=False):
    """Ratio of line-pair similarity on one page to that across the turn of the leaf, at equal line distance (Mantel-Haenszel over distance)."""
    body = [x for x in lines if not x.start]
    if false_cut:  # upper and lower half of each page become 'pages', each page its own 'leaf'
        size = Counter(x.page for x in body); seen = Counter(); lab = []
        for x in body:
            lab.append((x.page, int(seen[x.page] >= size[x.page] / 2))); seen[x.page] += 1
        unit = [a for a, _ in lab]
    else:
        lab = [x.page for x in body]; unit = [leaf(x.page) for x in body]
    C, CW, m = counts(body, kind); T = []
    for u in dict.fromkeys(unit):
        i = np.array([j for j, z in enumerate(unit) if z == u]); S = (CW[i] @ C[i].T).toarray(); D = np.outer(m[i], m[i]); g = lib.groups([lab[j] for j in i]); t = np.zeros((dmax, 4))
        for d in range(1, dmax + 1):
            a = np.arange(len(i) - d)
            if len(a) > 0:
                same = g[a] == g[a + d]; s, k = S[a, a + d], D[a, a + d]; t[d - 1] = s[same].sum(), k[same].sum(), s[~same].sum(), k[~same].sum()
        T.append(t)
    T = np.array(T)
    def rr(t):
        A, N, B, M = t.sum(0).T; ok = (N > 0) & (M > 0); return (A * M / (N + M))[ok].sum() / max((B * N / (N + M))[ok].sum(), 1e-9)
    v = [rr(T[rng.integers(0, len(T), len(T))]) for _ in range(n)]
    return [round(float(rr(T)), 3), *np.percentile(v, [2.5, 97.5]).round(3).tolist()]


def shuffle_page(lines, rng):
    slot = defaultdict(list); out = [list(x.words) for x in lines]
    for i, x in enumerate(lines):
        for j in range(len(x.words)):
            slot[x.page, x.start, 0 if j == 0 else 2 if j == len(x.words) - 1 else 1].append((i, j))
    for s in slot.values():
        w = [out[i][j] for i, j in s]
        for (i, j), k in zip(s, rng.permutation(len(s))):
            out[i][j] = w[k]
    return [Line(x.page, x.para, w, x.start, x.end, x.meta, x.clean) for x, w in zip(lines, out)]


def seq(lines, rng, n=100):
    o = r1(leaf_blocks(lines, "skel")); v = np.array([r1(leaf_blocks(shuffle_page(lines, rng), "skel")) for _ in range(n)])
    return dict(R1=round(float(o), 3), shuffled=round(float(v.mean()), 3), seq=round(float(o / v.mean()), 3), p=round((1 + int((v >= o).sum())) / (n + 1), 3))


if __name__ == "__main__":
    part = sys.argv[1]; rng = np.random.default_rng(17); res = {}; fr = voynich("ZL", **HERBAL); U = units(fr); names = {x.page for x in fr}
    sets = {ed: voynich(ed, **HERBAL) for ed in ("ZL", "IT")}
    if part == "habit":
        sets |= {g: [x for x in generated(g) if x.page in names] for g in ("v12", "v13", "timm")}
        for n in ("la_macer", "de_herbarium", "en_culpeper"):
            c, (k, g, a), s = next(matched(n, None, None, rng, 3)); sets[f"{n} {c}"] = vary(pour(fr, assign(n, U, rng)), int(k), g, a, s)
        for n, L in sets.items():
            r = {}
            for k in ("near", "gram", "all"):
                r[k] = {f"inner, gap {g}+": [t["R1"], t["z"], t["p"]] for g in (1, 4, 8) for t in [test(inner(L), k, rng, 200, gap=g, ci=False)]}
                r[k]["step at turn"] = step(inner(L), k, rng=rng); r[k]["step at false cut"] = step(inner(L), k, rng=rng, false_cut=True)
            res[n] = r; print(n); [print("   ", k, v) for k, v in r.items()]; sys.stdout.flush()
    if part == "seq":
        for ed in ("ZL", "IT"):
            t, h = halves(sets[ed])
            for tag, ls in (("all", sets[ed]), ("held-out", h), ("tuning", t)):
                res[f"{ed} {tag}"] = seq(ls, rng, 200); print(ed, tag, res[f"{ed} {tag}"], flush=True)
        for g in ("v12", "v13", "timm"):
            res[g] = seq([x for x in generated(g) if x.page in names], rng); print(g, res[g], flush=True)
        for n in ("la_macer", "de_herbarium", "en_culpeper", "it_artusi"):
            v = [seq(edge_pages(fr, assign(n, U, rng, .8), i), rng, 20) for i in range(16)]
            res["edge " + n] = dict(seq=q([x["seq"] for x in v]), shuffled=q([x["shuffled"] for x in v]), below_ms=None); print("edge", n, res["edge " + n], flush=True)
    if part == "keys":
        for ed in ("ZL", "IT"):
            t, h = halves(sets[ed])
            for tag, ls in (("all", sets[ed]), ("held-out", h), ("tuning", t)):
                res[f"{ed} {tag}"] = keys_test(ls, rng, 300); print(ed, tag, res[f"{ed} {tag}"], flush=True)
        for g in ("v12", "v13", "timm"):
            res[g] = keys_test([x for x in generated(g) if x.page in names], rng, 100); print(g, res[g], flush=True)
        for n in TEXTS:
            out = {}
            for share in (.1, .2, .35, .5, .75, 1):
                v, z0 = [], []
                for c, (k, g, a), seed in matched(n, None, None, rng, 12):
                    L = pour(fr, assign(n, U, rng)); where = [(i, j) for i, x in enumerate(L) for j in range(len(x.words)) if rng.random() > share]; toks = [L[i].words[j] for i, j in where]
                    for (i, j), z in zip(where, rng.permutation(len(where))):
                        L[i].words[j] = toks[z]
                    t = keys_test(vary(L, int(k), g, a, seed), rng, 20); v.append(t["observed"] * 95 / t["pages"]); z0.append(t["null"] * 95 / t["pages"])
                out[share] = dict(observed=q(v), null=round(float(np.mean(z0)), 1))
            res[n] = out; print(n, {s: (o["observed"], o["null"]) for s, o in out.items()}, flush=True)
    save(f"r2_topic_page_{part}", res)
