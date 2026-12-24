"""(a) Does page-specific vocabulary remain in Herbal A once leaf and sheet habits are conditioned out? How large can it be?

PREDICTIONS AND DECISION RULE, fixed before any manuscript value of R1 was seen. Known beforehand from round 1: words used
exactly twice share a page about twice as often as chance over the whole section, and exact repeats show almost no drop inside a leaf.
From r2_topic_calib (controls): readable one-entry-per-page texts give rare R1 3.1 (verse) to 9.7; at the manuscript's own
level of variation about 2.3 to 4.8; Naibbe about 1.0-1.3 on every kernel (blind); the edge cipher is seen only by `skel` (1.5-3.5).
 D1 page-bound vocabulary is PRESENT if rare R1 has p<.01 in the held-out sheets and in all sheets, in ZL and IT, and stays
    above 1.3 when lines fewer than 4 apart are ignored (neighbouring lines may resemble each other without any subject).
 D2 a text type at the matched variation is EXCLUDED if the manuscript's upper 97.5% bootstrap bound on the held-out sheets lies
    below the 2.5% point of the control's draws on the same sheets. Settings come from the tuning half (calib part 3, best 3 pooled).
 D3 the same with `skel` for the edge cipher carrying one entry per page.
 D4 largest effect: in each text at its matched setting a share 1-q of tokens is exchanged between random pages; q_max is where
    the control's median R1 reaches the manuscript's upper bound (all sheets).
Tests on the manuscript: 6 kernels (5 + `stem`), 1 primary; others need p<.01/5.
mix: a held-out line is predicted by a mixture of the whole section, the sheet's other leaf, the leaf's other side and the line's own
page; weights by EM on the tuning sheets. page-side = weight of own page minus weight of the other side; bits = gain per token from own page.
keys: pages with a word used on 2+ of their lines and nowhere else in the section, observed against the within-leaf line shuffle.
Run: python -m investigation.r2_topic_herbal ms | controls | dilute
"""
import json
import sys

from investigation.common import generated, save
from investigation.r2_topic_calib import TEXTS, q
from investigation.r2_topic_lib import *


def stem(w):
    """Drop the features most open to habit: initial q, bench stroke, length of e and i runs, gallows form."""
    w = re.sub("^q", "", w); w = w.replace("sh", "ch"); w = re.sub("e+", "e", w); w = re.sub("i+", "i", w)
    return re.sub("[tpf]", "k", w)


def stemmed(lines):
    return [Line(x.page, x.para, [stem(w) or w for w in x.words], x.start, x.end, x.meta, x.clean) for x in lines]


def sheetwise(lines, kind, rng, n=400):
    """R2 and R3 with sheets resampled."""
    names = list(dict.fromkeys(sheet(x) for x in lines)); a, b, _ = r23(lines, kind); v = []
    by = defaultdict(list)
    for x in lines:
        by[sheet(x)].append(x)
    C, CW, m = counts(lines, kind); pages = list(dict.fromkeys(x.page for x in lines)); ix = {p: i for i, p in enumerate(pages)}
    G = sp.csr_matrix((np.ones(len(lines)), ([ix[x.page] for x in lines], np.arange(len(lines))))); S = ((G @ CW) @ (G @ C).T).toarray(); t = G @ m; D = np.outer(t, t)
    np.fill_diagonal(S, 0); np.fill_diagonal(D, 0); lf = lib.groups([leaf(p) for p in pages]); d = {x.page: sheet(x) for x in lines}; sh = np.array([names.index(d[p]) for p in pages]); T = []
    for s in range(len(names)):
        i = sh == s; X = np.outer(i, i); L = lf[:, None] == lf[None]
        T.append([(S * (X & L)).sum(), (D * (X & L)).sum(), (S * (X & ~L)).sum(), (D * (X & ~L)).sum(), S[i][:, ~i].sum(), D[i][:, ~i].sum()])
    T = np.array(T)
    for _ in range(n):
        A, N, B, M, F, E = T[rng.integers(0, len(T), len(T))].T; ok = (N > 0) & (M > 0)
        v.append(((A * M)[ok] / (N + M)[ok]).sum() / max(((B * N)[ok] / (N + M)[ok]).sum(), 1e-9)); v[-1] = (v[-1], (B.sum() / M.sum()) / (F.sum() / E.sum()))
    v = np.array(v); ci = lambda z: np.percentile(z, [2.5, 97.5]).round(2).tolist()
    return dict(R2=[round(float(a), 2), *ci(v[:, 0])], R3=[round(float(b), 2), *ci(v[:, 1])])


def mix(train, held, iters=60):
    """Weights (floor, section, other leaf, other side, own page) by EM on `train`; scores on `held`."""
    everything = train + held; voc = {w: i for i, w in enumerate(sorted({w for x in everything for w in x.words}))}; V = len(voc)
    enc = [np.array([voc[w] for w in x.words]) for x in everything]; cnt = lambda idx: np.bincount(np.concatenate([enc[i] for i in idx]) if len(idx) else np.zeros(0, int), minlength=V).astype(float)
    pg, sh = np.array([x.page for x in everything]), np.array([sheet(x) for x in everything]); lf = np.array([leaf(p) for p in pg]); allc = cnt(range(len(enc)))
    P, S = {p: cnt(np.where(pg == p)[0]) for p in set(pg)}, {s: cnt(np.where(sh == s)[0]) for s in set(sh)}; F = {l: cnt(np.where(lf == l)[0]) for l in set(lf)}
    def rows(k0, k1):
        out = []
        for i in range(k0, k1):
            p, s, l = pg[i], sh[i], lf[i]; own = P[p] - np.bincount(enc[i], minlength=V); side = F[l] - P[p]; oth = S[s] - F[l]; glob = allc - S[s]
            if min(own.sum(), side.sum(), oth.sum()) < 20:
                continue
            out.append(np.stack([np.full(len(enc[i]), 1 / V)] + [z[enc[i]] / z.sum() for z in (glob, oth, side, own)], 1))
        return np.concatenate(out)
    A, B = rows(0, len(train)), rows(len(train), len(everything))
    def em(X, use):
        lam = np.zeros(5); lam[use] = 1 / len(use)
        for _ in range(iters):
            r = X * lam; lam = (r / r.sum(1, keepdims=True)).mean(0)
        return lam
    full, less = em(A, [0, 1, 2, 3, 4]), em(A, [0, 1, 2, 3]); h = em(B, [0, 1, 2, 3, 4])
    return dict(weights=full.round(3).tolist(), page_minus_side=round(float((full[4] - full[3] + h[4] - h[3]) / 2), 3), bits=round(float((np.log2(B @ full) - np.log2(B @ less)).mean()), 4))


def keys(lines, labels=None):
    pg = [x.page for x in lines] if labels is None else labels; where = defaultdict(set)
    for i, x in enumerate(lines):
        for w in set(x.words):
            where[w].add((pg[i], i))
    return len({next(iter(v))[0] for v in where.values() if len(v) >= 2 and len({p for p, _ in v}) == 1})


def keys_test(lines, rng, n=200):
    o = keys(lines); idx = defaultdict(list); null = []
    for i, x in enumerate(lines):
        idx[leaf(x.page), x.start].append(i)
    for _ in range(n):
        pg = [x.page for x in lines]
        for v in idx.values():
            new = [lines[j].page for j in rng.permutation(v)]
            for i, p in zip(v, new):
                pg[i] = p
        null.append(keys(lines, pg))
    return dict(pages=len({x.page for x in lines}), observed=o, null=round(float(np.mean(null)), 1), p=round((1 + sum(z >= o for z in null)) / (n + 1), 4))


def matched(n, half, U, rng, want, top=3):
    grid = json.load(open("investigation/results/r2_topic_calib3.json"))[n]; best = sorted(grid, key=lambda c: grid[c]["dist"])[:top]
    for c in best:
        k, g, a = [float(z[1:]) for z in c.split()]
        for i in range(want // top):
            yield c, (k, g, a), int(rng.integers(1 << 30))


if __name__ == "__main__":
    part = sys.argv[1]; rng = np.random.default_rng(11); res = {}; fr = voynich("ZL", **HERBAL)
    if part == "ms":
        for ed in ("ZL", "IT"):
            L = voynich(ed, **HERBAL); tune, held = halves(L)
            for tag, ls in (("held-out", held), ("tuning", tune), ("all", L)):
                r = {k: test(ls, k, rng, 1000 if tag != "tuning" else 200) for k in KERNELS}; r["stem"] = test(stemmed(ls), "rare", rng, 1000 if tag != "tuning" else 200)
                r["rare, lines 4+ apart"] = test(ls, "rare", rng, 400, gap=4); r["near, lines 4+ apart"] = test(ls, "near", rng, 400, gap=4)
                for k in ("rare", "all", "near", "skel"):
                    r[k].update(sheetwise(ls, k, rng))
                res[f"{ed} {tag}"] = r; print(ed, tag); [print("   ", k, v) for k, v in r.items()]
            res[f"{ed} mix"] = [mix(tune, held), mix(held, tune)]; res[f"{ed} keys"] = keys_test(L, rng); print(ed, "mix", res[f"{ed} mix"], "keys", res[f"{ed} keys"], flush=True)
    if part == "controls":
        tune, held = halves(fr); U = units(fr); names = {x.page for x in held}
        for n in TEXTS:
            v = defaultdict(list)
            for c, (k, g, a), seed in matched(n, None, None, rng, 24):
                L = vary(pour(fr, assign(n, U, rng)), int(k), g, a, seed); h = [x for x in L if x.page in names]; t = [x for x in L if x.page not in names]
                for z in ("rare", "near", "skel", "gram"):
                    v[z].append(r1(leaf_blocks(h, z))); v[z + " all sheets"].append(r1(leaf_blocks(L, z)))
                m = mix(t, h); v["page_minus_side"].append(m["page_minus_side"]); v["bits"].append(m["bits"]); v["keys"].append(keys(L) / len({x.page for x in L}))
            res[n] = {z: q(x) for z, x in v.items()}; res[n]["settings"] = sorted({c for c, _, _ in matched(n, None, None, rng, 3)}); print(n, res[n], flush=True)
        for n in ("la_macer", "en_culpeper", "de_herbarium", "it_artusi"):
            v = defaultdict(list)
            for i in range(16):
                L = edge_pages(fr, assign(n, U, rng, .8), i); h = [x for x in L if x.page in names]; v["skel"].append(r1(leaf_blocks(h, "skel"))); v["skel all sheets"].append(r1(leaf_blocks(L, "skel")))
            res["edge " + n] = {z: q(x) for z, x in v.items()}; print("edge", n, res["edge " + n], flush=True)
    if part == "dilute":
        U = units(fr)
        for n in TEXTS:
            out = {}
            for share in (.05, .1, .2, .35, .5, .75, 1):
                v = []
                for c, (k, g, a), seed in matched(n, None, None, rng, 12):
                    L = pour(fr, assign(n, U, rng)); where = [(i, j) for i, x in enumerate(L) for j in range(len(x.words)) if rng.random() > share]; toks = [L[i].words[j] for i, j in where]
                    for (i, j), z in zip(where, rng.permutation(len(where))):
                        L[i].words[j] = toks[z]
                    v.append(r1(leaf_blocks(vary(L, int(k), g, a, seed), "rare")))
                out[share] = q(v)
            res[n] = out; print(n, out, flush=True)
    save(f"r2_topic_herbal_{part}", res)
