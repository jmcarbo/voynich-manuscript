"""Does the token stream behave like a language? Matched-length comparison on 20 measures.

Every corpus is poured into the same single section/hand/variety frame of the manuscript:
S = Currier B, hand 3, stars (10.4k tokens, 23 pages), H = Currier A, hand 1, herbal
(7.9k, 95 pages), B = Currier B, hand 2, biological (6.2k, 19 pages). So sample length,
page length and line length are matched, and section/hand/variety cannot create bursts.

PREDICTIONS (written before running)
 rep1   exact repeat at lag 1 / page-bag expectation. N: well below 1 (words, above all function
        words, avoid themselves). S, G: at or above 1. T: about 1. C (Naibbe): about 1. K: unknown.
 near1  edit-distance-1 pair at lag 1 / expectation. N: about 1 or less. S: >1 (chain copying).
 MI_page  word MI at lag 1 (top 200 words + other) minus shuffles within page, bits.
        N: high (0.3+). C verbose homophonic: low, >0. S, T: low, only through junction rules.
 MI_junc  same, minus shuffles that keep page, line position and first+last glyph of every slot.
        N: still clearly >0 (syntax is word-specific). S, T, G: 0. C: small.
 bi_*   repeated bigram tokens, observed / shuffle mean (line, page, junction null). Same logic.
 tri_line repeated trigrams / line shuffles. N high, unless verse; S only if strings are copied.
 R_top, R_mid  page clustering of the 15 commonest words, and of ranks 16-300 (1 = even spread).
        N: R_top near 1 and R_mid well above it (function vs content words). S: both raised alike.
 fc     log(R_mid)-log(R_top).
 spec   log(R of edit-1 pairs)/log(R of the word itself), ranks>15: does a burst spread to
        look-alikes? N, K: near 0 (form is arbitrary), some inflection. S: large. T: no bursts at all.
 asym   log R(shared 3-glyph beginning) - log R(shared 3-glyph ending). Morphology: far from 0,
        sign by suffixing/prefixing type. Position-blind copying: 0.
 form_ctx  Spearman correlation, over top-100 word pairs, of form similarity with context
        similarity (PPMI). N, K: near 0. Surface-rule generators: high.
 nb_tok  share of tokens whose type has an edit-1 neighbour. Known to be high in the manuscript.
"""
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import rankdata

from investigation import r1_ling_corpora as X
from investigation.common import Line, generated, gibberish, natural_names, natural_text, save, tokens, voynich, words, wrap

FRAMES = {"S": dict(L="B", H="3", I="S"), "H": dict(L="A", H="1", I="H"), "B": dict(L="B", H="2", I="B"),
          "BB": dict(L="B")}
EVA = ("ZL", "IT", "naibbe", "timm", "v12", "v13", "grille")


def corpora(frame):
    fr = voynich("ZL", **FRAMES[frame])
    n = len(words(fr))
    yield "ZL", "vms", fr
    yield "IT", "vms", voynich("IT", **FRAMES[frame])
    for k in natural_names():
        t = tokens(natural_text(k))
        for b, start in enumerate((0, 11000, 22000)):
            if len(t) >= start + 1.02 * n:
                yield f"{k}#{b}", "natural", wrap(t[start:start + 2 * n], fr)
    for k in ("v12", "v13"):
        yield k, "free", [x for x in generated(k) if all(x.meta.get(a) == c for a, c in FRAMES[frame].items())]
    t = words(generated("timm"))
    yield "timm_paper", "free", wrap(t, fr)
    for k in X.EXTRA_FREE:
        yield k, "free", wrap(X.extra(k), fr)
    yield "naibbe_pliny", "cipher", wrap(words(generated("naibbe_pliny"))[:2 * n], fr)
    for k in X.EXTRA_MESSAGE:
        yield k, "cipher", wrap(X.extra(k)[:2 * n], fr)
    out, i = [], 0
    for k, ls in gibberish().items():
        for w in ls:
            out.append(Line(k, i, w, True, True))
        i += 1
    yield "gibberish(38)", "gib", out


def edit1(types):
    """Pairs at edit distance exactly 1, by shared one-deletion keys."""
    index = defaultdict(set)
    for i, w in enumerate(types):
        index[w, -1].add(i)
        for j in range(len(w)):
            index[w[:j] + "\0" + w[j + 1:], j].add(i)
    pairs = set()
    for (w, j), s in index.items():
        if j >= 0 and len(s) > 1:
            s = sorted(s)
            pairs.update((a, b) for x, a in enumerate(s) for b in s[x + 1:])
    at = {w: i for i, w in enumerate(types)}
    for i, w in enumerate(types):
        for j in range(len(w)):
            k = at.get(w[:j] + w[j + 1:])
            if k is not None and k != i:
                pairs.add((min(i, k), max(i, k)))
    return np.array(sorted(pairs)).reshape(-1, 2)


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def mi(a, b, k=201):
    t = np.bincount(a * k + b, minlength=k * k).reshape(k, k).astype(float)
    n = t.sum(); r, c = t.sum(1), t.sum(0)
    i, j = np.nonzero(t)
    v = t[i, j]
    return float((v / n * np.log2(v * n / (r[i] * c[j]))).sum())


def block_perm(groups, rng):
    """Permutation of all positions, uniform within each group label."""
    n = len(groups)
    order = np.argsort(groups, kind="stable")
    shuffled = np.lexsort((rng.random(n), groups))
    p = np.empty(n, int); p[order] = shuffled
    return p


def codes(*cols):
    return np.unique(np.stack(cols, 1), axis=0, return_inverse=True)[1].ravel()


def analyse(lines, eva, rng, B=40):
    lines = [x for x in lines if x.words]
    toks = [X.glyphs(w) if eva else w for x in lines for w in x.words]
    types, t = np.unique(np.array(toks, dtype=object).astype(str), return_inverse=True)
    types = [str(x) for x in types]
    lens = np.array([len(x.words) for x in lines])
    line = np.repeat(np.arange(len(lines)), lens)
    pg = {p: i for i, p in enumerate(dict.fromkeys(x.page for x in lines))}
    page = np.repeat([pg[x.page] for x in lines], lens)
    N, V, P = len(t), len(types), len(pg)
    start = np.r_[0, np.cumsum(lens)[:-1]]
    pos = np.ones(N, int); pos[start] = 0; pos[start + lens - 1] = 2
    clean = np.repeat([x.clean for x in lines], lens)
    first = np.unique([w[0] for w in types], return_inverse=True)[1][t]
    last = np.unique([w[-1] for w in types], return_inverse=True)[1][t]
    cnt = np.bincount(t, minlength=V)
    rank = np.empty(V, int); rank[np.argsort(-cnt, kind="stable")] = np.arange(V)
    top = np.minimum(rank, 200)
    M = np.zeros((V, P)); np.add.at(M, (t, page), 1)
    E = edit1(types)
    out = {"tokens": N, "types": V, "hapax_share_types": float((cnt == 1).mean())}

    # --- lags, within uninterrupted lines, against the page bag
    np_ = np.bincount(page, minlength=P).astype(float)
    same = (M * (M - 1)).sum(0) / np.maximum(np_ * (np_ - 1), 1)
    near = 2 * (M[E[:, 0]] * M[E[:, 1]]).sum(0) / np.maximum(np_ * (np_ - 1), 1) if len(E) else np.zeros(P)
    Eset = set((E[:, 0] * V + E[:, 1]).tolist())
    for k in range(1, 7):
        i = np.arange(N - k); i = i[(line[i] == line[i + k]) & clean[i]]
        a, b = t[i], t[i + k]
        out[f"rep{k}"] = float((a == b).sum() / same[page[i]].sum())
        if k == 1:
            key = np.minimum(a, b) * V + np.maximum(a, b)
            out["near1"] = float(np.isin(key, np.fromiter(Eset, int)).sum() / max(near[page[i]].sum(), 1e-9))
            f = np.isin(a, np.argsort(-cnt)[:15])
            exp = np.array([(M[w] * (M[w] - 1)) / np.maximum(np_ * (np_ - 1), 1) for w in np.argsort(-cnt)[:15]]).sum(0)
            out["rep1_top15"] = float(((a == b) & f).sum() / exp[page[i]].sum())

    # --- word order against three nulls
    i1 = np.arange(N - 1); i1 = i1[(line[i1] == line[i1 + 1]) & clean[i1]]
    i2 = np.arange(N - 2); i2 = i2[(line[i2] == line[i2 + 2]) & clean[i2]]

    def order(s):
        bi = s[i1].astype(np.int64) * V + s[i1 + 1]
        tri = (s[i2].astype(np.int64) * V + s[i2 + 1]) * V + s[i2 + 2]
        z = top[s]
        return np.array([len(bi) - len(np.unique(bi)), len(tri) - len(np.unique(tri)), mi(z[i1], z[i1 + 1])], float)
    obs = order(t)
    nulls = {"line": codes(line), "page": codes(page), "junc": codes(page, pos, first, last)}
    for name, g in nulls.items():
        R = np.array([order(t[block_perm(g, rng)]) for _ in range(B)])
        m, s = R.mean(0), R.std(0, ddof=1)
        out[f"bi_{name}"], out[f"z_bi_{name}"] = obs[0] / m[0], (obs[0] - m[0]) / s[0]
        out[f"MI_{name}"], out[f"z_MI_{name}"] = obs[2] - m[2], (obs[2] - m[2]) / s[2]
        if name != "junc":
            out[f"tri_{name}"], out[f"n_tri"] = (obs[1] + 1) / (m[1] + 1), obs[1]
    size = np.bincount(nulls["junc"])[nulls["junc"]]
    # share of tokens that sit with at least one DIFFERENT word in their exchange class
    pair = codes(nulls["junc"], t); same_cls = np.bincount(pair)[pair]
    out["junc_movable"] = float((same_cls < size).mean())
    # lag profile of MI beyond the page bag
    for k in (2, 3, 5):
        i = np.arange(N - k); i = i[(line[i] == line[i + k]) & clean[i]]
        z = top[t]; g = nulls["page"]
        m = np.mean([mi(z[q][i], z[q][i + k]) for q in (block_perm(g, rng) for _ in range(12))])
        out[f"MI_page_lag{k}"] = mi(z[i], z[i + k]) - m

    # --- page clustering, with leave-one-page-out jackknife
    if P >= 10 and not lines[0].page.startswith("D"):
        hot = rank < 15
        mid = (rank >= 15) & (cnt >= 2)
        A = np.nonzero(mid)[0]
        e = E[mid[E].all(1)] if len(E) else E
        pre, suf = defaultdict(list), defaultdict(list)
        for w in A:
            if len(types[w]) >= 4:
                pre[types[w][:3]].append(w); suf[types[w][-3:]].append(w)

        def num_den(rows):  # sum over unordered pairs in groups, per page
            return rows
        def grp(d):
            T1 = np.zeros((len(d), P)); sq = np.zeros(P); c1 = np.zeros(len(d)); c2 = 0.
            for j, ws in enumerate(d.values()):
                T1[j] = M[ws].sum(0); sq += (M[ws] ** 2).sum(0)
            return T1, sq, d
        def clust(keep):
            m = M[:, keep]; n = m.sum(0); tot = n.sum(); c = m.sum(1)
            base = (n * (n - 1)).sum() / (tot * (tot - 1)); base2 = (n * n).sum() / tot ** 2
            self_ = lambda s: (m[s] * (m[s] - 1)).sum() / ((c[s] * (c[s] - 1)).sum() * base)
            r = {"R_top": self_(hot), "R_mid": self_(mid)}
            r["R_edit1"] = (m[e[:, 0]] * m[e[:, 1]]).sum() / ((c[e[:, 0]] * c[e[:, 1]]).sum() * base2) if len(e) else np.nan
            s, cs = m[A].sum(0), c[A].sum()
            r["R_any"] = ((s ** 2).sum() - (m[A] ** 2).sum()) / ((cs ** 2 - (c[A] ** 2).sum()) * base2)
            for nm, d in (("begin", pre), ("end", suf)):
                a_ = b_ = 0.
                for ws in d.values():
                    if len(ws) > 1:
                        q = m[ws]; a_ += (q.sum(0) ** 2).sum() - (q ** 2).sum()
                        b_ += c[ws].sum() ** 2 - (c[ws] ** 2).sum()
                r[f"R_{nm}"] = a_ / (b_ * base2) if b_ else np.nan
            r["fc"] = np.log(r["R_mid"] / r["R_top"])
            r["spec"] = np.log(r["R_edit1"] / r["R_any"]) / np.log(r["R_mid"] / r["R_any"])
            r["asym"] = np.log(r["R_begin"] / r["R_end"])
            return r
        full = clust(np.ones(P, bool))
        jk = defaultdict(list)
        for p in range(P):
            for k, v in clust(np.arange(P) != p).items():
                jk[k].append(v)
        for k, v in full.items():
            j = np.array(jk[k]); out[k] = float(v); out["se_" + k] = float(np.sqrt((P - 1) / P * ((j - j.mean()) ** 2).sum()))

    # --- form versus context, 100 commonest words
    W = np.argsort(-cnt, kind="stable")[:100]
    at = np.full(V, 100); at[W] = np.arange(100)
    C = np.zeros((101, 202)); np.add.at(C, (at[t[i1]], at[t[i1 + 1]]), 1); np.add.at(C, (at[t[i1 + 1]], 101 + at[t[i1]]), 1)
    Q = np.log(np.maximum(C * C.sum() / np.maximum(np.outer(C.sum(1), C.sum(0)), 1e-9), 1))[:100]
    Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
    iu = np.triu_indices(100, 1)
    ctx = (Q @ Q.T)[iu]
    form = np.array([1 - lev(types[W[i]], types[W[j]]) / max(len(types[W[i]]), len(types[W[j]])) for i, j in zip(*iu)])
    out["form_ctx"] = float(np.corrcoef(rankdata(form), rankdata(ctx))[0, 1])
    has = np.zeros(V, bool); has[E.ravel()] = True
    out["nb_tok"], out["nb_type"] = float(has[t].mean()), float(has.mean())
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


if __name__ == "__main__":
    frame = sys.argv[1] if len(sys.argv) > 1 else "S"
    rng = np.random.default_rng(408)
    res = {}
    for name, kind, lines in corpora(frame):
        r = analyse(lines, name.startswith(EVA), rng)
        r["kind"] = kind
        res[name] = r
    save(f"r1_ling_tokens_{frame}", res)
    show = ["tokens", "types", "rep1", "rep1_top15", "near1", "bi_line", "bi_page", "bi_junc", "z_bi_junc", "MI_page", "MI_junc", "z_MI_junc", "junc_movable", "tri_line", "n_tri", "R_top", "R_mid", "fc", "spec", "asym", "form_ctx", "nb_tok"]
    print("name".ljust(24), *[s[:9].rjust(9) for s in show])
    for k, r in res.items():
        print(k.ljust(24), *[(f"{r[s]:9.2f}" if isinstance(r.get(s), float) else str(r.get(s, "-")).rjust(9)) for s in show])
