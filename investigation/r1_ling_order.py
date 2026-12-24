"""Is there WORD-SPECIFIC order once glyph junctions, line position and stuttering are removed?

Pairs of neighbours that are identical or one edit apart are dropped (stuttering), then
 coll_J1  collision rate of the remaining bigrams (chance that two of them are the same ordered
          pair) / its mean when words are exchanged only with words on the same page, in the same
          line-position class (first, second, inner, last but one, last) with the same first and
          last glyph. coll_J2 also fixes the first two and last two glyphs.
 rep_J1, rep_J2  same for the number of repeated bigram tokens (less driven by the top pairs).
 Both ratios use only neighbour pairs in which at least one slot can be exchanged, so languages,
 where few slots can be, are compared fairly. sd_ = spread of the null relative to its mean.
 gain1    held-out gain, bits per token, from knowing the previous WORD over knowing its last glyph;
 gain2    ... over knowing its last two glyphs. Witten-Bell back-off, 5 folds of whole pages, only
          scored on neighbours two or more edits apart. se = spread over pages (page bootstrap).
 dgain1, dgain2  the same minus the gain on 4 within-page, within-position shuffles: that baseline
          is the pure over-fitting cost, so 0 = the previous word tells nothing beyond its last glyphs.
Frame "BB" pools all of Currier B (23k tokens) for power; nulls stay inside pages.

PREDICTIONS. N, K with syntax: all ratios > 1 and gains > 0 (function words select what follows,
whatever their spelling). S, T, G: ratios about 1 and gains <= 0, except that fresh combinations
copied as strings would raise the ratios. C letter-level homophonic cipher: weak residue only from
letter sequences. If the manuscript sits with the message-free texts AND naibbe does too, the
result removes plain word-for-word language but not C.
"""
import sys
from collections import Counter, defaultdict

import numpy as np

from investigation import r1_ling_corpora as X
from investigation.common import save, voynich, words
from investigation.r1_ling_tokens import EVA, FRAMES, block_perm, codes, corpora, edit1


def prepare(lines, eva):
    lines = [x for x in lines if x.words]
    toks = [X.glyphs(w) if eva else w for x in lines for w in x.words]
    types, t = np.unique(np.array(toks, dtype=str), return_inverse=True)
    lens = np.array([len(x.words) for x in lines])
    line = np.repeat(np.arange(len(lines)), lens)
    pg = {p: i for i, p in enumerate(dict.fromkeys(x.page for x in lines))}
    page = np.repeat([pg[x.page] for x in lines], lens)
    clean = np.repeat([x.clean for x in lines], lens)
    o = np.arange(len(t)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
    r = np.repeat(lens, lens) - 1 - o
    pos = np.where(o == 0, 0, np.where(r == 0, 4, np.where(o == 1, 1, np.where(r == 1, 3, 2))))
    return [str(x) for x in types], t, line, page, clean, pos


def residual(types, t, line, page, clean, pos, rng, B=60):
    V = len(types)
    E = edit1(types)
    near = np.unique(np.r_[E[:, 0] * V + E[:, 1], E[:, 1] * V + E[:, 0], np.arange(V) * (V + 1)])
    i = np.arange(len(t) - 1); i = i[(line[i] == line[i + 1]) & clean[i]]

    def stat(s, use=slice(None)):
        k = (s[i].astype(np.int64) * V + s[i + 1])[use]
        k = k[~np.isin(k, near)]
        c = np.unique(k, return_counts=True)[1]
        m = len(k)
        return np.array([(c * (c - 1)).sum() / (m * (m - 1)), (m - len(c)) / m])
    ids = lambda f: np.unique([f(w) for w in types], return_inverse=True)[1][t]
    out = {"near_share": float(np.isin(t[i].astype(np.int64) * V + t[i + 1], near).mean())}
    for name, g in {"J1": codes(page, pos, ids(lambda w: w[0]), ids(lambda w: w[-1])),
                    "J2": codes(page, pos, ids(lambda w: w[:2]), ids(lambda w: w[-2:]))}.items():
        both = codes(g, t)
        mov = np.bincount(both)[both] < np.bincount(g)[g]  # fixed by the exchange: a property of the slot
        use = mov[i] | mov[i + 1]
        obs = stat(t, use)
        R = np.array([stat(t[block_perm(g, rng)], use) for _ in range(B)])
        out[f"pairs_{name}"] = int(use.sum())
        for j, s in enumerate(("coll", "rep")):
            out[f"{s}_{name}"] = float(obs[j] / R[:, j].mean())
            out[f"z_{s}_{name}"] = float((obs[j] - R[:, j].mean()) / R[:, j].std(ddof=1))
            out[f"sd_{s}_{name}"] = float(R[:, j].std(ddof=1) / R[:, j].mean())
        out[f"movable_{name}"] = float(mov.mean())
    return out, near, i


def heldout(types, t, page, near, i, rng, folds=5):
    V = len(types); P = page.max() + 1
    fold = np.minimum(np.arange(P) * folds // P, folds - 1)[page[i]]
    a, b = t[i], t[i + 1]
    keep = ~np.isin(a.astype(np.int64) * V + b, near)
    l1 = np.array([w[-1:] for w in types]); l2 = np.array([w[-2:] for w in types])
    G = np.zeros((len(i), 2))
    for f in range(folds):
        tr = np.nonzero(fold != f)[0]
        uni = Counter(b[tr].tolist()); n = sum(uni.values()); T = len(uni)
        lev = [defaultdict(Counter) for _ in range(3)]
        for j in tr:
            for d, key in zip(lev, (l1[a[j]], l2[a[j]], int(a[j]))):
                d[key][int(b[j])] += 1
        tot = [{k: (sum(c.values()), len(c)) for k, c in d.items()} for d in lev]

        def step(d, s, key, w, p):
            if key not in s:
                return p
            m, u = s[key]
            return (d[key].get(w, 0) + u * p) / (m + u)
        for j in np.nonzero((fold == f) & keep)[0]:
            w = int(b[j]); p0 = (uni.get(w, 0) + T / (V + 1)) / (n + T)
            k1, k2, k3 = l1[a[j]], l2[a[j]], int(a[j])
            p1 = step(lev[0], tot[0], k1, w, p0)
            G[j, 0] = np.log2(step(lev[2], tot[2], k3, w, p1) / p1)
            p2 = step(lev[1], tot[1], k2, w, p1)
            G[j, 1] = np.log2(step(lev[2], tot[2], k3, w, p2) / p2)
    pp = page[i]
    num = np.stack([np.bincount(pp[keep], G[keep, c], P) for c in (0, 1)], 1); den = np.bincount(pp[keep], minlength=P)
    bs = np.array([num[q].sum(0) / den[q].sum() for q in (rng.integers(0, P, P) for _ in range(300))])
    m = num.sum(0) / den.sum()
    return {"gain1": float(m[0]), "gain2": float(m[1]), "se_gain1": float(bs[:, 0].std()), "se_gain2": float(bs[:, 1].std())}


if __name__ == "__main__":
    frame = sys.argv[1] if len(sys.argv) > 1 else "S"
    rng = np.random.default_rng(7)
    res = {}
    show = ["near_share", "movable_J1", "coll_J1", "z_coll_J1", "rep_J1", "z_rep_J1", "pairs_J2", "coll_J2", "sd_coll_J2", "z_coll_J2", "rep_J2", "z_rep_J2", "gain2", "se_gain2", "dgain1", "dgain2"]
    print("name".ljust(24), *[s[:10].rjust(10) for s in show])
    for name, kind, lines in corpora(frame):
        if name.endswith(("#1", "#2")) and True:
            continue
        d = prepare(lines, name.startswith(EVA))
        r, near, i = residual(*d, rng)
        h = heldout(d[0], d[1], d[3], near, i, rng); r.update(h); r["kind"] = kind
        g0 = codes(d[3], d[5])
        base = [heldout(d[0], d[1][block_perm(g0, rng)], d[3], near, i, rng) for _ in range(2 if frame == "BB" else 4)]
        for c in ("gain1", "gain2"):
            r["d" + c] = h[c] - float(np.mean([b[c] for b in base])); r["sdb_" + c] = float(np.std([b[c] for b in base]))
        res[name] = r
        print(name.ljust(24), *[f"{r[s]:10.3f}" for s in show], flush=True)
    save(f"r1_ling_order_{frame}", res)
