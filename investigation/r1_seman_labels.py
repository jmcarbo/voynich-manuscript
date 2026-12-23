"""Do labels behave like names of the things they stand beside?

L1 own-page recurrence. Label words that name an object discussed in the paragraph beside it
   recur there more than on other pages of the same section, hand and variety.
   N,K: excess. C homophonic: weak. T,G: none. S: excess too, exact and near-forms alike.
   Null: move whole pages' label sets among pages of the stratum (all pairings compared
   by page: own page against mean of other pages, sign-flip-free page permutation).
   Power control: Macer, the plant name (stem-tolerant match) against its own poured page,
   using as many "labels" as the real pages have, and with 1 in 2 or 1 in 4 labels linked.
L2 distinctness. Names of different things on one page must differ. N,K: fewer repeated labels
   inside a panel than when labels are dealt at random among panels of the same kind; S: more.
L3 form follows object. Within pages: is form (first glyph, first two, last glyph, length)
   predicted by the kind of object (container Lc vs fragment Lf; nymph Ln vs tub Lt)?
   N,K(classes): yes possible. S,T,G: no, except through position in page.
"""
import re
from collections import Counter, OrderedDict, defaultdict

import numpy as np

from corpus import DATA, parse, segments, verified
from investigation.common import *

rng = np.random.default_rng(3)
NAMES = {"ZL": "ZL3b-n.txt", "IT": "IT2a-n.txt"}


def labels(edition="ZL"):
    """[(page, kind, words, meta, order, comment)]"""
    text = verified(DATA / NAMES[edition]); meta, _ = parse(text); out = []
    for line in text.splitlines():
        r = re.fullmatch(r"<([^.>]+)\.([^,>]+),([^>]+)>\s*(.*)", line)
        if not r or r[3][1] != "L": continue
        parts, bad = segments(re.sub(r"<![^>]*>", "", r[4])); ws = [w for p in parts for w in p]
        note = re.findall(r"<!([^>]*)>", r[4])
        if ws: out.append((r[1], r[3][1:], ws, meta[r[1]], len(out), note[0] if note else "", bad))
    return out


def ed1(a, b):
    if a == b: return True
    if abs(len(a) - len(b)) > 1: return False
    if len(a) == len(b): return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b): a, b = b, a
    return any(b[:k] + b[k + 1:] == a for k in range(len(b)))


def own_page(labs, text, match, reps=2000):
    """labs {page:[words]}, text {page:[tokens]}: rate of label-token matches per 100 tokens,
    own page over the mean of other pages. Page permutation p."""
    P = [p for p in labs if p in text and labs[p]]; n = len(P)
    M = np.array([[np.mean([sum(match(l, w) for w in text[q]) for l in labs[p]]) / len(text[q]) * 100 for q in P] for p in P])
    H = np.array([[np.mean([any(match(l, w) for w in text[q]) for l in labs[p]]) for q in P] for p in P])
    k = np.array([len(labs[p]) for p in P], float)
    def stat(perm, Z): return (Z[np.arange(n), perm] * k).sum() / k.sum()
    def one(Z):
        o = stat(np.arange(n), Z); nu = np.array([stat(rng.permutation(n), Z) for _ in range(reps)])
        return dict(own=round(float(o), 3), null=round(float(nu.mean()), 3), ratio=round(float(o / nu.mean()), 2) if nu.mean() else None, sd_ratio=round(float(nu.std() / nu.mean()), 2) if nu.mean() else None,
                    p=round(float((1 + (nu >= o - 1e-12).sum()) / (1 + reps)), 3))
    return dict(pages=n, labels=int(k.sum()), rate=one(M), hit=one(H))


def dup(groups, reps=2000):
    """repeated label pairs inside a panel vs dealt at random among panels"""
    f = [w for g in groups for w in g]; sz = np.cumsum([len(g) for g in groups])[:-1]
    ids = np.unique(f, return_inverse=True)[1]
    c = lambda a: sum(int((v * (v - 1) // 2).sum()) for v in (np.unique(x, return_counts=True)[1] for x in np.split(a, sz)))
    o = c(ids); nu = np.array([c(rng.permutation(ids)) for _ in range(reps)])
    return dict(n=len(f), types=len(set(f)), within=o, null=round(float(nu.mean()), 2), ci=np.percentile(nu, [2.5, 97.5]).tolist(),
                p_fewer=round(float((1 + (nu <= o).sum()) / (1 + reps)), 3), p_more=round(float((1 + (nu >= o).sum()) / (1 + reps)), 3))


def near_dup(groups, reps=1000):
    """pairs at edit distance exactly 1 inside a panel vs random dealing"""
    f = [w for g in groups for w in g]; n = len(f); sz = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    E = np.array([[a != b and ed1(a, b) for b in f] for a in f])
    o = (E & (sz[:, None] == sz[None])).sum() // 2; nu = []
    for _ in range(reps): s = rng.permutation(sz); nu.append((E & (s[:, None] == s[None])).sum() // 2)
    nu = np.array(nu); return dict(within=int(o), null=round(float(nu.mean()), 1), sd=round(float(nu.std()), 1), p_more=round(float((1 + (nu >= o).sum()) / (1 + reps)), 3))


def kinds(rows, a, b, reps=2000):
    """form vs object kind, permuting kind labels WITHIN page"""
    d = [r for r in rows if r[1] in (a, b)]; pg = defaultdict(list)
    for r in d: pg[r[0]].append(r)
    pg = {p: v for p, v in pg.items() if len({r[1] for r in v}) == 2}
    d = [r for v in pg.values() for r in v]; page = np.array([r[0] for r in d]); k = np.array([r[1] == a for r in d])
    F = {"starts_o": lambda w: w[0] == "o", "starts_ok/ot": lambda w: w[:2] in ("ok", "ot"), "starts_gallows": lambda w: w[0] in "ktpf", "starts_ch/sh": lambda w: w[:2] in ("ch", "sh"),
         "ends_y": lambda w: w[-1] == "y", "ends_dy": lambda w: w[-2:] == "dy", "ends_l/r": lambda w: w[-1] in "lr", "ends_n/m": lambda w: w[-1] in "nm", "length": len}
    out = {"n": [int(k.sum()), int((~k).sum())], "pages": len(pg)}
    for name, f in F.items():
        x = np.array([float(f(r[2][0])) if not name.startswith("ends") else float(f(r[2][-1])) for r in d])
        o = x[k].mean() - x[~k].mean(); nu = []
        for _ in range(reps):
            kk = k.copy()
            for p in pg: i = np.where(page == p)[0]; kk[i] = rng.permutation(kk[i])
            nu.append(x[kk].mean() - x[~kk].mean())
        nu = np.array(nu); c = nu.mean()
        out[name] = [round(float(x[k].mean()), 2), round(float(x[~k].mean()), 2), "p=%.3f" % ((1 + (abs(nu - c) >= abs(o - c) - 1e-12).sum()) / (1 + reps))]
    return out


if __name__ == "__main__":
    res = {}
    strata = {"Pharma labels (hand1,A)": dict(L="A", H="1", I="P"), "Bio labels (hand2,B)": dict(L="B", H="2", I="B")}
    for ed in ("ZL", "IT"):
        L = labels(ed)
        for name, w in strata.items():
            text = defaultdict(list)
            for x in voynich(ed, **w): text[x.page] += x.words
            lab = defaultdict(list)
            for r in L:
                if r[0] in text: lab[r[0]] += [q for q in r[2] if len(q) >= 3]
            res[f"L1 {ed} {name} exact"] = own_page(lab, text, lambda a, b: a == b)
            res[f"L1 {ed} {name} within one edit"] = own_page(lab, text, ed1)
            res[f"L2 {ed} {name}"] = {"dup": dup(list(lab.values())), "near": near_dup(list(lab.values()))}
        # zodiac: labels against ring text of the same panel
        text_all = verified(DATA / NAMES[ed]); ring = defaultdict(list); lab = defaultdict(list)
        for line in text_all.splitlines():
            r = re.fullmatch(r"<([^.>]+)\.([^,>]+),([^>]+)>\s*(.*)", line)
            if r and r[3][1:] == "Cc": ring[r[1]] += [w for p in segments(re.sub(r"<![^>]*>", "", r[4]))[0] for w in p]
        for r in L:
            if r[1] == "Lz": lab[r[0]] += [q for q in r[2] if len(q) >= 3]
        res[f"L1 {ed} Zodiac labels vs ring text exact"] = own_page(lab, ring, lambda a, b: a == b)
        res[f"L1 {ed} Zodiac labels vs ring text within one edit"] = own_page(lab, ring, ed1)
        res[f"L2 {ed} Zodiac"] = {"dup": dup(list(lab.values())), "near": near_dup(list(lab.values()))}
        res[f"L3 {ed} container(Lc) vs fragment(Lf)"] = kinds(L, "Lc", "Lf")
        res[f"L3 {ed} nymph(Ln) vs tub(Lt)"] = kinds(L, "Ln", "Lt")
    # power: Macer names on 14-16 poured pages
    M = list(macer().items()); size = [150] * 14
    stem = lambda a, b: a[:max(4, len(a) - 3)] == b[:max(4, len(a) - 3)]
    for share in (1.0, .5, .25):
        ps = []
        for _ in range(40):
            pick = rng.choice(len(M), 14 * 4, replace=False).reshape(14, 4)  # 4 plants a page, ~37 words each
            text, lab = {}, {}
            for i, g in enumerate(pick):
                t = []
                for j in g: b = tokens(M[j][1]); t += b[:37] if len(b) > 37 else b
                text[i] = t; lab[i] = [tokens(M[j if rng.random() < share else rng.integers(len(M))][0])[0] for j in np.repeat(g, 3)[:12]]
            ps.append(own_page(lab, text, stem, 300))
        res[f"L1 POWER macer names, share linked {share}"] = dict(power=round(float(np.mean([p["rate"]["p"] <= .05 for p in ps])), 2), median_ratio=round(float(np.median([p["rate"]["ratio"] or 0 for p in ps])), 2))
    for k, v in res.items(): print(k, v)
    save("r1_seman_labels", res)
