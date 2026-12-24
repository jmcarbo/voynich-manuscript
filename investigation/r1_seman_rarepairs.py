"""Rare-word burstiness by page, in every section and against all 23 readable controls.

A word used exactly twice in a stretch of text: how often are both uses on one page, relative to
chance (R2 = observed / expected if the two uses fell at random)? And for words used once or twice,
how often is a DIFFERENT word one edit away on the same page, relative to chance (Rnear)?
 N,K: R2 far above 1 in any language and genre; Rnear near 1 except where inflection is rich.
 C: monoalphabetic as N; homophonic or verbose with free choice: both near 1.
 S: exact copying gives R2 far above 1; copying with change gives Rnear > 1.
 T,G with no memory: both near 1.
Each control uses the same page geometry, so page length effects cancel. Page bootstrap intervals.
"""
from investigation.r1_seman_labels import *
from investigation.r1_seman_pagejump import near_codes, pages


def R(P, boot=300):
    toks = [w for p in P for w in p]; voc = sorted(set(toks)); ix = {w: i for i, w in enumerate(voc)}; pg = np.repeat(np.arange(len(P)), [len(p) for p in P]); N = len(toks)
    n = np.array([len(p) for p in P], float); chance = (n * (n - 1)).sum() / (N * (N - 1)); where = defaultdict(list)
    for w, p in zip(toks, pg): where[ix[w]].append(p)
    two = [v for v in where.values() if len(v) == 2]; same = np.array([v[0] for v in two if v[0] == v[1]], int)
    V = len(voc); a, b = np.divmod(near_codes(voc), V) if V else ([], []); k = 0; tot = 0; hp = []
    for i, j in zip(a, b):
        if i < j and len(where[i]) <= 2 and len(where[j]) <= 2 and len(voc[i]) >= 4 and len(voc[j]) >= 4:
            for p in where[i]:
                for q in where[j]: tot += 1; hp += [p] if p == q else []
    hp = np.array(hp, int); s2, sn = np.bincount(same, minlength=len(P)), np.bincount(hp, minlength=len(P)); bs = np.array([(s2[r].sum(), sn[r].sum()) for r in rng.integers(0, len(P), (boot, len(P)))])
    e2, en = len(two) * chance, tot * chance; ci = lambda x, e: [round(float(v / e), 2) for v in np.percentile(x, [2.5, 97.5])] if e else None
    return dict(R2=round(len(same) / e2, 2) if e2 else None, R2_ci=ci(bs[:, 0], e2), same=len(same), twice=len(two), Rnear=round(len(hp) / en, 2) if en else None, Rnear_ci=ci(bs[:, 1], en), near_same=len(hp), near_pairs=tot, pages=len(P))


if __name__ == "__main__":
    res = {}; strata = {"HerbalA/1": dict(L="A", H="1", I="H"), "PharmaA/1": dict(L="A", H="1", I="P"), "HerbalB/2": dict(L="B", H="2", I="H"), "Bio/2": dict(L="B", H="2", I="B"), "Stars/3": dict(L="B", H="3", I="S")}
    ctrl = {n: natural(n) for n in natural_names()} | {g: generated(g) for g in generated_names()}
    for s, w in strata.items():
        keep = {x.page for x in voynich("ZL", **w)}
        for ed in ("ZL", "IT"): res[f"{s} {ed}"] = r = R(pages(voynich(ed, **w))); print(s, ed, r)
        nat = {}
        for n in ctrl:
            # each control is cut afresh into this stratum's pages, from the start of its stream
            fr = voynich("ZL", **w); st = words(ctrl[n]); L = wrap(st, fr); r = R(pages(L), 50) if len(pages(L)) == len(keep) else None
            if r: nat[n] = (r["R2"], r["Rnear"])
        res[f"{s} controls"] = nat; v = np.array([x[0] for k, x in nat.items() if k not in generated_names() and x[0] is not None]); u = np.array([x[1] for k, x in nat.items() if k not in generated_names() and x[1] is not None])
        print(f"   natural n={len(v)} R2 min/median/max {v.min():.2f} {np.median(v):.2f} {v.max():.2f} lowest: {sorted((x[0], k) for k, x in nat.items() if k not in generated_names())[:3]} | Rnear min/med/max {u.min():.2f} {np.median(u):.2f} {u.max():.2f} |", {g: nat.get(g) for g in generated_names()})
    G = gibberish(); o = e = c = 0; per = []
    for name, L in G.items():
        t = [w for x in L for w in x]; P = [t[i:i + 84] for i in range(0, len(t) - 40, 84)]
        if len(P) >= 2: r = R(P, 10); per.append(r); 
    ex = sum(r["same"] / r["R2"] if r["R2"] else r["twice"] * .4 for r in per); res["gibberish, 84-token pages within volunteer"] = dict(volunteers=len(per), observed=sum(r["same"] for r in per), expected=round(ex, 1), pages_each=round(float(np.mean([r["pages"] for r in per])), 1)); print("gibberish", res["gibberish, 84-token pages within volunteer"])
    save("r1_seman_rarepairs", res)
