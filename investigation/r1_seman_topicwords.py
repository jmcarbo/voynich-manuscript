"""Does the herbal have any word that behaves like the name or topic of one page?

 W1 Words concentrated on one page: types with >=3 tokens in the stratum, at least 3/4 of them on a
    single page. Null: words dealt at random over the pages. N,K (one plant a page): clear excess, and
    the uses spread over the page. S: excess too, but the uses stand close together. C homophonic, T, G: none.
 W2 The same words: mean gap between uses, against the same number of random places on that page.
 W3 Labels of plant parts as page words: for pharma label types used 2-12 times in the herbal, chance
    that two uses share a page, against non-label words of equal frequency and length.
    N,K: label words (plant names) are the most page-bound words. Macer headings are the control.
 W4 Power of the label test (own page against other pages) when only 5% or 10% of labels are linked.
"""
from investigation.r1_seman_labels import *
from investigation.r1_seman_pagejump import pages, pour


def conc(P, reps=200):
    toks = [w for p in P for w in p]; ids = {w: i for i, w in enumerate(sorted(set(toks)))}; t = np.array([ids[w] for w in toks]); pg = np.repeat(np.arange(len(P)), [len(p) for p in P])
    def f(t):
        T = np.zeros((len(ids), len(P)), int); np.add.at(T, (t, pg), 1); n = T.sum(1); return (n >= 3) & (T.max(1) >= .75 * n), T
    m, T = f(t); nu = np.array([f(rng.permutation(t))[0].sum() for _ in range(reps)]); names = list(ids); gaps, exp, who = [], [], []
    for i in np.where(m)[0]:
        p = T[i].argmax(); pos = np.array([k for k, w in enumerate(P[p]) if w == names[i]]); L = len(P[p]); k = len(pos)
        gaps.append(np.diff(pos).mean()); exp.append((L + 1) / (k + 1)); who.append((names[i], int(T[i].max()), int(T[i].sum())))
    return dict(tokens=len(toks), found=int(m.sum()), null=round(float(nu.mean()), 1), null95=float(np.percentile(nu, 97.5)), gap_over_random=round(float(np.mean(gaps) / np.mean(exp)), 2) if gaps else None, words=who[:25])


def bound(P, special, reps=1000):
    T = defaultdict(Counter)
    for i, p in enumerate(P):
        for w in p: T[w][i] += 1
    n = {w: sum(c.values()) for w, c in T.items()}; same = {w: sum(v * (v - 1) for v in c.values()) / (n[w] * (n[w] - 1)) for w, c in T.items() if 2 <= n[w] <= 12}
    S = [w for w in same if w in special]; pool = defaultdict(list)
    for w in same:
        if w not in special: pool[n[w], min(len(w), 7)].append(w); pool[n[w]].append(w)
    if not S: return {"n": 0}
    o = np.mean([same[w] for w in S]); nu = [np.mean([same[(lambda c: c[rng.integers(len(c))])(pool.get((n[w], min(len(w), 7))) or pool[n[w]] or [w])] for w in S]) for _ in range(reps)]
    return dict(n=len(S), same_page=round(float(o), 3), matched=round(float(np.mean(nu)), 3), sd=round(float(np.std(nu)), 3), p=round(float((1 + sum(x >= o for x in nu)) / (1 + reps)), 3))


if __name__ == "__main__":
    res = {}; HAp = {}
    for ed in ("ZL", "IT"):
        HA = pages(voynich(ed, L="A", H="1", I="H")); HAp[ed] = HA; res[f"W1 {ed} HerbalA/1"] = conc(HA); res[f"W1 {ed} HerbalB/2"] = conc(pages(voynich(ed, L="B", H="2", I="H")))
        lab = {q for r in labels(ed) if r[1] in ("Lf", "Lc") for q in r[2] if len(q) >= 3}; star = {q for r in labels(ed) if r[1] in ("Lz", "Ls") for q in r[2] if len(q) >= 3}
        allH = pages(voynich(ed, I="H")); res[f"W3 {ed} pharma labels in Herbal A"] = bound(HA, lab); res[f"W3 {ed} pharma labels in all herbal"] = bound(allH, lab); res[f"W3 {ed} zodiac/star labels in Stars"] = bound(pages(voynich(ed, I="S")), star)
    sz = [len(p) for p in HAp["ZL"]]; M = list(macer().items())
    res["W1 MSG macer/plant"] = conc(pour([tokens(b) for _, b in M], sz)); heads = {w for t, _ in M for w in tokens(t)}
    res["W3 MSG macer headings"] = bound(pour([tokens(b) for _, b in M], sz), heads)
    art = [tokens(x) for x in re.split(r"\n\s*\n\d+\. ", natural_text("it_artusi_recipes"))]; art = [p for p in art if len(p) >= 40][20:115]; res["W1 MSG artusi/recipe"] = conc(pour(art, sz))
    ok = {x.page for x in voynich("ZL", L="A", H="1", I="H")}
    for g in generated_names(): res[("W1 MSG " if "naibbe" in g else "W1 NONE ") + g] = conc(pages([x for x in generated(g) if x.page in ok]))
    stem = lambda a, b: a[:max(4, len(a) - 3)] == b[:max(4, len(a) - 3)]
    for share in (.1, .05):
        ps = []
        for _ in range(60):
            pick = rng.choice(len(M), 60, replace=False).reshape(15, 4); text, lab = {}, {}
            for i, g in enumerate(pick):
                text[i] = [w for j in g for w in tokens(M[j][1])[:37]]; lab[i] = [tokens(M[j if rng.random() < share else rng.integers(len(M))][0])[0] for j in np.repeat(g, 4)]
            ps.append(own_page(lab, text, stem, 200)["rate"])
        res[f"W4 power, {share} of 240 labels linked"] = dict(power=round(float(np.mean([p["p"] <= .05 for p in ps])), 2), ratio=np.percentile([p["ratio"] or 0 for p in ps], [10, 50, 90]).round(2).tolist())
    for k, v in res.items(): print(k, v)
    save("r1_seman_topicwords", res)
