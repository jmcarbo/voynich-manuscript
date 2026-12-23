"""What makes labels of one panel alike, and do labels fit their page better than any word does?

 A Panel cohesion: same-panel minus different-panel form similarity (pairs >3 apart), length removed.
   Names (N) of distinct things: near 0 (see proper-name control). A shared class word in every
   label (N,K) or copying (S): positive. Homophonic cipher: ~0.
 B Zodiac cohesion against panel distance in book order. Drift/copying (S): similarity falls with
   distance. A sign-specific class word (N,K): same-panel excess, no gradient between signs;
   the two Aries panels and the two Taurus panels should match each other as same-sign panels.
 C Pseudo-labels: paragraph tokens drawn from the page, matched for length, scored against the rest
   of their page like real labels. Names of the pictured things (N,K): labels exceed pseudo-labels.
   Labels as more of the same text (S,G,T): equal or lower.
"""
from investigation.r1_seman_zodiac import *

ORDER = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]


def residual(ws):
    S = simmat(ws); L = np.array([min(len(w), 10) for w in ws]); key = np.minimum.outer(L, L) * 20 + np.maximum.outer(L, L); R = S.copy(); off = ~np.eye(len(ws), dtype=bool)
    for k in np.unique(key): m = (key == k) & off; R[m] -= S[m].mean() if m.any() else 0
    return R


def cohesion(groups, reps=500):
    ws = [w for g in groups for w in g]; R = residual(ws); g = np.repeat(np.arange(len(groups)), [len(x) for x in groups]); far = abs(np.subtract.outer(np.arange(len(ws)), np.arange(len(ws)))) > 3
    def f(q): e = q[:, None] == q[None]; return R[e & far].mean() - R[~e].mean()
    o = f(g); n = np.array([f(rng.permutation(g)) for _ in range(reps)])
    bs = []
    for _ in range(200):  # resample panels
        pick = rng.choice(len(groups), len(groups)); a = [np.where(g == k)[0] for k in pick]
        w = np.mean([R[np.ix_(x, x)][far[np.ix_(x, x)]].mean() for x in a if len(x) > 4]); b = np.mean([R[np.ix_(x, g != k)].mean() for x, k in zip(a, pick)]); bs.append(w - b)
    return dict(n=len(ws), panels=len(groups), effect=round(float(o), 4), z=round(float((o - n.mean()) / n.std()), 1), p=round(float((1 + (n >= o).sum()) / (1 + reps)), 3), panel_boot=np.percentile(bs, [2.5, 97.5]).round(3).tolist())


def gradient(groups, reps=2000):
    ws = [w for g in groups for w in g]; R = residual(ws); g = np.repeat(np.arange(len(groups)), [len(x) for x in groups]); K = len(groups)
    C = np.array([[R[np.ix_(g == a, g == b)].mean() for b in range(K)] for a in range(K)]); iu = np.triu_indices(K, 1); D = np.subtract.outer(np.arange(K), np.arange(K)); D = abs(D)
    f = lambda p: np.corrcoef(C[np.ix_(p, p)][iu], D[iu])[0, 1]; o = f(np.arange(K)); n = np.array([f(rng.permutation(K)) for _ in range(reps)])
    return dict(r=round(float(o), 2), p=round(float((1 + (n <= o).sum()) / (1 + reps)), 4), by_distance={int(d): round(float(C[iu][D[iu] == d].mean()), 3) for d in range(1, K)}), C


def pseudo(lab, text, match, reps=60):
    """own/other-page ratio for labels, and for page tokens posing as labels (their own token removed)"""
    P = [p for p in lab if p in text and lab[p]]; pools = {p: defaultdict(list) for p in P}
    for p in P:
        for i, w in enumerate(text[p]): pools[p][min(len(w), 8)].append(i)
    memo = {}; raw = match
    counts = {p: Counter(text[p]) for p in P}
    def hits(w, p):
        if (w, p) not in memo: memo[w, p] = sum(c for t, c in counts[p].items() if raw(w, t))
        return memo[w, p]
    def ratio(items):  # items {page: [(word, index to skip)]}
        own = oth = 0.
        for p in P:
            for w, skip in items[p]:
                own += (hits(w, p) - (skip is not None)) / (len(text[p]) - (skip is not None))
                oth += np.mean([hits(w, q) / len(text[q]) for q in P if q != p])
        return own / oth
    real = ratio({p: [(w, None) for w in lab[p]] for p in P}); ps = []
    for _ in range(reps):
        it = {}
        for p in P: it[p] = [(text[p][i], i) for i in (int(rng.choice(pools[p].get(min(len(w), 8)) or range(len(text[p])))) for w in lab[p])]
        ps.append(ratio(it))
    return dict(labels=round(float(real), 2), page_words=[round(float(np.mean(ps)), 2), round(float(np.std(ps)), 2)], p_labels_higher=round(float((1 + (np.array(ps) >= real).sum()) / (1 + reps)), 3))


if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        z = defaultdict(list)
        for p, r in rings(ed): z[p] += r
        Z = [z[p] for p in ORDER]; res[f"A {ed} zodiac"] = cohesion(Z); res[f"B {ed} zodiac"], C = gradient(Z)
        res[f"B {ed} same-sign pairs"] = {"Aries f70v1-f71r": round(float(C[1, 2]), 3), "Taurus f71v-f72r1": round(float(C[3, 4]), 3), "other adjacent": [round(float(C[i, i + 1]), 3) for i in range(11) if i not in (1, 3)]}
        ft = {"ot": lambda w: w[:2] == "ot", "ok": lambda w: w[:2] == "ok", "al/ar in it": lambda w: "al" in w or "ar" in w, "ee/ed/eo": lambda w: "ee" in w or "ed" in w or "eo" in w, "ends y": lambda w: w[-1] == "y"}
        res[f"B {ed} style by panel"] = {p: {k: round(float(np.mean([f(w) for w in z[p]])), 2) for k, f in ft.items()} for p in ORDER}
        by = {k: defaultdict(list) for k in ("pharma", "bio")}
        for r in labels(ed):
            if r[3].get("I") == "P": by["pharma"][r[0]].append("".join(r[2]))
            if r[3].get("I") == "B": by["bio"][r[0]].append("".join(r[2]))
        for k in by: res[f"A {ed} {k}"] = cohesion([v for v in by[k].values() if len(v) >= 5])
        for name, w, key in (("pharma", dict(L="A", H="1", I="P"), "P"), ("bio", dict(L="B", H="2", I="B"), "B")):
            text = defaultdict(list); lab = defaultdict(list)
            for x in voynich(ed, **w): text[x.page] += x.words
            for r in labels(ed):
                if r[0] in text: lab[r[0]] += [q for q in r[2] if len(q) >= 3]
            for mn, m in (("exact", lambda a, b: a == b), ("one_edit", ed1)): res[f"C {ed} {name} {mn}"] = pseudo(lab, text, m)
    sz = [len(z[p]) for p in ORDER]
    caps = list(OrderedDict.fromkeys(w.lower() for w in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{3,}", natural_text("la_vulgate_nt"))))
    def cut(ws, step=1): 
        o, i = [], 0
        for n in sz: o.append(ws[i:i + n]); i += n * step
        return o
    res["A MSG proper names in text order"] = cohesion(cut(caps))
    res["A MSG artusi running text"] = cohesion(cut(tokens(natural_text("it_artusi_recipes"))[3000:], 8))
    res["A Voynich stars running text"] = cohesion(cut(words(voynich("ZL", L="B", H="3", I="S")), 8))
    res["A Voynich herbal A running text"] = cohesion(cut(words(voynich("ZL", L="A", H="1", I="H")), 8))
    res["A NONE timm running text"] = cohesion(cut(words(generated("timm")), 8)); res["B NONE timm"], _ = gradient(cut(words(generated("timm")), 8))
    res["A MSG naibbe running text"] = cohesion(cut(words(generated("naibbe_pliny")), 8))
    for k, v in res.items(): print(k, v)
    save("r1_seman_cohesion", res)
