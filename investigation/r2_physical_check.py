"""Round 2, physical: attempts to break the two positive results of r2_physical_pen, plus test E.

Result 1: the two leaves of a folded sheet match in ink density and stroke width.
  Threat: they are one piece of skin, and skin changes how dark and wide ink looks.
  Check: remove page density and stroke width predictable from the skin's own
  colour (median R, G, B of bare parchment, linear). Prediction if skin explains it: ratio
  returns to 1. If the match survives it is evidence of one sitting, though
  absorbency without colour would still escape this check.
Result 2: herbal A pages on different sheets that differ in ink also differ in
  spelling habits (r = .22). Threats: number of words (short texts look more
  distant), skin colour, the late herbal quires, one transcription.
  Rule: it stands only if p < .05 with word counts and skin colour partialled
  out, in ZL and IT, and in the first seven quires alone.
Test E, stated before it was run. On each quire 20 page take the largest local break in
  ink density (six rows each side) and ask where the change in glyph bigrams across
  the same line (eight lines each side) ranks among that page's splits. If text
  habits restart with a new sitting or mixture of ink, mean rank > .5.
"""

from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from investigation.common import save, voynich
from investigation.r2_physical_fetch import IMG, pages
from investigation.r2_physical_ink import extract, lines_of, page_features, path_of
from investigation.r2_physical_pen import js, profile, sheet_effect, splits


def skin(path):
    c = path.with_suffix(".skin.npy")
    if not c.exists():
        im = Image.open(path)
        im.draft("RGB", (700, 900))
        a = np.asarray(im.convert("RGB"), float).reshape(-1, 3)
        g = a[(a[:, 1] > 110) & (a[:, 0] >= a[:, 1]) & (a[:, 1] >= a[:, 2]) & (a[:, 0] < 1.5 * a[:, 2])]
        np.save(c, np.median(g, 0))
    return np.load(c)


def build(ps, F, K, edition, ctrl):
    by = defaultdict(list)
    for x in voynich(edition):
        by[x.page].append(x)
    ps = [p for p in ps if p in by]
    X = {}
    for side in "rv":
        s = [p for p in ps if p[-1] == side]
        M = np.array([F[p] for p in s])
        if ctrl:
            Z = np.c_[np.ones(len(s)), np.array([K[p] for p in s])]
            M = M - Z @ np.linalg.lstsq(Z, M, rcond=None)[0]
        for p, z in zip(s, (M - M.mean(0)) / M.std(0)):
            X[p] = z
    L = defaultdict(list)
    for p in ps:
        L[int(p[1:-1])].append(p)
    rows = []
    for n, q in sorted(L.items()):
        m = by[q[0]][0].meta
        t = sum((profile(by[p]) for p in q), Counter())
        rows.append(dict(n=n, Q=m["Q"], S=m["Q"] + m["B"], x=np.mean([X[p] for p in q], 0), t=t, k=np.mean([K[p] for p in q], 0), words=sum(len(x.words) for p in q for x in by[p])))
    return rows


def mantel(R, col, rng, within=False, extra=True, n=2000):
    Q, S = np.array([r["Q"] for r in R]), np.array([r["S"] for r in R])
    N, V = np.array([r["n"] for r in R], float), np.log([r["words"] for r in R])
    X, K = np.array([r["x"][col] for r in R]).reshape(len(R), -1), np.array([r["k"] for r in R])
    a, b = np.triu_indices(len(R), 1)
    ok = (S[a] != S[b]) & ((Q[a] == Q[b]) | (not within))
    a, b = a[ok], b[ok]
    Z = [np.ones(len(a)), (Q[a] != Q[b]).astype(float), np.log(1 + np.abs(N[a] - N[b]))]
    if extra:
        Z += [V[a] + V[b], np.abs(V[a] - V[b]), *np.abs(K[a] - K[b]).T]
    Z = np.array(Z).T
    H = lambda y: y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    t = H(np.array([js(R[i]["t"], R[j]["t"]) for i, j in zip(a, b)]))
    d = lambda P: np.sqrt(((X[P[a]] - X[P[b]]) ** 2).sum(1))
    r0 = np.corrcoef(H(d(np.arange(len(R)))), t)[0, 1]
    groups = defaultdict(list)
    for s in dict.fromkeys(S):
        ix = np.where(S == s)[0]
        groups[(len(ix), Q[ix[0]] if within else 0)].append(ix)
    null = []
    for _ in range(n):
        P = np.arange(len(R))
        for g in groups.values():
            for i, j in enumerate(rng.permutation(len(g))):
                P[g[i]] = g[j]
        null.append(np.corrcoef(H(d(P)), t)[0, 1])
    null = np.array(null)
    return dict(r=round(float(r0), 3), pairs=len(a), sheets=len(set(S)), sd=round(float(null.std()), 3), p=round(float((1 + (null >= r0).sum()) / (n + 1)), 4))


if __name__ == "__main__":
    rng = np.random.default_rng(22)
    todo = pages()
    meta = {x.page: x.meta for x in voynich()}
    U = {p: extract(path_of(i)) for p, i in todo.items()}
    F = {p: page_features(u) for p, u in U.items() if len(u) > 100}
    K = {p: skin(path_of(todo[p])) for p in F}
    res = {}
    sets = {
        "herbal A": [p for p in F if meta[p].get("H") == "1" and meta[p].get("I") == "H"],
        "bio": [p for p in F if meta[p].get("I") == "B"],
        "stars": [p for p in F if meta[p].get("Q") == "T"],
    }
    early = [p for p in sets["herbal A"] if meta[p]["Q"] in "ABCDEFG"]
    print("early herbal pages", len(early), "of", len(sets["herbal A"]))
    M = np.array([[*F[p], *K[p]] for p in sets["herbal A"]])
    print("page correlation of density, stroke, height with skin R,G,B", np.round(np.corrcoef(M.T)[:3, 3:], 2).tolist())
    dist = lambda V: np.sqrt(((V[:, None] - V[None]) ** 2).sum(-1))
    for name, ps in sets.items():
        for ctrl in (False, True):
            R = build(ps, F, K, "ZL", ctrl)
            X = np.array([r["x"] for r in R])
            for j, f in enumerate(("density", "stroke", "height")):
                r = sheet_effect(R, dist(X[:, [j]]), rng)
                res[f"C_{name}_{f}_{'skin removed' if ctrl else 'raw'}"] = r
                print("C", name, f, "skin removed" if ctrl else "raw", round(r["ratio"], 2), "null", np.round(r["null"], 2), "p", round(r["p"], 4), "pairs", r["pairs"])
        Y = np.array([r["k"] for r in R])
        r = sheet_effect(R, dist((Y - Y.mean(0)) / Y.std(0)), rng)
        res[f"C_{name}_skin itself"] = r
        print("C", name, "skin colour itself", round(r["ratio"], 2), "p", round(r["p"], 4))
    for ed in ("ZL", "IT"):
        for nm, ps in (("herbal A", sets["herbal A"]), ("early herbal A", early)):
            for ctrl in (False, True):
                R = build(ps, F, K, ed, ctrl)
                for cn, col in (("all", [0, 1, 2]), ("density", [0])):
                    for wq in (False, True):
                        r = mantel(R, col, rng, wq)
                        res[f"D_{ed}_{nm}_{ctrl}_{cn}_{wq}"] = r
                        print("D", ed, nm, "skin-corrected ink" if ctrl else "raw ink", cn, "within quire" if wq else "all pairs", r)
    # which leaves carry it
    R = build(sets["herbal A"], F, K, "ZL", True)
    DT = np.array([[js(r["t"], s["t"]) for s in R] for r in R])
    J = np.eye(len(R)) - 1 / len(R)
    v = np.linalg.eigh(-J @ (DT**2) @ J / 2)[1][:, -1]
    q = [r["Q"] for r in R]
    print("leaf ink density v first text axis r", round(float(np.corrcoef(v, [r["x"][0] for r in R])[0, 1]), 2), {k: round(float(np.mean([r["x"][0] for r in R if r["Q"] == k])), 2) for k in sorted(set(q))})
    # E
    by = defaultdict(list)
    for x in voynich():
        by[x.page].append(x)
    ranks, big = [], []
    for p in sets["stars"]:
        rows, ls = lines_of(U[p]), by[p]
        if len(rows) < 20 or len(ls) < 24:
            continue
        L = splits(rows, local=6)
        i = int(np.nanargmax(L[:, 1])) + 6
        at = int(round(i / len(rows) * len(ls)))
        cuts = range(8, len(ls) - 7)
        d = {c: js(profile(ls[c - 8 : c]), profile(ls[c : c + 8])) for c in cuts}
        at = min(max(at, 8), len(ls) - 8)
        near = max(d[c] for c in (at - 1, at, at + 1) if c in d)
        moving = [max(d[c] for c in (k - 1, k, k + 1) if c in d) for k in cuts]
        rank = float(np.mean(np.array(moving) < near) + 0.5 * np.mean(np.array(moving) == near))
        ranks.append(rank)
        big.append(float(L[i - 6, 1]))
        print("E", p, "ink break at line", at, "of", len(ls), "D", round(big[-1], 1), "text rank", round(rank, 2))
    ranks, big = np.array(ranks), np.array(big)
    res["E"] = dict(mean=float(ranks.mean()), se=float(1 / np.sqrt(12 * len(ranks))), n=len(ranks), top_half=float(ranks[big > np.median(big)].mean()))
    print("E mean rank", res["E"])
    save("r2_physical_check", res)
