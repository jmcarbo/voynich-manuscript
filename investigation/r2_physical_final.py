"""Round 2, physical: three closing checks and the base-rate arithmetic.

F1. The ink-spelling link with every pair on different sheets but sheets permuted only
  inside their own quire. Earlier p values shuffled sheets between quires, which
  is too lenient because both ink and spelling are clustered by quire. Rule: this p is
  the one to report. 'strict' also partials out skin colour and word counts.
F2. Is the sheet match in spelling just the sheet match in ink? Re-run the sheet
  test on text distance after removing pen distance.
F3. Power of test E: text after the ink break replaced by the text of a page on another
  sheet. And f115r: text rank of the split after line 12 and after line 18.
F4. Base rates. Beta(1,1) posterior for 'readable' over independent makers, not books,
  times a judged factor for costly work by several scribes, times a judged factor for a century without a
  solution. The factors are opinions and are swept, not estimated.
"""

from collections import defaultdict

import numpy as np

from investigation.common import save, voynich
from investigation.r2_physical_check import build, skin
from investigation.r2_physical_fetch import pages
from investigation.r2_physical_ink import extract, lines_of, page_features, path_of
from investigation.r2_physical_pen import js, profile, sheet_effect, splits

rng = np.random.default_rng(23)
todo = pages()
meta = {x.page: x.meta for x in voynich()}
F = {p: page_features(extract(path_of(i))) for p, i in todo.items()}
K = {p: skin(path_of(todo[p])) for p in F}
res = {}
sets = {
    "herbal A": [p for p in F if meta[p].get("H") == "1" and meta[p].get("I") == "H"],
    "bio": [p for p in F if meta[p].get("I") == "B"],
    "stars": [p for p in F if meta[p].get("Q") == "T"],
}


def f1(R, col, strict, n=3000):
    Q, S = np.array([r["Q"] for r in R]), np.array([r["S"] for r in R])
    N, V = np.array([r["n"] for r in R], float), np.log([r["words"] for r in R])
    X, k = np.array([r["x"][col] for r in R]).reshape(len(R), -1), np.array([r["k"] for r in R])
    a, b = np.triu_indices(len(R), 1)
    a, b = a[S[a] != S[b]], b[S[a] != S[b]]
    Z = [np.ones(len(a)), (Q[a] != Q[b]).astype(float), np.log(1 + np.abs(N[a] - N[b]))]
    if strict:
        Z += [V[a] + V[b], np.abs(V[a] - V[b]), *np.abs(k[a] - k[b]).T]
    Z = np.array(Z).T
    H = lambda y: y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    t = H(np.array([js(R[i]["t"], R[j]["t"]) for i, j in zip(a, b)]))
    stat = lambda P: np.corrcoef(H(np.sqrt(((X[P[a]] - X[P[b]]) ** 2).sum(1))), t)[0, 1]
    g = defaultdict(list)
    for s in dict.fromkeys(S):
        ix = np.where(S == s)[0]
        g[(len(ix), Q[ix[0]])].append(ix)
    r0, null = stat(np.arange(len(R))), []
    for _ in range(n):
        P = np.arange(len(R))
        for q in g.values():
            for i, j in enumerate(rng.permutation(len(q))):
                P[q[i]] = q[j]
        null.append(stat(P))
    null = np.array(null)
    return dict(r=round(float(r0), 3), null_mean=round(float(null.mean()), 3), sd=round(float(null.std()), 3), p=round(float((1 + (null >= r0).sum()) / (n + 1)), 4))


for ed in ("ZL", "IT"):
    for strict in (False, True):
        R = build(sets["herbal A"], F, K, ed, strict)
        for cn, col in (("all pen", [0, 1, 2]), ("density", [0])):
            res[f"F1_{ed}_{strict}_{cn}"] = r = f1(R, col, strict)
            print("F1 herbal A", ed, "strict" if strict else "plain", cn, r)
for name, ps in sets.items():
    R = build(ps, F, K, "ZL", False)
    X = np.array([r["x"] for r in R])
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    T = np.array([[js(r["t"], s["t"]) for s in R] for r in R])
    Q = np.array([r["Q"] for r in R])
    iu = np.triu_indices(len(R), 1)
    m = Q[iu[0]] == Q[iu[1]]
    b = np.polyfit(D[iu][m], T[iu][m], 1)[0]
    raw, adj = sheet_effect(R, T, rng), sheet_effect(R, T - b * (D - D[iu].mean()), rng)
    res[f"F2_{name}"] = [raw, adj]
    print("F2", name, "text sheet ratio", round(raw["ratio"], 3), "after removing pen distance", round(adj["ratio"], 3), "p", round(adj["p"], 4))
by = defaultdict(list)
for x in voynich():
    by[x.page].append(x)


def rank(ls, at):
    d = {c: js(profile(ls[c - 8 : c]), profile(ls[c : c + 8])) for c in range(8, len(ls) - 7)}
    mv = np.array([max(d[c] for c in (k - 1, k, k + 1) if c in d) for k in d])
    at = min(max(at, 8), len(ls) - 8)
    near = max(d[c] for c in (at - 1, at, at + 1) if c in d)
    return float((mv < near).mean() + 0.5 * (mv == near).mean())


planted = {"other star sheet": [], "bio page": [], "none": []}
for p in sets["stars"]:
    ls = by[p]
    if len(ls) < 24:
        continue
    for _ in range(5):
        at = int(rng.integers(9, len(ls) - 8))
        planted["none"].append(rank(ls, at))
        for key, pool in (("other star sheet", [q for q in sets["stars"] if meta[q]["B"] != meta[p]["B"]]), ("bio page", sets["bio"])):
            other = by[pool[rng.integers(len(pool))]]
            planted[key].append(rank(ls[:at] + (other * 3)[: len(ls) - at], at))
res["F3"] = {k: float(np.mean(v)) for k, v in planted.items()}
res["F3_f115r"] = {str(c): rank(by["f115r"], c) for c in (12, 18)}
print("F3 mean text rank at a planted change", res["F3"], "f115r", res["F3_f115r"])
print("F4")
for name, (yes, no) in {"1400-1600 only": (1, 0), "any date, strict": (4, 2), "any date, generous to meaningless": (4, 4)}.items():
    s = rng.beta(1 + yes, 1 + no, 200000)
    lo, md, hi = np.percentile(s, [5, 50, 95])
    o = lambda p, f: p * f / (p * f + 1 - p)
    res["F4_" + name] = dict(makers=[yes, no], base=[lo, md, hi], cost_x1_to_x3=[o(lo, 1), o(hi, 3)], median_cost=[o(md, 1), o(md, 3)], median_cost_unsolved=[o(md, 1 * 0.05), o(md, 3 * 0.5)])
    print(name, {k: np.round(v, 2).tolist() for k, v in res["F4_" + name].items()})
save("r2_physical_final", res)
