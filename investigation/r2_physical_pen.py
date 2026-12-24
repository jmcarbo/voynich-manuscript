"""Round 2, physical: tests A (revised once), B, C and D of r2_physical_ink.

Written after the first calibration of test A failed on controls (planted refills
at word gaps and at random boundaries gave the same score) and before any
manuscript value was computed.

Test A, revision 1, controls only. Windows of 3, 5 and 8 units are compared at the refill
  size implied by the pages themselves: a sawtooth of size a has variance a^2/12,
  so a = sqrt(12 x autocovariance of density at lag 6). The test goes ahead only
  if, for one window, planted 'gap' and planted 'any' have separate 95% intervals.
Test B. Rows are chains of 20 or more units ordered by their height at the left
  margin. For each split with six rows on both sides, D = sum of squared Welch t
  over density, stroke width and letter height, whole-page and local (six rows each side).
  f115r's line 12/13 split is at y = 960 px at the left margin, read from the image.
  y = 1287 px (line 18/19, start of a paragraph) was picked by eye as an ink change, so its
  rank is post hoc.
Tests C, D as in r2_physical_ink. Leaves are the unit: recto and verso averaged
  after removing the recto and verso means of the stratum. The text's own glyph
  bigram profile goes through test C as positive control; D has planted signals.
"""

from collections import Counter, defaultdict

import numpy as np

from investigation.common import save, voynich
from investigation.r2_physical_fetch import IMG, pages
from investigation.r2_physical_ink import events, extract, lines_of, otsu, page_features, path_of, plant, score


def steps(u, w):
    g = u[:, 5]
    cut = np.exp(otsu(np.log(g[(g > 0.02) & (g < 3)]), 48))
    S, W, C = [], [], []
    for c in np.unique(u[:, 0]):
        q = u[u[:, 0] == c]
        if len(q) < 2 * w + 4:
            continue
        s = np.concatenate([[0], np.cumsum(q[:, 4])])
        b = np.arange(w, len(q) - w + 1)
        S.append((s[b + w] - 2 * s[b] + s[b - w]) / w)
        W.append(q[b.clip(max=len(q) - 1), 5] > cut)
        C.append(np.full(len(b), c))
    return np.concatenate(S), np.concatenate(W), np.concatenate(C)


def pooled(us, w, rng, boot=400):
    per = [events(*steps(u, w)) for u in us]
    T = np.array([p[0] for p in per])
    est = score(T.sum(0))
    bs = [score(T[rng.integers(0, len(T), len(T))].sum(0))[0] for _ in range(boot)]
    return float(est[0]), [float(x) for x in np.percentile(bs, [2.5, 97.5])], float(np.mean([p[1] for p in per]) / np.mean([p[2] for p in per]))


def refill_size(us, lag=6):
    num = den = 0
    for u in us:
        for c in np.unique(u[:, 0]):
            o = u[u[:, 0] == c][:, 4]
            if len(o) > 25:
                o = o - o.mean()
                num += (o[lag:] * o[:-lag]).sum() + (len(o) - lag) * o.var() / len(o)
                den += len(o) - lag
    return float(np.sqrt(max(12 * num / den, 0)))


def welch(a, b):
    v = a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b)
    return (a.mean(0) - b.mean(0)) ** 2 / v


def splits(R, local=None, k=6):
    out = []
    for i in range(k, len(R) - k + 1):
        a, b = (R[:i], R[i:]) if not local else (R[max(0, i - local) : i], R[i : i + local])
        out.append((R[i, 0], *welch(a[:, 1:4], b[:, 1:4])))
    return np.array(out)


def profile(lines):
    c = Counter()
    for x in lines:
        for w in x.words:
            w = "^" + w + "$"
            c.update(w[i : i + 2] for i in range(len(w) - 1))
    return c


def js(a, b):
    keys = sorted(set(a) | set(b))
    p = np.array([a[k] for k in keys], float)
    q = np.array([b[k] for k in keys], float)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    f = lambda x: (x[x > 0] * np.log2(x[x > 0] / m[x > 0])).sum()
    return np.sqrt(max((f(p) + f(q)) / 2, 0))


def leaves(todo, F):
    """(stratum) -> list of dicts with quire, sheet, leaf number, pen vector, text profile."""
    by = defaultdict(list)
    for x in voynich():
        by[x.page].append(x)
    out = {}
    for name, test in {"herbal A": ("1", "H"), "bio": ("2", "B"), "stars": (None, "S")}.items():
        ps = [p for p in todo if p in F and by[p][0].meta.get("I") == test[1] and test[0] in (None, by[p][0].meta.get("H")) and by[p][0].meta.get("Q") is not None]
        if name == "stars":
            ps = [p for p in ps if by[p][0].meta["Q"] == "T"]
        X = {}
        for side in "rv":
            s = [p for p in ps if p[-1] == side]
            M = np.array([F[p] for p in s])
            for p, z in zip(s, (M - M.mean(0)) / M.std(0)):
                X[p] = z
        L = defaultdict(list)
        for p in ps:
            L[int(p[1:-1])].append(p)
        rows = []
        for n, q in sorted(L.items()):
            m = by[q[0]][0].meta
            rows.append(dict(n=n, Q=m["Q"], S=m["Q"] + m["B"], x=np.mean([X[p] for p in q], 0), t=sum((profile(by[p]) for p in q), Counter())))
        out[name] = rows
    return out


def sheet_effect(R, D, rng, n=2000):
    """Mean distance of conjugate leaves over mean distance of other leaf pairs in the quire."""
    Q = np.array([r["Q"] for r in R])
    S = np.array([r["S"] for r in R])
    iu = np.triu_indices(len(R), 1)
    inq = Q[iu[0]] == Q[iu[1]]
    a, b = iu[0][inq], iu[1][inq]
    d = D[a, b]

    def stat(S):
        same = S[a] == S[b]
        return d[same].mean() / d[~same].mean(), same.sum()

    obs, k = stat(S)
    null = []
    for _ in range(n):
        T = S.copy()
        for q in np.unique(Q):
            ix = np.where(Q == q)[0]
            T[ix] = S[rng.permutation(ix)]
        null.append(stat(T)[0])
    null = np.array(null)
    return dict(ratio=float(obs), pairs=int(k), null=[float(null.mean()), float(null.std())], p=float((1 + (null <= obs).sum()) / (n + 1)))


def partial(R, DX, DT, rng, within=False, n=2000):
    Q = np.array([r["Q"] for r in R])
    S = np.array([r["S"] for r in R])
    N = np.array([r["n"] for r in R], float)
    a, b = np.triu_indices(len(R), 1)
    ok = S[a] != S[b]
    if within:
        ok &= Q[a] == Q[b]
    a, b = a[ok], b[ok]
    Z = np.c_[np.ones(len(a)), Q[a] != Q[b], np.log(1 + np.abs(N[a] - N[b]))]
    res = lambda y: y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    t = res(DT[a, b])
    r0 = np.corrcoef(res(DX[a, b]), t)[0, 1]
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
        null.append(np.corrcoef(res(DX[P[a], P[b]]), t)[0, 1])
    null = np.array(null)
    return dict(r=float(r0), pairs=len(a), null_sd=float(null.std()), p=float((1 + (null >= r0).sum()) / (n + 1)))


if __name__ == "__main__":
    rng = np.random.default_rng(21)
    res = {}
    ctl = {p.stem: extract(p) for p in sorted(IMG.glob("ctl_cpg*.jpg"))}
    plain = [u for u in ctl.values() if len(u) > 400]
    font = [u for u in (extract(p) for p in sorted(IMG.glob("ctl_fontana*.jpg"))) if len(u) > 250]
    a = refill_size(plain)
    print("test A calibration on controls; implied refill size", round(a, 3), "unit sd", round(float(np.mean([u[:, 4].std() for u in plain])), 3))
    res["A_size"] = a
    good = []
    for w in (3, 5, 8):
        g = pooled([plant(u, rng, "gap", a) for u in plain], w, rng)
        y = pooled([plant(u, rng, "any", a) for u in plain], w, rng)
        r = pooled(plain, w, rng)
        res[f"A_w{w}"] = dict(gap=g, any=y, real=r)
        print(w, "planted gap", np.round(g[0], 2), np.round(g[1], 2), "any", np.round(y[0], 2), np.round(y[1], 2), "real plain", np.round(r[0], 2), np.round(r[1], 2))
        if g[1][0] > y[1][1]:
            good.append((g[1][0] - y[1][1], w))
    todo = pages()
    U = {p: extract(path_of(i)) for p, i in todo.items() if path_of(i).exists()}
    U = {p: u for p, u in U.items() if len(u) > 100}
    print("voynich pages measured", len(U))
    meta = {x.page: x.meta for x in voynich()}
    if good:
        w = max(good)[1]
        stars = [p for p in U if meta[p].get("Q") == "T"]
        sheets = sorted({meta[p]["B"] for p in stars})
        for half in (0, 1):
            us = [U[p] for p in stars if sheets.index(meta[p]["B"]) % 2 == half]
            res[f"A_stars_{half}"] = r = pooled(us, w, rng)
            print("TEST A window", w, "stars half", half, len(us), "pages L", np.round(r[0], 2), np.round(r[1], 2), "ratio", round(r[2], 2))
        for k in sorted({s.split("_")[1] for s in ctl}):
            us = [u for s, u in ctl.items() if s.split("_")[1] == k and len(u) > 400]
            if us:
                r = pooled(us, w, rng)
                res[f"A_{k}"] = r
                print("   ", k, len(us), np.round(r[0], 2), np.round(r[1], 2))
        if font:
            res["A_fontana"] = r = pooled(font, w, rng)
            print("    fontana", len(font), np.round(r[0], 2), np.round(r[1], 2))
        print("    implied refill size stars", round(refill_size([U[p] for p in stars]), 3))
    else:
        print("TEST A VOID: planted cases not separated")
    # B
    allw, alll, here = [], [], {}
    for p in U:
        if meta[p].get("Q") != "T":
            continue
        R = lines_of(U[p])
        if len(R) < 14:
            continue
        W, L = splits(R), splits(R, local=6)
        if p == "f115r":
            for y in (960, 1287):
                here[y] = (W[np.abs(W[:, 0] - y).argmin()], L[np.abs(L[:, 0] - y).argmin()])
            print("f115r rows", len(R), "largest whole-page split at y", W[W[:, 1:].sum(1).argmax(), 0], "local", L[L[:, 1:].sum(1).argmax(), 0])
        else:
            allw.append(W)
            alll.append(L)
    allw, alll = np.concatenate(allw), np.concatenate(alll)
    for y, (W, L) in here.items():
        rk = lambda v, A: [round(float((A[:, 1:].sum(1) < v[1:].sum()).mean()), 3)] + [round(float((A[:, j] < v[j]).mean()), 3) for j in (1, 2, 3)]
        res[f"B_{y}"] = dict(whole=rk(W, allw), local=rk(L, alll), n=len(allw))
        print("TEST B y", y, "at", W[0], "percentile [all, density, stroke, height] whole", rk(W, allw), "local", rk(L, alll), "of", len(allw))
    # C, D
    F = {p: page_features(u) for p, u in U.items()}
    for name, R in leaves(todo, F).items():
        X = np.array([r["x"] for r in R])
        DT = np.array([[js(r["t"], s["t"]) for s in R] for r in R])
        dist = lambda V: np.sqrt(((V[:, None] - V[None]) ** 2).sum(-1))
        out = dict(leaves=len(R), text=sheet_effect(R, DT, rng), pen=sheet_effect(R, dist(X), rng))
        for j, f in enumerate(("density", "stroke", "height")):
            out[f] = sheet_effect(R, dist(X[:, [j]]), rng)
        out["D"] = partial(R, dist(X), DT, rng)
        for j, f in enumerate(("density", "stroke", "height")):
            out["D_" + f] = partial(R, dist(X[:, [j]]), DT, rng)
        out["D_within_quire"] = partial(R, dist(X), DT, rng, within=True)
        # power: one pen feature tied to the first text axis at correlation c
        J = np.eye(len(R)) - 1 / len(R)
        vals, vec = np.linalg.eigh(-J @ (DT ** 2) @ J / 2)
        ax = vec[:, -1] / vec[:, -1].std()
        for c in (0.4, 0.7):
            hit = 0
            for _ in range(20):
                Y = X.copy()
                Y[:, 0] = (c * ax + np.sqrt(1 - c * c) * rng.permutation(X[:, 0] / X[:, 0].std())) * X[:, 0].std()
                hit += partial(R, dist(Y[:, [0]]), DT, rng, n=200)["p"] < 0.05
            out[f"D_power_{c}"] = hit / 20
        res["CD_" + name] = out
        print("==", name, "leaves", len(R))
        for k, v in out.items():
            print("  ", k, {a: np.round(b, 3).tolist() for a, b in v.items()} if isinstance(v, dict) else v)
    save("r2_physical_pen", res)
