"""(c) Paragraph-bound vocabulary in the Stars section (hand 3, Currier B; one star per paragraph, recipe-like).

Statistic: pairs of lines at equal distance (1-6 lines) on one page, inside one paragraph against across a paragraph break. Pairs are matched
on distance and on whether one of the lines opens a paragraph (Mantel-Haenszel over both), so drift down the page and the odd spelling of
first lines cancel. Interior words only. Pages are resampled for intervals; the null moves each page's paragraph breaks round the page
(the sequence of paragraph lengths is rotated by a random amount), which keeps lines, order and paragraph sizes.
keys: paragraphs owning a word (2+ of their lines, nowhere else in the section), against the same rotation.
Controls: recipes and herbals, one entry per paragraph, whole and at the variation matching the Stars tuning sheets (same four observables),
edge cipher with one entry per paragraph; v12, v13 without message.
Prediction, before the manuscript was run: whole recipes clearly > 1 on `rare`; Decision rule: PRESENT if rare > 1 at p<.01 in both editions on all
sheets and p<.05 on the held-out sheets; a text type is EXCLUDED if the manuscript's upper bound is below its 2.5% point. 5 kernels.
Run: python -m investigation.r2_topic_stars
"""
from investigation.common import generated, save
from investigation.r2_topic_herbal import *
from investigation.r2_topic_page import inner

TX = ("la_apicius", "it_artusi", "la_macer", "en_culpeper")
para = lambda x: x.para


def prep(lines, kind, dmax=6):
    lines = inner(lines); C, CW, m = counts(lines, kind); pg = np.array([x.page for x in lines]); out = []
    for p in dict.fromkeys(pg):
        i = np.where(pg == p)[0]; out.append(((CW[i] @ C[i].T).toarray(), np.outer(m[i], m[i]).astype(float), lib.groups([lines[j].para for j in i])))
    return out


def table(P, dmax=6):
    """Per page: [distance, one line is a first line] x (same S, same D, across S, across D)."""
    T = np.zeros((len(P), dmax, 2, 4))
    for q_, (S, D, g) in enumerate(P):
        first = np.r_[True, g[1:] != g[:-1]].astype(int)
        for d in range(1, min(dmax, len(g) - 1) + 1):
            a = np.arange(len(g) - d); b = a + d; same = g[a] == g[b]; f = first[a] + first[b]
            for k in (0, 1):
                s, o = same & (f == k), ~same & (f == k); T[q_, d - 1, k] = S[a, b][s].sum(), D[a, b][s].sum(), S[a, b][o].sum(), D[a, b][o].sum()
    return T


def ratio(T):
    A, N, B, M = T.sum(0).reshape(-1, 4).T; ok = (N > 0) & (M > 0); return (A * M / (N + M))[ok].sum() / max((B * N / (N + M))[ok].sum(), 1e-9)


def rotate(P, rng):
    out = []
    for S, D, g in P:
        size = np.bincount(g); r = rng.integers(len(size)); size = np.roll(size, r); h = np.repeat(np.arange(len(size)), size); out.append((S, D, np.roll(h, rng.integers(size.max())) if False else h))
    return out


def shifted(P, rng):
    """Break positions slid by a random number of lines round the page."""
    out = []
    for S, D, g in P:
        s = rng.integers(1, len(g)) if len(g) > 2 else 0; h = np.roll(g, s); out.append((S, D, lib.groups(list(zip(h, np.r_[0, np.cumsum(h[1:] != h[:-1])])))))
    return out


def stars_test(lines, kind, rng, n=200, ci=True):
    P = prep(lines, kind); T = table(P); o = ratio(T); r = dict(ratio=round(float(o), 3))
    if n:
        v = np.array([ratio(table(shifted(P, rng))) for _ in range(n)]); r |= dict(null=round(float(v.mean()), 3), p=round((1 + int((v >= o).sum())) / (n + 1), 4), z=round(float((o - v.mean()) / v.std()), 2))
    if ci:
        r["ci"] = np.percentile([ratio(T[rng.integers(0, len(T), len(T))]) for _ in range(400)], [2.5, 97.5]).round(3).tolist()
    return r


def pkeys(lines, rng=None, n=0):
    def count(lab):
        where = defaultdict(set)
        for i, x in enumerate(lines):
            for w in set(x.words):
                where[w].add((lab[i], i))
        return len({next(iter(v))[0] for v in where.values() if len(v) >= 2 and len({p for p, _ in v}) == 1})
    lab = [x.para for x in lines]; o = count(lab); idx = defaultdict(list); [idx[x.page].append(i) for i, x in enumerate(lines)]; null = []
    for _ in range(n):
        h = list(lab)
        for v in idx.values():
            s = rng.integers(1, len(v)); g = np.roll([lab[i] for i in v], s); r = np.r_[0, np.cumsum(g[1:] != g[:-1])]
            for i, a, b in zip(v, g, r):
                h[i] = (a, b)
        null.append(count(h))
    return dict(paragraphs=len(set(lab)), observed=o, null=round(float(np.mean(null)), 1) if n else None, p=round((1 + sum(z >= o for z in null)) / (n + 1), 4))


if __name__ == "__main__":
    rng = np.random.default_rng(5); res = {}; fr = voynich("ZL", **STARS); U = units(fr, para); half = halves(fr)[0]; UH = units(half, para); want = observables(half); KS = ("rare", "near", "skel", "gram")
    print("Stars tuning observables", {k: round(float(v), 3) for k, v in want.items()}); best = {}
    for n in TX:
        grid = {}
        for k in (0, 4, 3):
            for g in (0, .15, .3, .5, .75):
                for al in ((.5, 5) if g else (1,)):
                    o = [observables(vary(pour(half, assign(n, UH, rng), para), k, g, al, i)) for i in range(2)]; m = {x: float(np.mean([y[x] for y in o])) for x in want}
                    grid[k, g, al] = sum((np.log(m[x] / want[x]) / s) ** 2 for x, s in (("ttr", .1), ("rep", .25), ("near", .25), ("habit", .15))) ** .5
        best[n] = sorted(grid, key=grid.get)[:3]; print(n, "matched", [(b, round(float(grid[b]), 2)) for b in best[n]], flush=True)
    for n in TX:
        for tag, sets in (("whole", [(0, 0, 1)] * 10), ("matched", [b for b in best[n] for _ in range(6)])):
            v = defaultdict(list)
            for i, (k, g, a) in enumerate(sets):
                L = vary(pour(fr, assign(n, U, rng), para), k, g, a, i)
                for z in KS:
                    v[z].append(stars_test(L, z, rng, 0, False)["ratio"])
                t = pkeys(L, rng, 5); v["keys"].append(t["observed"]); v["keys null"].append(t["null"])
            res[f"{n} {tag}"] = {z: q(x) for z, x in v.items()}; print(n, tag, res[f"{n} {tag}"], flush=True)
        v = [stars_test(edge_pages(fr, assign(n, U, rng, .8), i, key=para), "skel", rng, 0, False)["ratio"] for i in range(10)]; res[f"{n} edge"] = q(v); print(n, "edge skel", q(v), flush=True)
    for g in ("v12", "v13"):
        L = [x for x in generated(g) if x.page in {y.page for y in fr}]; res[g] = {z: stars_test(L, z, rng, 100) for z in KS} | {"keys": pkeys(L, rng, 50)}; print(g, res[g], flush=True)
    for ed in ("ZL", "IT"):
        L = voynich(ed, **STARS); t, h = halves(L)
        for tag, ls in (("all", L), ("held-out", h), ("tuning", t)):
            res[f"{ed} {tag}"] = r = {z: stars_test(ls, z, rng, 300) for z in KS + ("all",)} | {"stem": stars_test(stemmed(ls), "rare", rng, 300), "keys": pkeys(ls, rng, 100)}; print(ed, tag); [print("   ", k, v) for k, v in r.items()]
    save("r2_topic_stars", res)
