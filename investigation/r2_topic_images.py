"""(d) Do pages that share a picture share words, beyond position in the book and sheet? Picture groupings come from page descriptions on voynich.nu
(downloaded, not redistributed), made from the drawings, not from the text.

P1 PLANT PAIRS. Herbal pages whose plant is redrawn on a pharmaceutical page (both hand 1, Currier A, different quires).
   same: f1v,f37v-f102r1; f18v,f23r,f32v,f47v-f102r2; f19r-f102v1. similar: f10v,f15v-f88v; f24r-f89v2; f53r-f102r2; f17v-f99r.
   Statistic: mean over pairs of the text similarity divided by what the two pages' averages predict. Null: each herbal page replaced by another of its quire.
P2 PLANT FEATURES. Herbal A pages described with drawing features (Gheuens and Rapaport, as listed there: root, leaf, flower types).
   Correlation over page pairs of different sheets between shared features (idf cosine) and text similarity (page averages removed), after removing
   same-quire and distance. Null: feature lists permuted among pages of a quire.
P3 POOLS. Balneological pages (hand 2, five sheets). Sheets M1 (f75/f84) and M4 (f78/f81) are the ones filled with bathing pools on every page; rank of
   that sheet pair among the ten. Pages with no pool (f76v, f77r, f77v, f83r, f83v): similarity across sheets with leaves relabelled. Smallest possible p is .1 and about .01.
Power for P1: a readable herbal poured into the herbal pages, each pharmaceutical page given 25 further words from each matched entry and unrelated entries
   otherwise, whole and at the manuscript's level of variation. Share of runs with p<.05.
Rule: PRESENT if p<.01 in both editions on one of the 4 kernels x 3 designs (12 looks); p<.05/12 needed for a single edition.
Run: python -m investigation.r2_topic_images
"""
import json
from pathlib import Path

from investigation.common import save
from investigation.r2_topic_herbal import *

SAME = [("f1v", "f102r1"), ("f37v", "f102r1"), ("f18v", "f102r2"), ("f23r", "f102r2"), ("f32v", "f102r2"), ("f47v", "f102r2"), ("f19r", "f102v1")]
LIKE = [("f10v", "f88v"), ("f15v", "f88v"), ("f24r", "f89v2"), ("f53r", "f102r2"), ("f17v", "f99r")]
KS = ("rare", "all", "near", "gram"); PAGES = Path(RAW).parent / "vnu" / "pages.json"


def table(lines, kind):
    C, CW, m = counts(lines, kind); pages = list(dict.fromkeys(x.page for x in lines)); ix = {p: i for i, p in enumerate(pages)}
    G = sp.csr_matrix((np.ones(len(lines)), ([ix[x.page] for x in lines], np.arange(len(lines))))); S = ((G @ CW) @ (G @ C).T).toarray(); t = G @ m
    return pages, S, np.outer(t, t)


def pairs_test(lines, pairs, kind, rng, n=2000):
    pages, S, D = table(lines, kind); ix = {p: i for i, p in enumerate(pages)}; quire = {x.page: x.meta["Q"] for x in lines}
    H = [p for p in pages if quire[p] in "ABCDEFG"]; P = [p for p in pages if quire[p] in "OS" and p not in H and not p.startswith(("f87", "f90"))]
    a, b = np.array([ix[p] for p in H]), np.array([ix[p] for p in P]); s, d = S[np.ix_(a, b)], D[np.ix_(a, b)]
    E = d * (s.sum(1, keepdims=True) / d.sum(1, keepdims=True)) * (s.sum(0) / d.sum(0)) / (s.sum() / d.sum()); hx = {p: i for i, p in enumerate(H)}; px = {p: i for i, p in enumerate(P)}
    pairs = [(hx[u], px[v]) for u, v in pairs if u in hx and v in px]; J = np.array([j for _, j in pairs]); I = np.array([i for i, _ in pairs]); alt = [np.array([k for k, p in enumerate(H) if quire[p] == quire[H[i]]]) for i in I]
    f = lambda I: s[I, J].sum() / max(E[I, J].sum(), 1e-9); o = f(I); null = np.array([f(np.array([rng.choice(z) for z in alt])) for _ in range(n)])
    return dict(pairs=len(I), ratio=round(float(o), 2), null=round(float(null.mean()), 2), null95=round(float(np.percentile(null, 95)), 2), p=round(float((1 + (null >= o).sum()) / (n + 1)), 4))


def feature_test(lines, kind, rng, n=2000):
    info = json.load(open(PAGES)); pages, S, D = table(lines, kind); quire = {x.page: x.meta["Q"] for x in lines}; sh = {x.page: sheet(x) for x in lines}
    keep = [i for i, p in enumerate(pages) if p in info and info[p]["feat"]]; clean = lambda z: re.sub(r"^[αβ]: ?| !$| \(tentative\)$", "", z).strip()
    names = sorted({clean(z) for i in keep for z in info[pages[i]]["feat"] if len(z) > 2}); F = np.array([[z in {clean(y) for y in info[pages[i]]["feat"]} for z in names] for i in keep], float)
    F *= np.log(len(keep) / F.sum(0)); F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9); s, d = S[np.ix_(keep, keep)], D[np.ix_(keep, keep)]; np.fill_diagonal(s, 0); np.fill_diagonal(d, 0)
    r = s.sum(1) / d.sum(1); X = s / np.maximum(d, 1) / np.outer(r, r) * r.mean(); u, v = np.triu_indices(len(keep), 1); P = [pages[i] for i in keep]; ok = np.array([sh[P[i]] != sh[P[j]] for i, j in zip(u, v)]); u, v = u[ok], v[ok]
    num = np.array([int(re.match(r"f(\d+)", p)[1]) for p in P]); Z = np.stack([np.ones(len(u)), [quire[P[i]] == quire[P[j]] for i, j in zip(u, v)], np.log1p(abs(num[u] - num[v]))], 1).astype(float)
    y = X[u, v]; y = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; W = F @ F.T; f = lambda o: np.corrcoef(W[o[u], o[v]], y)[0, 1]; g = [np.where([quire[p] == q_ for p in P])[0] for q_ in set(quire.values())]; o = f(np.arange(len(P))); null = []
    for _ in range(n):
        h = np.arange(len(P))
        for z in g:
            h[z] = rng.permutation(z)
        null.append(f(h))
    null = np.array(null); return dict(pages=len(P), features=len(names), r=round(float(o), 3), null95=round(float(np.percentile(null, 95)), 3), p=round(float((1 + (null >= o).sum()) / (n + 1)), 4))


def pools(ed, kind):
    from itertools import combinations
    L = voynich(ed, L="B", H="2", I="B"); pages, S, D = table(L, kind); sh = {x.page: sheet(x) for x in L}; r = (S.sum(1) - S.diagonal()) / (D.sum(1) - D.diagonal()); X = S / D / np.outer(r, r) * r.mean(); s = [sh[p] for p in pages]
    val = {c: X[np.ix_([z == c[0] for z in s], [z == c[1] for z in s])].mean() for c in combinations(sorted(set(s)), 2)}; key = next(c for c in val if c[0].startswith("M1") and c[1].startswith("M4")); rank = 1 + sum(v > val[key] for v in val.values())
    lv = [leaf(p) for p in pages]; leaves = sorted(set(lv)); dry = {"f76", "f77", "f83"}
    def f(D3):
        z = np.array([l in D3 for l in lv]); ds = np.array([[a != b for b in s] for a in s]); e = np.outer(z, z) & ds; w = np.outer(z, ~z) & ds; return X[e].mean() - X[w].mean() if e.any() else np.nan
    o = f(dry); alln = [f(set(c)) for c in combinations(leaves, 3)]; alln = np.array([x for x in alln if x == x]); return dict(pool_sheets_rank_of_10=int(rank), no_pool_diff=round(float(o / X.mean()), 3), no_pool_p=round(float((alln >= o - 1e-12).mean()), 3))


def planted(fr, ph, name, rng, setting, seed):
    """Herbal pages: one entry each. Pharmaceutical pages: 25 more words of each matched entry, the rest unrelated."""
    U = units(fr); got = assign(name, U, rng, 1.6); own = {k: v for k, v in got.items()}; need = {u[0]: u[2] for u in U}; bank = [w for e in entries(name)[-60:] for w in e]; ph_s, o = {}, int(rng.integers(len(bank) // 2))
    for k, sh, n in units(ph):
        w = [z for h, p in SAME + LIKE if p == k and h in own for z in own[h][need[h]:need[h] + 25]]; w += bank[o:o + n]; o = (o + n) % (len(bank) // 2); ph_s[k] = w[:n]
    return vary(pour(fr, own) + pour(ph, ph_s), *setting, seed)


if __name__ == "__main__":
    rng = np.random.default_rng(7); res = {}; grid = json.load(open("investigation/results/r2_topic_calib3.json"))
    for ed in ("ZL", "IT"):
        H, P = voynich(ed, **HERBAL), voynich(ed, L="A", H="1", I="P")
        for k in KS:
            res[f"{ed} {k}"] = r = dict(same=pairs_test(H + P, SAME, k, rng), same_or_similar=pairs_test(H + P, SAME + LIKE, k, rng), features=feature_test(H, k, rng), pools=pools(ed, k)); print(ed, k); [print("   ", a, b) for a, b in r.items()]
    fr, ph = voynich("ZL", **HERBAL), voynich("ZL", L="A", H="1", I="P")
    for n in ("la_macer", "en_culpeper", "it_artusi"):
        best = min(grid[n], key=lambda c: grid[n][c]["dist"]); st = tuple(float(z[1:]) for z in best.split()); st = (int(st[0]), *st[1:])
        for tag, setting in (("whole", (0, 0, 1)), ("matched", st)):
            t = [pairs_test(planted(fr, ph, n, rng, setting, i), SAME + LIKE, "rare", rng, 300) for i in range(20)]; res[f"power {n} {tag}"] = dict(ratio=q([x["ratio"] for x in t]), seen=float(np.mean([x["p"] < .05 for x in t]))); print("power", n, tag, setting, res[f"power {n} {tag}"], flush=True)
    save("r2_topic_images", res)
