"""Post hoc check of the one positive in r2_topic_images: pages without a bathing pool (leaves f76, f77, f83) resemble each other across sheets
(p .008-.02, the smallest this design can give). f76/f83 are one sheet (M2) and f77/f82 the next sheet inside it (M3), so the result is the
likeness of f77 to sheet M2. If it is nearness of sheets, f82 (same sheet as f77, same distance from M2, but WITH pools) is as close to M2.
If it is the picture, f77 is closer than f82. Prediction written before running: nearness, f82 about as close as f77.
Also: likeness of each pair of sheets against how many sheets apart they are, and the same leaf contrast in v12 and v13 (no message).
Run: python -m investigation.r2_topic_pools
"""
from investigation.common import generated, save
from investigation.r2_topic_images import *

if __name__ == "__main__":
    res = {}; rng = np.random.default_rng(1); keep = {x.page for x in voynich("ZL", L="B", H="2", I="B")}
    for name, L in ({"ZL": voynich("ZL", L="B", H="2", I="B"), "IT": voynich("IT", L="B", H="2", I="B")} | {g: [x for x in generated(g) if x.page in keep] for g in ("v12", "v13")}).items():
        for kind in ("near", "all", "gram"):
            def ratio(lines):
                pages, S, D = table(lines, kind); r = (S.sum(1) - S.diagonal()) / (D.sum(1) - D.diagonal()); s, d = S, np.outer(r, r) * D / ((S.sum() - S.trace()) / (D.sum() - D.trace())); lf = np.array([leaf(p) for p in pages]); m = lambda a, b: s[np.ix_(lf == a, np.isin(lf, b))].sum() / d[np.ix_(lf == a, np.isin(lf, b))].sum()
                return m("f77", ["f76", "f83"]), m("f82", ["f76", "f83"]), pages, s, d
            a, b, pages, s, d = ratio(L); sh = {x.page: sheet(x) for x in L}; o = np.array([int(sh[p][1]) for p in pages]); near = [round(float(s[abs(o[:, None] - o[None]) == k].sum() / d[abs(o[:, None] - o[None]) == k].sum()), 3) for k in (1, 2, 3, 4)]
            idx = defaultdict(list); [idx[x.page].append(x) for x in L]; bs = []
            for _ in range(200):  # lines resampled within each page
                q_ = ratio([v[i] for v in idx.values() for i in rng.integers(0, len(v), len(v))]); bs.append(q_[0] - q_[1])
            res[f"{name} {kind}"] = r = dict(f77_to_M2=round(float(a), 3), f82_to_M2=round(float(b), 3), diff_ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), by_sheets_apart=near); print(name, kind, r, flush=True)
    save("r2_topic_pools", res)
