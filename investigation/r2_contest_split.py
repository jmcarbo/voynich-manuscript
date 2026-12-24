"""Equal-complexity contest, part 3: is the held-out failure a property of one split, or of the sheets?

In frame A the no-message cell fits the fit half (D_fit 3.6) but not the held-out half (p 0/20), mainly
through R2 (log ratio 1.13 in the fit half, 0.31 in the held-out half). Two readings:
 (a) the alternating split was unlucky: random 12/12 (A) or by-stratum half (B) splits of the SAME
     manuscript sheets often give a gap as large;
 (b) the manuscript differs more between sheets than any generator of the family: the spread of
     (stat on half 0 - stat on half 1) over random sheet splits is larger in the manuscript than in
     texts generated at the fitted parameters.
Prediction (before running): (b) for R2 in frame A (ratio of spreads > 1.5), (a)/(b) undecided elsewhere.
Spreads are compared for each of the 15 statistics, manuscript against 8 texts from the fitted no-message
cell and 8 from the best message cell of each frame (A Ls@1.0, B Nh@0.1). Splits are whole sheets inside
each stratum, so hand and section stay matched.
Run: python -m investigation.r2_contest_split
"""
import json

import numpy as np

from investigation.common import save
from investigation.r2_contest_lib import NAMES
from investigation.r2_contest_run import CACHE, CELLS, corpus

SPLITS = {"A": 120, "B": 60}
BEST = {"A": "Ls@1.0", "B": "Nh@0.1"}


def spread(C, ids, rng, n):
    half, sheet, st = C.f["half"], C.f["sheet"], C.f["str"]
    keep = half.copy(); d = []
    groups = {s: np.unique(sheet[st == s]) for s in np.unique(st)}
    for _ in range(n):
        flip = {}
        for s, sh in groups.items():
            k = rng.permutation(len(sh)); flip.update({int(x): int(i < len(sh) // 2 + (len(sh) % 2) * rng.integers(2)) for x, i in zip(sh, np.argsort(k))})
        half[:] = np.array([flip[int(x)] for x in sheet], np.int32)
        d.append(C.stats(ids, 0, 3) - C.stats(ids, 1, 4))
    half[:] = keep
    return np.array(d)


if __name__ == "__main__":
    rng = np.random.default_rng(21); res = {}
    for f in "AB":
        C = corpus(f); ms = json.loads((CACHE / f"ms_{f}.json").read_text())
        out = {"manuscript": spread(C, C.ids, rng, SPLITS[f]).std(0)}
        for name in ("none", BEST[f]):
            th = np.array(list(ms["cells"][name]["theta"].values()))
            cell, rate = (None, 0.0) if name == "none" else ((name[0], name[1]), float(name.split("@")[1]))
            sims = [spread(C, C.generate(th, cell, rate, 900 + s)[0], rng, SPLITS[f] // 4).std(0) for s in range(8)]
            out[name] = np.array(sims)
        r = {}
        for j, k in enumerate(NAMES):
            r[k] = {"ms_sd": round(float(out["manuscript"][j]), 3)}
            for name in ("none", BEST[f]):
                s = out[name][:, j]
                r[k][name] = [round(float(s.mean()), 3), round(float(s.min()), 3), round(float(s.max()), 3)]
                r[k]["ratio_" + name] = round(float(out["manuscript"][j] / s.mean()), 2)
        res[f] = r
        print(f, {k: (v["ms_sd"], v["ratio_none"], v["ratio_" + BEST[f]]) for k, v in r.items()}, flush=True)
    save("r2_contest_split", res)
