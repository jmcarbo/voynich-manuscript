"""Review (statistics): independent re-implementations with investigation.common's own parser.
1 line starts: same first class on consecutive lines, shuffled within page (first lines of paragraphs out), by hand and by sheet:
  sign test over sheets, so that one odd sheet cannot carry it.
2 split words: conservative upper bound when the excess is negative, and sensitivity to splits of words seen ONCE (author: >= 2 times).
3 gaps between editions of the f57v ring are not recomputed.
Run: python -m investigation.r3_review_stats_misc"""
import json
from collections import Counter, defaultdict

import numpy as np

from investigation import r3_breaks_lib as B
from investigation.common import voynich

rng = np.random.default_rng(5)
for ed in ("ZL", "IT"):
    L = voynich(ed); npar = defaultdict(int); S = []; prev = None
    for x in L:
        k = npar[x.page, x.para]; npar[x.page, x.para] += 1
        S.append((x.page, x.para, k, B.cls(x.words[0]) if x.words and x.clean else None, f"{x.meta.get('Q')}{x.meta.get('B')}", x.meta.get("L")))
    idx = {(s[0], s[1], s[2]): i for i, s in enumerate(S)}; pr = [(i, idx[s[0], s[1], s[2] + 1]) for i, s in enumerate(S) if s[2] > 0 and s[3] and (s[0], s[1], s[2] + 1) in idx and S[idx[s[0], s[1], s[2] + 1]][3]]
    f = np.array([s[3] or "-" for s in S]); a, b = map(np.array, zip(*pr)); pg = defaultdict(list)
    for i, s in enumerate(S):
        if s[2] > 0 and s[3]:
            pg[s[0]].append(i)
    sh = np.array([S[i][4] for i in a]); N = 500; tot = np.zeros(N); by = {s: np.zeros(N) for s in set(sh)}
    for r in range(N):
        g = f.copy()
        for v in pg.values():
            g[v] = f[rng.permutation(v)]
        e = g[a] == g[b]; tot[r] = e.sum()
        for s in by:
            by[s][r] = e[sh == s].sum()
    o = (f[a] == f[b]); d = [(o[sh == s].sum(), by[s].mean()) for s in by if by[s].mean() >= 3]
    print(ed, "line starts: pairs", len(pr), "same", o.sum(), "expected", tot.mean().round(1), "ratio", round(o.sum() / tot.mean(), 2), "z", round((o.sum() - tot.mean()) / tot.std(), 1), "| sheets with fewer than expected", sum(x < y for x, y in d), "of", len(d), flush=True)
r = json.load(open("investigation/results/r3_gaps_split.json"))
for ed in ("ZL", "IT"):
    V = Counter(w for x in voynich(ed) for w in x.words)
    for lg in "AB":
        q = r[f"{ed}_{lg}"]; m = q["manuscript"]; tk = [w for x in voynich(ed, L=lg) for w in x.words]; elig = np.mean([len(w) >= 4 for w in tk]); once = np.mean([V[w] == 1 for w in tk if len(w) >= 4])
        print(ed, lg, m, "d", q["pooled_sensitivity"], "author bound", q["r_upper95"], "| conservative (excess floored at 0):", round(1.96 * m["null_sd"] / (q["pooled_sensitivity"] * m["pairs"]), 4), "| share of long words seen once", round(float(once), 2), "-> bound over all long words", round(1.96 * m["null_sd"] / (q["pooled_sensitivity"] * (1 - once) * m["pairs"]), 4))
