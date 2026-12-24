"""Reviewer check of contest-4: how many events carry the Herbal A 'R2' spread? Words used exactly twice in the section, both on one
page: number and dispersion over sheets (Poisson with rate proportional to sum of squared page sizes), manuscript v fitted generator."""
import json, numpy as np
from collections import Counter
from scipy.stats import fisher_exact
from investigation.r2_contest_run import *
C = corpus("A"); f = C.f; ms = json.loads((CACHE / "ms_A.json").read_text())["cells"]["none"]["theta"]; th = np.array(list(ms.values())); rng = np.random.default_rng(1)
ns = f["sheet"].max() + 1; pagesize = Counter(f["page"]); sheet_of = dict(zip(f["page"], f["sheet"])); e = np.zeros(ns)
for p, n in pagesize.items(): e[sheet_of[p]] += n * (n - 1)
def ev(t):
    c = Counter(t); d = {}
    for w, p in zip(t, f["page"]):
        if c[w] == 2: d.setdefault(w, []).append(p)
    k = np.zeros(ns); [k.__setitem__(sheet_of[v[0]], k[sheet_of[v[0]]] + 1) for v in d.values() if v[0] == v[1]]; return len(d), k
def disp(k): x = e / e.sum() * k.sum(); return float(((k - x) ** 2 / x).sum() / (ns - 1))
n, k = ev(C.ids); print("manuscript twice-used", n, "same page", int(k.sum()), "by sheet", k.astype(int).tolist(), "chi2/df", round(disp(k), 2))
null = [disp(np.bincount(rng.choice(ns, int(k.sum()), p=e / e.sum()), minlength=ns).astype(float)) for _ in range(4000)]; print("  Poisson p", np.mean(np.array(null) >= disp(k)))
G = [ev(C.generate(th, None, 0., 900 + s)[0]) for s in range(40)]; print("generator same-page events mean", np.mean([g[1].sum() for g in G]), "range", min(g[1].sum() for g in G), max(g[1].sum() for g in G), "twice-used", np.mean([g[0] for g in G]), "chi2/df mean", np.mean([disp(g[1]) for g in G]).round(2), "95%", np.percentile([disp(g[1]) for g in G], 95).round(2))
print("half counts 14/180 v 5/147 Fisher p", fisher_exact([[14, 166], [5, 142]])[1])
