"""Confirmation on UNUSED text of the largest cell found by r2_transfer_where: words in sh- are followed by words in
q- more often than the edge rule, likeness and place in line allow, while q- before sh- is not raised.

Found on hand 2 biological and hand 3 stars. Tested here, once, on lines that no earlier script of this crux read:
  A-pharma  hand 1, Currier A, pharmaceutical + text;   B-herbal  hand 2, Currier B, herbal + text + cosmological;
  B-other   Currier B herbal, text and stars pages of hands 3 (herbal), 5 and unassigned.
Statistic: d = [obs - exp](sh>q) - [obs - exp](q>sh), exp and sd from 200 re-orderings under N4 (last two x first two
glyphs, likeness, place of all features), fitted per group. PREDICTION: d > 0 in the two B groups; z > 2 pooled over
the three groups counts as confirmed, z < 1 as failed. ch>q is given beside it as a comparison, without prediction.
For reference the three discovery blocks and message-free v12 (its own lines, new groups) are shown as well.
"""
import numpy as np

from investigation import r2_transfer_lib as L
from investigation.common import Line, generated, save, voynich
from investigation.r2_transfer_where import Gibbs

NEW = {"A-pharma": lambda m: m["L"] == "A" and m["H"] == "1" and m["I"] in "PT",
       "B-herbal": lambda m: m["L"] == "B" and m["H"] == "2" and m["I"] in "HTC",
       "B-other": lambda m: m["L"] == "B" and m["H"] in "35@" and not (m["H"] == "3" and m["I"] == "S")}


def lines(name, new):
    src = [Line(x.page, x.para, y.words, x.start, x.end, x.meta, x.clean) for x, y in zip(voynich(), generated("v12"))] if name == "v12" else voynich(name)
    if not new:
        return L.frame(name)
    out = []
    for slot, f in zip(L.BLOCK, NEW.values()):
        out += [(slot, x) for x in src if x.meta.get("L") and x.meta.get("H") and f(x.meta)]
    return out


def run(name, new=True, B=200):
    rng = np.random.default_rng(4); T = L.Text(name, lines=lines(name, new)); T.fit = T.block; first = np.array([L.G(w)[0] for w in T.w]); out = {}
    a = np.arange(T.n - 1); a = a[T.line[a] == T.line[a + 1]]; keys = [("sh", "q"), ("q", "sh"), ("ch", "q"), ("q", "ch"), ("sh", "o"), ("o", "sh")]; tot = {k: 0 for k in ("obs", "nul")}
    for b, lab in enumerate(NEW if new else L.BLOCK):
        g = Gibbs(T, b, "N4", rng); f1 = np.array([L.G(w)[0] for w in g.types] + [""]); k = a[T.block[a] == b]
        cnt = lambda x, y: [int(((x == u) & (y == v)).sum()) for u, v in keys]
        obs = np.array(cnt(first[k], first[k + 1])); nul = []
        for _ in range(B):
            g.step(30); F = f1[g.S]; nul.append(cnt(F[:, :-1], F[:, 1:]))
        nul = np.array(nul, float); r = {f"{u}>{v}": [int(o), round(float(m), 1), round(float((o - m) / s), 1)] for (u, v), o, m, s in zip(keys, obs, nul.mean(0), nul.std(0, ddof=1))}
        d, D = obs[0] - obs[1], nul[:, 0] - nul[:, 1]; r["d"] = [round(float(d - D.mean()), 1), round(float((d - D.mean()) / D.std(ddof=1)), 1)]; r["pairs"] = len(k)
        tot["obs"] += d; tot["nul"] = tot["nul"] + D; out[lab] = r
    out["pooled d"] = [round(float(tot["obs"] - tot["nul"].mean()), 1), round(float((tot["obs"] - tot["nul"].mean()) / tot["nul"].std(ddof=1)), 1)]
    return out


if __name__ == "__main__":
    res = {}
    for n, new in (("v12", True), ("ZL", True), ("IT", True), ("ZL", False)):
        res[f"{n} {'unused' if new else 'discovery'}"] = r = run(n, new); print(n, new, *[f"\n   {k}: {v}" for k, v in r.items()], flush=True)
    save("r2_transfer_shq", res)
