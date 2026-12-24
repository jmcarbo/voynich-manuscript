"""Is the change between Currier A and B gradual or stepwise, and what does it follow?

Each page gets lambda: the share of its words best explained by herbal-B rather than
herbal-A vocabulary (two-source mixture fitted by EM, both sources learned from OTHER
sheets, words smoothed through their one-edit neighbours).
Predictions, fixed before running.
  One long drift by a single process (Timm & Schinner's S): herbal pages fill the
      whole range of lambda, and lambda moves steadily through sheets.
  Two habits, keys, dialects or teams (N, C, K, or separate scribes doing S/G):
      herbal pages sit near 0 or near 1 with an empty middle, and the switch falls
      on sheet and hand boundaries.
Order: if the bound order is the working order, sheets of one quire are more alike
than sheets of different quires, and similarity falls with quire distance. If sheets
were loose, neither holds. Null: move whole sheets between quires.
Gradual and stepwise simulated pages of the same sizes calibrate the first test.
"""

from collections import Counter, defaultdict
from math import factorial

import numpy as np

from investigation import common as c
from investigation.r1_prod_pages import kernel, sheet_order


def key(m):
    return {"Q": m.get("Q"), "B": m.get("B"), "L": m.get("L"), "H": "3" if m.get("H") == "@" else m.get("H"), "I": m.get("I")}


class Pages:
    def __init__(self, lines, need=25):
        words, self.meta = defaultdict(list), {}
        for x in lines:
            words[x.page] += x.words
            self.meta[x.page] = key(x.meta)
        self.pages = [p for p, w in words.items() if len(w) >= need]
        self.index, K = kernel(sorted({w for p in self.pages for w in words[p]}))
        self.N = np.zeros((len(self.pages), len(self.index)))
        for i, p in enumerate(self.pages):
            for w in words[p]:
                self.N[i, self.index[w]] += 1
        self.K = K
        self.L = np.array([self.meta[p]["L"] or "-" for p in self.pages])
        self.I = np.array([self.meta[p]["I"] for p in self.pages])
        self.H = np.array([self.meta[p]["H"] or "-" for p in self.pages])
        self.sheet = np.array([f'{self.meta[p]["Q"]}{self.meta[p]["B"]}' for p in self.pages])

    def source(self, rows):
        n = self.N[rows].sum(0)
        q = 0.7 * n + 0.3 * (self.K @ n) / np.asarray(self.K.sum(1)).ravel() + 0.02
        return q / q.sum()

    def lam(self, counts, a, b):
        u = counts > 0
        n, a, b, z = counts[u], a[u], b[u], 0.5
        for _ in range(200):
            z = float((n * z * b / (z * b + (1 - z) * a)).sum() / n.sum())
        return z

    def all_lams(self):
        out = []
        A0 = (self.L == "A") & (self.I == "H")
        B0 = (self.L == "B") & (self.I == "H")
        for i in range(len(self.pages)):
            away = self.sheet != self.sheet[i]
            out.append(self.lam(self.N[i], self.source(A0 & away), self.source(B0 & away)))
        return np.array(out)


def purity():
    """Chance that every mixed herbal quire splits only between sheets, leaves relabelled at random."""
    # leaves per (variety, hand) class in quires D-G, where both varieties occur on 8 leaves
    p = 1.0
    for sizes in ([2, 6], [4, 4], [2, 2, 4], [2, 6]):
        ways = factorial(4)
        total = factorial(8)
        for s in sizes:
            ways //= factorial(s // 2)
            total //= factorial(s)
        p *= ways / total
    return p


def order_test(pg, where, perms=2000, seed=9):
    """Same-quire bonus and distance decline of sheet-to-sheet similarity in one class."""
    rows = np.flatnonzero(where)
    sheets = sorted({pg.sheet[i] for i in rows})
    F = np.array([pg.N[[i for i in rows if pg.sheet[i] == s]].sum(0) for s in sheets])
    F /= F.sum(1, keepdims=True)
    S = F @ (pg.K @ F.T)
    q = np.array(["ABCDEFGHIJKLMNOPQRST".index(s[0]) for s in sheets])
    a, b = np.triu_indices(len(sheets), 1)
    v = S[a, b] / S[a, b].mean()
    def stat(q):
        same = q[a] == q[b]
        return v[same].mean() - v[~same].mean(), np.corrcoef(v[~same], abs(q[a] - q[b])[~same])[0, 1]
    obs = stat(q)
    rng = np.random.default_rng(seed)
    null = np.array([stat(q[rng.permutation(len(q))]) for _ in range(perms)])
    return {"sheets": len(sheets), "same_quire_bonus": [round(float(obs[0]), 4), round(float(null[:, 0].std()), 4), round(float((1 + (null[:, 0] >= obs[0]).sum()) / (perms + 1)), 4)],
            "distance_r": [round(float(obs[1]), 3), round(float(null[:, 1].std()), 3), round(float((1 + (null[:, 1] <= obs[1]).sum()) / (perms + 1)), 4)]}


def main():
    res = {"sheet_purity_chance": purity()}
    print("purity", res)
    for ed in ("ZL", "IT"):
        pg = Pages(c.voynich(ed))
        lam = pg.all_lams()
        r = res[ed] = {"groups": {}}
        for g in sorted(set(zip(pg.L, pg.I, pg.H))):
            m = (pg.L == g[0]) & (pg.I == g[1]) & (pg.H == g[2])
            r["groups"]["/".join(g)] = [int(m.sum()), *np.percentile(lam[m], [0, 25, 50, 75, 100]).round(2).tolist()]
            print(ed, "/".join(g), r["groups"]["/".join(g)])
        herb = (pg.I == "H") & np.isin(pg.L, ["A", "B"])
        mid = herb & (lam > 0.25) & (lam < 0.75)
        r["herbal_middle"] = [int(mid.sum()), int(herb.sum()), [f"{pg.pages[i]}{pg.L[i]}{pg.H[i]}:{lam[i]:.2f}" for i in np.flatnonzero(mid)]]
        print("middle", r["herbal_middle"])
        # calibration: same page sizes, stepwise (true lambda 0 or 1) and gradual (uniform)
        rng = np.random.default_rng(4)
        a, b = pg.source((pg.L == "A") & (pg.I == "H")), pg.source((pg.L == "B") & (pg.I == "H"))
        pa, pb = (pg.N[(pg.L == x) & (pg.I == "H")].sum(0) for x in "AB")
        pa, pb = pa / pa.sum(), pb / pb.sum()
        sizes = pg.N[herb].sum(1).astype(int)
        for tag in ("step", "gradual"):
            t = rng.integers(0, 2, len(sizes)) if tag == "step" else rng.uniform(size=len(sizes))
            z = np.array([pg.lam(rng.multinomial(n, (1 - x) * pa + x * pb), a, b) for n, x in zip(sizes, t)])
            r["sim_" + tag] = round(float(((z > 0.25) & (z < 0.75)).mean()), 3)
        print("sim middle share", r["sim_step"], r["sim_gradual"])
        # trend with bound order inside varieties, sheets as units
        for tag, m in {"herbal_A_ABCDEFG": (pg.L == "A") & (pg.I == "H") & (np.array([s[0] in "ABCDEFG" for s in pg.sheet])), "stars_T": np.array([s[0] == "T" for s in pg.sheet]), "bio_M": np.array([s[0] == "M" for s in pg.sheet])}.items():
            sh = list(dict.fromkeys(pg.sheet[m]))
            y = np.array([lam[m & (pg.sheet == s)].mean() for s in sh])
            sd_within = np.mean([lam[m & (pg.sheet == s)].std(ddof=1) for s in sh])
            x = np.arange(len(sh))
            obs = np.corrcoef(x, y)[0, 1]
            null = [np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(2000)]
            r["trend_" + tag] = {"r": round(float(obs), 3), "p_two": round(float(np.mean(np.abs(null) >= abs(obs))), 4), "sheet_means": dict(zip(sh, y.round(2).tolist())), "sd_within_sheet": round(float(sd_within), 3)}
            print(tag, r["trend_" + tag])
        for tag, m in {"herbal_A": (pg.L == "A") & (pg.I == "H") & (np.array([s[0] in "ABCDEFG" for s in pg.sheet])), "herbal_B_hand2": (pg.L == "B") & (pg.I == "H") & (pg.H == "2")}.items():
            r["order_" + tag] = order_test(pg, m)
            print(ed, "order", tag, r["order_" + tag], flush=True)
    # controls for the order test: natural texts in book order and in sheet order
    base = c.voynich()
    for tag, frame in (("book", base), ("sheet", sheet_order(base))):
        got = []
        for n in c.natural_names():
            if n == "nah_nican":
                continue
            pg = Pages(c.wrap(c.tokens(c.natural_text(n)), frame))
            m = (pg.L == "A") & (pg.I == "H") & (np.array([s[0] in "ABCDEFG" for s in pg.sheet]))
            o = order_test(pg, m, 200)
            got.append([o["same_quire_bonus"][0], o["same_quire_bonus"][2], o["distance_r"][0], o["distance_r"][2]])
        g = np.array(got)
        res["natural_order_" + tag] = {"bonus_mean": round(float(g[:, 0].mean()), 4), "bonus_p<.05": int((g[:, 1] < 0.05).sum()), "r_mean": round(float(g[:, 2].mean()), 3), "r_p<.05": int((g[:, 3] < 0.05).sum()), "of": len(g)}
        print("natural", tag, res["natural_order_" + tag], flush=True)
    c.save("r1_prod_drift", res)


if __name__ == "__main__":
    main()
