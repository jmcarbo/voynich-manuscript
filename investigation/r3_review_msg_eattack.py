"""Round 3 review (lens: cryptologist arguing for a message). Is the surviving cell E (glyph sums mod 100, homophonic
differences) attackable in principle? r3_review_msg_ecover showed that at the TRUE key the mutual information of
successive class differences stands about 0.4 bits above shuffle (no-message text under the same key: about 0).
Here: does a PARTIAL key already show it, so that a staged search like attack (a) could climb to the key?
For m = 4..14 (units in order of coverage, as attack (a) orders them): keep the true numbers of the first m units,
score only neighbour triples whose words use those units alone; MI(d_i, d_i+1) minus its mean over 10 shuffles of
d_i+1. Compare with 30 random partial keys on the same units (the null a search must beat), for an E text and a
no-message text written with the same seed.
Run: python -m investigation.r3_review_msg_eattack
"""
import json
from collections import Counter

import numpy as np

from investigation import r2_contest_lib as LB
from investigation import r3_contest_lib as X
from investigation.common import save
from investigation.r1_prod_edges import segments


def mi(a, b, n):
    T = np.zeros((n, n)); np.add.at(T, (a, b), 1); T /= T.sum(); e = T.sum(1, keepdims=True) * T.sum(0, keepdims=True); m = T > 0
    return float((T[m] * np.log2(T[m] / e[m])).sum())


def score(G, w, v, keep, rng, n=100):
    cov = (G[:, ~keep].sum(1) == 0)
    c = (G @ v) % n; ok = cov[w]
    i = np.where(ok[:-2] & ok[1:-1] & ok[2:])[0]
    if len(i) < 200:
        return None, len(i)
    d1 = (c[w[i + 1]] - c[w[i]]) % n; d2 = (c[w[i + 2]] - c[w[i + 1]]) % n
    s = np.mean([mi(d1, rng.permutation(d2), n) for _ in range(10)])
    return mi(d1, d2, n) - s, len(i)


def main():
    C = X.Corpus(segments("ZL"), "B", fit=0)
    R = json.load(open("investigation/results/r3_contest.json"))["cells"]["ZL0"]
    made = C.make(np.array(R["Eh@1.0"]["theta"]), X.CELL["Eh@1.0"], 1234, source="la_vulgate_nt", full=True)
    w = made[0]; ext = made[4]; V = len(C.types)
    w0 = C.make(np.array(R["none"]["theta"]), X.CELL["none"], 1234)
    tabs, units, vs = C._tab[100]
    k = [j for j, t in enumerate(tabs) if np.array_equal(t, ext[:V])][0]; v = np.array(vs[k], np.int64)
    ui = {u: i for i, u in enumerate(units)}; G = np.zeros((V, len(units)), np.int64)
    for i, t in enumerate(C.types):
        for u in LB.U.findall(t):
            G[i, ui[u]] += 1
    # unit order: greedy by token coverage in the E text (what a search would do)
    order, keep = [], np.zeros(len(units), bool)
    tokc = np.bincount(w, minlength=V)
    for _ in range(16):
        best = max((int(tokc[(G[:, ~(keep | (np.arange(len(units)) == u))].sum(1) == 0)].sum()), u) for u in np.where(~keep)[0])
        order.append(best[1]); keep[best[1]] = True
    rng = np.random.default_rng(9); out = dict(units=[units[u] for u in order], rows=[])
    for m in (4, 6, 8, 10, 12, 14, 16):
        kp = np.zeros(len(units), bool); kp[order[:m]] = True
        row = dict(m=m)
        for tag, ww in (("E", w), ("none", w0)):
            t, ntri = score(G, ww, v, kp, rng)
            nul = []
            for _ in range(30):
                vr = v.copy(); vr[kp] = rng.integers(0, 100, kp.sum()); nul.append(score(G, ww, vr, kp, rng)[0])
            nul = np.array([x for x in nul if x is not None])
            row[tag] = dict(triples=ntri, true_key=None if t is None else round(t, 4), random_keys_max=round(float(nul.max()), 4) if len(nul) else None,
                            z=None if t is None or not len(nul) else round(float((t - nul.mean()) / nul.std()), 1))
        out["rows"].append(row); print(row, flush=True)
    save("r3_review_msg_eattack", out)


if __name__ == "__main__":
    main()
