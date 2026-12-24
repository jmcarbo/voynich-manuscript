"""Review (statistics), contest: is 'no message passes' a statement about the manuscript or about a wide surrogate?

The contest scores the manuscript with the covariance of out-of-fold surrogate residuals (sampling + key + SURROGATE error).
Here no surrogate: 200 fresh whole texts are written at the manuscript-fitted parameters of each cell, and the manuscript's 15
held-out statistics are compared with that cloud alone (Mahalanobis, shrunk not at all, leave-one-out reference).
Held-out statistics were not used to choose the parameters, so parameter error is the only thing left out; to allow for it
a second reference draws every text at its own refitted-size jitter: parameters perturbed by the spread of refits
(bootstrap refits of no-message texts through the contest's own surrogate).
Rule fixed before the run: 'passes sharply' if p >= .05 under the jittered reference.
Run: FIT=0 python -m investigation.r3_review_stats_contestdirect none Eh@1.0 ...
"""
import json
import sys
import time

import numpy as np

from investigation import r3_contest_lib as X
from investigation import r3_contest_run as R


def maha(o, T):
    mu, S = T.mean(0), np.cov(T.T); d = o - mu; D = float(d @ np.linalg.solve(S, d)); n = len(T); P = np.linalg.inv(S)
    q = np.einsum("ij,jk,ik->i", T - mu, P, T - mu); loo = q * (n / (n - 1)) ** 2 * (n - 2) / np.maximum(n - 1 - n / (n - 1) * q, 1e-9) * (n - 1) / n  # leave-one-out distances
    return D, float((loo >= D).mean()), np.median(loo), (d / T.std(0))


if __name__ == "__main__":
    C = R.corpus(); M = json.loads((X.OUT / f"ms_{R.tag}.json").read_text())["cells"]; o = C.both(C.ids); N = 200
    for n in sys.argv[1:]:
        t0 = time.time(); S = R.Sur(n); th = np.array(M[n]["theta"]); u = (th - X.LOW) / (X.HIGH - X.LOW); rng = np.random.default_rng(1234)
        T = np.array([C.sim(u, X.CELL[n], int(rng.integers(1 << 40))) for _ in range(N)])
        U = np.array([S.fit(t[:15])[0] for t in T])  # refits of texts born at u: what the contest's own fit does
        U = np.clip(u + (U - U.mean(0)), 0, 1)
        T2 = np.array([C.sim(v, X.CELL[n], int(rng.integers(1 << 40))) for v in U])
        a, b = maha(o[15:], T[:, 15:]), maha(o[15:], T2[:, 15:])
        ratio = float(np.median(S.sd[15:] / T[:, 15:].std(0)))
        z = {X.NAMES[j]: (round(float(a[3][j]), 1), round(float(b[3][j]), 1)) for j in range(15) if max(abs(a[3][j]), abs(b[3][j])) >= 2}
        print(R.tag, f"{n:8s} contest p_test {M[n]['p_test']}, surrogate sd / text sd (median of 15) {ratio:.1f} | exact point D {a[0]:.0f} (median {a[2]:.0f}) p {a[1]:.3f} | jittered D {b[0]:.0f} (median {b[2]:.0f}) p {b[1]:.3f} | z (exact, jittered) {z} | {time.time()-t0:.0f}s", flush=True)
