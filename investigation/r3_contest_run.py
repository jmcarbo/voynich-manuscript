"""Joined contest, part 2: fit every variant on half the folded sheets, score it on the other half (Currier B).

Family, carriers and the two repairs: r3_contest_lib. Same budget for all 28 cells: 9 free parameters, 400 prior draws,
one quadratic-cubic surrogate of the 30 numbers (15 statistics x 2 halves), one fixed search on the FIT half's 15
statistics, Mahalanobis distance with the covariance of out-of-fold residuals (sampling, key and surrogate error).
Word book, touching table, second word-edge table and line tables come from the fit half only. FIT=1 swaps the halves.

DECISION RULES, fixed before any manuscript value of this family was computed
 gate        No message must have p_fit >= .05 AND p_test >= .05 (200 bootstraps), else that direction decides nothing.
 compatible  A cell is compatible in a direction if p_fit >= .05 and p_test >= .05 (100 bootstraps, 200 for key cells).
 excluded    Not compatible in BOTH directions (ZL). One of two = undecided. The IT edition is a sensitivity check on the
             same object, not a replication.
 recovery    At the parameters fitted to the manuscript, texts with fresh plaintexts (Dante, Cruydeboeck, Vulgate) are put
             through the whole contest. AUC = chance that D_test(cell) - D_test(none) ranks a true message text below a
             no-message text. The contest can tell a carrier from no message if AUC >= .80, cannot if AUC <= .65, else weak.
PREDICTIONS (written before the run)
 1 no message passes the gate in both directions.
 2 one-letter glyph-sum differences (Dh@1.0, and Eh@1.0 with homophones) and the folded 4x2 edge cipher (F4h@1.0) are compatible.
 3 excluded in both directions: code book Wh/Ws@1.0, unfolded pair cipher Ph@1.0, pair classes Nh/Ns@1.0, DNh@1.0
   (two letters a word in whole-word classes flatten word frequencies).
 4 8x4 folds: undecided. Letters and middles at 1.0 with one key: compatible, now that the writer may retry.
 5 AUC for Eh@1.0 against no message <= .65; for Dh@1.0 higher, because J sees its letter frequencies.
A result against 2 or 5 (E) means the habit-preserving message can be seen after all.
Tests counted: 28 cells x 2 p-values x 2 directions = 112, plus IT.
Run: ED=ZL FIT=0 python -m investigation.r3_contest_run table | ms | recover
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

from investigation.r1_prod_edges import segments
from investigation import r3_contest_lib as X

ED, FIT = os.environ.get("ED", "ZL"), int(os.environ.get("FIT", "0"))
DRAWS, D9 = int(os.environ.get("DRAWS", "400")), 9
KEY = ["none", "Eh@1.0", "Dh@1.0", "F4h@1.0", "F8h@1.0", "Lh@1.0", "Nh@1.0", "Wh@1.0", "Mh@1.0", "DNh@1.0", "Gh@1.0", "Lh@0.5", "Nh@0.5", "Dh@0.5", "Eh@0.5"]
WANT = os.environ["CELLS"].split(",") if "CELLS" in os.environ else [X.name(c) for c in X.CELLS]
tag = f"{ED}{FIT}"
_C = {}


def corpus():
    if tag not in _C:
        if ED in ("ZL", "IT"):
            segs = segments(ED)
        else:
            from investigation.r3_contest_outside import outside
            segs = outside(ED)
        _C[tag] = X.Corpus(segs, "B", fit=FIT)
    return _C[tag]


def seed_of(n):
    return sum(ord(c) * 31 ** i for i, c in enumerate(tag + n)) % (1 << 31)


def table():
    C = corpus()
    for n in WANT:
        f = X.OUT / f"{tag}_{n}.npz"
        if f.exists():
            continue
        rng = np.random.default_rng(seed_of(n)); U = rng.random((DRAWS, D9))
        np.savez(f, u=U, x=np.array([C.sim(u, X.CELL[n], int(rng.integers(1 << 40))) for u in U])); print("table", tag, n, flush=True)


def feats(U):
    U = np.atleast_2d(U); i, j = np.triu_indices(U.shape[1])
    return np.concatenate([np.ones((len(U), 1)), U, U[:, i] * U[:, j], U ** 3], 1)


GRID = np.random.default_rng(9).random((8000, D9)); FG = feats(GRID); EPS = np.eye(D9) * 1e-4


class Sur:
    def __init__(self, n, lam=1e-3):
        z = np.load(X.OUT / f"{tag}_{n}.npz"); u, x = z["u"], z["x"]; F = feats(u); I = lam * np.eye(F.shape[1])
        self.W = np.linalg.solve(F.T @ F + I, F.T @ x); R = np.zeros_like(x)
        for k in range(10):
            te = np.arange(len(u)) % 10 == k; R[te] = x[te] - F[te] @ np.linalg.solve(F[~te].T @ F[~te] + I, F[~te].T @ x[~te])
        self.r2 = 1 - R.var(0) / x.var(0); self.sd = R.std(0)
        S = [np.cov(R[:, h * 15:(h + 1) * 15].T) + 1e-9 * np.eye(15) for h in (0, 1)]
        self.P = [np.linalg.inv(s) for s in S]; self.ld = [float(np.linalg.slogdet(s)[1]) for s in S]; self.G = FG @ self.W[:, :15]

    def D(self, U, o, h):
        r = o - feats(U) @ self.W[:, h * 15:(h + 1) * 15]; return np.einsum("ij,jk,ik->i", r, self.P[h], r)

    def fit(self, o):
        r = o - self.G; d = np.einsum("ij,jk,ik->i", r, self.P[0], r); best = (None, np.inf)

        def fg(u):
            v = self.D(np.r_[u[None], u + EPS], o, 0); return v[0], (v[1:] - v[0]) / 1e-4
        for s in GRID[np.argsort(d)[:3]]:
            m = minimize(fg, s, jac=True, bounds=[(0, 1)] * D9, method="L-BFGS-B")
            if m.fun < best[1]:
                best = (m.x, float(m.fun))
        return best

    def score(self, x):
        u, df = self.fit(x[:15]); return u, df, float(self.D(u, x[15:], 1)[0])


def ratio(q):
    return {k: float(np.log((o + 1) / (e + 1))) for k, (o, e) in q.items()}


def ms():
    C = corpus(); o = C.both(C.ids); res = {"obs_fit": dict(zip(X.NAMES, o[:15].round(3).tolist())), "obs_test": dict(zip(X.NAMES, o[15:].round(3).tolist())),
                                                                                 "raw_shq_reading_order": {h: X.shq(C, C.ids, k) for h, k in (("fit", 0), ("test", 1))}, "cells": {}}
    f = X.OUT / f"ms_{tag}.json"
    if f.exists():
        res["cells"] = json.loads(f.read_text())["cells"]
    m1 = ratio(X.shq(C, C.ids, 1)); print(tag, res["obs_fit"], res["obs_test"], res["raw_shq_reading_order"], flush=True)
    for n in WANT:
        if n in res["cells"] or not (X.OUT / f"{tag}_{n}.npz").exists():
            continue
        rng = np.random.default_rng(seed_of("ms" + n)); S = Sur(n); u, df, dt = S.score(o); B, Q = [], []; nb = 200 if n in ("none", "Eh@1.0", "Dh@1.0", "F4h@1.0", "F8h@1.0") else 100
        for b in range(nb):
            sd = int(rng.integers(1 << 40)); w = C.make(X.theta(u), X.CELL[n], sd); B.append(S.score(C.both(w, sd % 10**9 + 1))[1:])
            if b < 40:
                Q.append(ratio(X.shq(C, w, 1)))
        B = np.array(B); mu = (feats(u) @ S.W)[0]
        chk = {k: dict(ms=round(m1[k], 2), gen=np.percentile([q[k] for q in Q], [2.5, 50, 97.5]).round(2).tolist()) for k in m1}
        r = dict(D_fit=round(df, 1), p_fit=round(float((B[:, 0] >= df).mean()), 3), D_test=round(dt, 1), p_test=round(float((B[:, 1] >= dt).mean()), 3), n_boot=nb,
                 q95=np.percentile(B, 95, 0).round(1).tolist(), med=np.median(B, 0).round(1).tolist(), logdet_test=round(S.ld[1], 1), theta=X.theta(u).round(3).tolist(), r2=round(float(np.median(S.r2)), 2),
                 z_test={a: b for a, b in zip(X.NAMES, ((o[15:] - mu[15:]) / S.sd[15:]).round(1).tolist()) if abs(b) >= 2}, shq=chk)
        res["cells"][n] = r; f.write_text(json.dumps(res)); print(tag, n, {k: v for k, v in r.items() if k not in ("n_boot", "r2")}, flush=True)
    return res


def auc(a, b):
    """Chance that a value of a lies below a value of b."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None]; return float((a < b).mean() + .5 * (a == b).mean())


def recover():
    C = corpus(); M = json.loads((X.OUT / f"ms_{tag}.json").read_text())["cells"]; rng = np.random.default_rng(71 + FIT); S = {n: Sur(n) for n in WANT}; keys = [k for k in KEY if k in WANT]
    lo = lambda n: (np.array(M[n]["theta"]) - X.LOW) / (X.HIGH - X.LOW); rows = {}
    for t in keys:
        rows[t] = []
        for i in range(60 if t == "none" else 24):
            x = C.sim(lo(t), X.CELL[t], int(rng.integers(1 << 40)), X.UNSEEN[i % 3]); rows[t].append({n: S[n].score(x)[1:] for n in keys})
        print("recover", tag, t, flush=True)
    ok = lambda r, n: r[n][0] <= M[n]["q95"][0] and r[n][1] <= M[n]["q95"][1]; out = {}
    for t in keys[1:]:
        d1, d0 = [r[t][1] - r["none"][1] for r in rows[t]], [r[t][1] - r["none"][1] for r in rows["none"]]; mv = M[t]["D_test"] - M["none"]["D_test"]
        b = [auc(rng.choice(d1, len(d1)), rng.choice(d0, len(d0))) for _ in range(500)]
        out[t] = dict(AUC=round(auc(d1, d0), 2), CI=np.percentile(b, [2.5, 97.5]).round(2).tolist(), J_least_distance=round(float(np.mean(np.array(d1) < 0) - np.mean(np.array(d0) < 0)), 2),
                      true_message_text_passes_none=round(float(np.mean([ok(r, "none") for r in rows[t]])), 2), true_message_text_passes_own=round(float(np.mean([ok(r, t) for r in rows[t]])), 2),
                      no_message_text_passes_cell=round(float(np.mean([ok(r, t) for r in rows["none"]])), 2), ms_dD=round(mv, 1), share_true_ge_ms=round(float(np.mean(np.array(d1) >= mv)), 2),
                      share_none_ge_ms=round(float(np.mean(np.array(d0) >= mv)), 2), median_dD_true=round(float(np.median(d1)), 1), median_dD_none=round(float(np.median(d0)), 1), n=[len(d1), len(d0)])
        print(tag, t, out[t], flush=True)
    out["none"] = dict(no_message_text_passes_none=round(float(np.mean([ok(r, "none") for r in rows["none"]])), 2))
    (X.OUT / f"rec_{tag}.json").write_text(json.dumps(out)); return out


if __name__ == "__main__":
    for c in sys.argv[1:]:
        {"table": table, "ms": ms, "recover": recover}[c]()
