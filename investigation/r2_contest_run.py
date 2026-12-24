"""Equal-complexity contest, part 2: fit every variant on half the sheets, score on the other half.

Family and statistics: investigation/r2_contest_lib.py. 41 cells = no message, plus 5 carriers (L N W M P)
x 2 key scopes (h per hand, s per sheet) x 4 rates (0.1, 0.25, 0.5, 1.0 = share of tokens fixed by
plaintext). Every cell has the same 7 free parameters and the same budget: 240 draws from one prior box,
a quadratic-cubic surrogate of all 30 statistics (15 per half) on those draws, then a fixed search
(5000 random points + 3 local refinements) on the surrogate. Distances are Mahalanobis, with the
covariance of out-of-fold surrogate residuals (sampling error + surrogate error), so correlated
statistics (rep, like1, like23) are not counted twice. Sheets alternate between halves inside each
stratum (Herbal A hand 1 = frame A; Currier B = hand 2 Bio, hand 2 Herbal, hand 3 Stars = frame B).
Word book, edge tables and line tables come from the fit half only.

STAGE R, recovery (run before the manuscript is scored): pseudo-manuscripts from the family itself,
theta drawn from the middle 60% of the prior, plaintexts from three texts NOT used in the tables
(Dante, Cruydeboeck, Vulgate). 30 with no message; 8 for each family at rates 0.5 and 1.0.
For each, every cell is fitted on half 0 and scored on half 1 (D_test). Per family F, the estimated
rate is the rate with least D_test among {0} and F's four rates.
  J_F (Youden) = P(estimate >= 0.5 | truth F at 1.0) - P(estimate >= 0.5 | truth 0).
  Recovery WORKS for F if J_F >= 0.6. Otherwise these statistics cannot tell F's message from none.
STAGE M, manuscript: D_test for each cell, then a parametric bootstrap at the cell's fitted theta
(20 pseudo-manuscripts, each fitted and scored identically): p = share of bootstrap D_test >= observed.
A cell is compatible if p >= 0.05. Largest compatible rate per family = the largest rate with p >= 0.05.
If the no-message cell itself has p < 0.05 in a frame, the family does not describe that frame and
no statement about the message rate is made from it.

PREDICTIONS, written before any held-out manuscript value was computed:
 R1 recovery works (J >= 0.6) for whole-word carriers L, N, W at both scopes, and for P: a message
    forbids identical and near neighbours that no free parameter can restore, and P breaks line rules.
 R2 recovery is weakest for M (middle carrier, edges free); J may be below 0.6 at scope s.
 M1 the no-message cell is compatible in both frames.
 M2 largest compatible rate: <= 0.25 for L, N, W and P; M may stay compatible up to 0.5 or more.
 M3 if M2 holds, a message can only be thin (most tokens nulls) or sit in word middles.
Tests tried: 41 cells x 2 frames compatibility p-values + 10 recovery J per frame; reported all.
Run: python -m investigation.r2_contest_run table A 0-40 | recover A | ms A | report
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from investigation.common import save
from investigation.r1_prod_edges import segments
from investigation.r2_contest_lib import HIGH, LOW, NAMES, UNSEEN, Corpus

FIT = int(os.environ.get("CONTEST_FIT", "0"))  # 1 = swap the halves: fit on the other sheets
CACHE = Path(os.environ["VOYNICH_CONTROLS"]).parent / ("contest" if FIT == 0 else "contest_fit1")
CACHE.mkdir(exist_ok=True)
DRAWS, RATES = 240, (0.1, 0.25, 0.5, 1.0)
CELLS = [(None, 0.0)] + [((k, s), r) for k in "LNWMP" for s in "hs" for r in RATES]
FAMS = [(k, s) for k in "LNWMP" for s in "hs"]
LETTERS = dict(L=1, N=2, W=5.5, M=1, P=2)  # plaintext letters per message token (W: mean word + space)
theta = lambda u: LOW + np.asarray(u) * (HIGH - LOW)
_C = {}


def corpus(frame):
    if frame not in _C:
        _C[frame] = Corpus(segments("ZL"), frame, fit=FIT)
    return _C[frame]


def table(frame, idx):
    C = corpus(frame)
    for j in idx:
        f = CACHE / f"{frame}_{j}.npz"
        if f.exists():
            continue
        cell, rate = CELLS[j]
        rng = np.random.default_rng(1000 * j + ord(frame))
        U = rng.random((DRAWS, 7))
        X = np.array([C.simulate(theta(u), cell, rate, int(rng.integers(1 << 40))) for u in U])
        np.savez(f, u=U, x=X)
        print(frame, j, CELLS[j], "done", flush=True)


def feats(U):
    U = np.atleast_2d(U); d = U.shape[1]
    cols = [np.ones(len(U))] + [U[:, i] for i in range(d)] + [U[:, i] * U[:, j] for i in range(d) for j in range(i, d)] + [U[:, i] ** 3 for i in range(d)]
    return np.stack(cols, 1)


class Sur:
    def __init__(self, frame, j, lam=1e-4):
        z = np.load(CACHE / f"{frame}_{j}.npz"); u, x = z["u"], z["x"]
        F = feats(u); A = F.T @ F + lam * np.eye(F.shape[1])
        self.W = np.linalg.solve(A, F.T @ x)
        R = np.zeros_like(x)
        for k in range(5):  # out-of-fold residuals
            te = np.arange(len(u)) % 5 == k
            Wk = np.linalg.solve(F[~te].T @ F[~te] + lam * np.eye(F.shape[1]), F[~te].T @ x[~te]); R[te] = x[te] - F[te] @ Wk
        self.r2 = 1 - R.var(0) / x.var(0)
        self.P = [np.linalg.inv(np.cov(R[:, h * 15:(h + 1) * 15].T) + 1e-9 * np.eye(15)) for h in (0, 1)]
        self.sd = R.std(0)
        self.grid = np.random.default_rng(9).random((5000, 7))
        self.Fg = feats(self.grid)

    def D(self, U, o, h):
        r = o - feats(U) @ self.W[:, h * 15:(h + 1) * 15]
        return np.einsum("ij,jk,ik->i", r, self.P[h], r)

    def fit(self, o):
        r = o - self.Fg @ self.W[:, :15]; d = np.einsum("ij,jk,ik->i", r, self.P[0], r)
        best = (None, np.inf)
        for s in self.grid[np.argsort(d)[:3]]:
            m = minimize(lambda u: self.D(u, o, 0)[0], s, bounds=[(0, 1)] * 7, method="L-BFGS-B")
            if m.fun < best[1]:
                best = (m.x, float(m.fun))
        return best

    def score(self, x):
        u, dfit = self.fit(x[:15])
        return u, dfit, float(self.D(u, x[15:], 1)[0])


def surrogates(frame):
    return [Sur(frame, j) for j in range(len(CELLS))]


def estimate(Dt, fam):
    idx = [0] + [j for j, (c, r) in enumerate(CELLS) if c == fam]
    return CELLS[idx[int(np.argmin([Dt[j] for j in idx]))]][1]


def recover(frame, n0=30, n1=8):
    C, S = corpus(frame), surrogates(frame)
    rng = np.random.default_rng(77 + ord(frame))
    truths = [0] * n0 + [j for j, (c, r) in enumerate(CELLS) if r in (0.5, 1.0) for _ in range(n1)]
    rows = []
    for t in truths:
        u = 0.2 + 0.6 * rng.random(7); cell, rate = CELLS[t]
        x = C.simulate(theta(u), cell, rate, int(rng.integers(1 << 40)), source=UNSEEN[len(rows) % 3])
        Dt = [S[k].score(x)[2] for k in range(len(CELLS))]
        rows.append((t, Dt))
    np.save(CACHE / f"recover_{frame}.npy", np.array([[t, *d] for t, d in rows]))
    return summarise_recovery(frame)


def summarise_recovery(frame):
    a = np.load(CACHE / f"recover_{frame}.npy"); T, D = a[:, 0].astype(int), a[:, 1:]
    out = {}
    glob = lambda d: CELLS[int(np.argmin(d))][1]
    out["global_false_message_rate"] = round(float(np.mean([glob(d) >= 0.5 for d in D[T == 0]])), 2)
    for fam in FAMS:
        e0 = np.array([estimate(d, fam) for d in D[T == 0]])
        r = {}
        for rate in (0.5, 1.0):
            j = CELLS.index((fam, rate)); e = np.array([estimate(d, fam) for d in D[T == j]])
            r[f"truth{rate}"] = {"est>=0.5": round(float(np.mean(e >= 0.5)), 2), "est>0": round(float(np.mean(e > 0)), 2),
                                 "global>=0.5": round(float(np.mean([glob(d) >= 0.5 for d in D[T == j]])), 2), "n": int(len(e))}
        r["truth0 est>=0.5"] = round(float(np.mean(e0 >= 0.5)), 2); r["truth0 est>0"] = round(float(np.mean(e0 > 0)), 2)
        r["J"] = round(r["truth1.0"]["est>=0.5"] - r["truth0 est>=0.5"], 2)
        r["J_rate0.5"] = round(r["truth0.5"]["est>=0.5"] - r["truth0 est>=0.5"], 2)
        out["".join(fam)] = r
    return out


def manuscript(frame, boot=20):
    C, S = corpus(frame), surrogates(frame)
    o = np.r_[C.stats(C.ids, 0, 1), C.stats(C.ids, 1, 2)]
    rng = np.random.default_rng(5 + ord(frame))
    res = {"obs_fit": dict(zip(NAMES, o[:15].round(3).tolist())), "obs_test": dict(zip(NAMES, o[15:].round(3).tolist())), "cells": {}}
    for j, (cell, rate) in enumerate(CELLS):
        u, dfit, dtest = S[j].score(o)
        B = []
        for b in range(boot):
            x = C.simulate(theta(u), cell, rate, int(rng.integers(1 << 40)))
            B.append(S[j].score(x)[1:])
        B = np.array(B)
        mu = feats(u) @ S[j].W
        name = "none" if cell is None else "".join(cell) + f"@{rate}"
        res["cells"][name] = dict(D_fit=round(dfit, 1), D_test=round(dtest, 1), p_fit=round(float(np.mean(B[:, 0] >= dfit)), 3),
                                  p_test=round(float(np.mean(B[:, 1] >= dtest)), 3), boot_test_median=round(float(np.median(B[:, 1])), 1),
                                  theta=dict(zip("beta s_sheet s_leaf c_exact c_alt rho nu".split(), theta(u).round(3).tolist())),
                                  z_test=dict(zip(NAMES, ((o[15:] - mu[0, 15:]) / S[j].sd[15:]).round(1).tolist())))
        print(frame, name, {k: v for k, v in res["cells"][name].items() if k not in ("theta", "z_test")}, flush=True)
    res["surrogate_R2_median"] = {("none" if c is None else "".join(c) + f"@{r}"): round(float(np.median(S[j].r2)), 2) for j, (c, r) in enumerate(CELLS)}
    out = {}
    for fam in FAMS:
        cs = {r: res["cells"]["".join(fam) + f"@{r}"] for r in RATES}
        ok = [r for r in RATES if cs[r]["p_test"] >= 0.05]
        least = min([(res["cells"]["none"]["D_test"], 0.0)] + [(cs[r]["D_test"], r) for r in RATES])[1]
        out["".join(fam)] = dict(largest_compatible_rate=max(ok) if ok else 0.0, letters_per_token=round((max(ok) if ok else 0) * LETTERS[fam[0]], 2),
                                 rate_with_least_D_test=least, p_test_by_rate={r: cs[r]["p_test"] for r in RATES})
    res["families"] = out
    best = min(res["cells"].items(), key=lambda kv: kv[1]["D_test"])
    res["best_cell"] = [best[0], best[1]["D_test"], best[1]["p_test"]]
    print(frame, "families", out, "best", res["best_cell"], flush=True)
    np.save(CACHE / f"ms_{frame}.npy", np.array([0]))
    (CACHE / f"ms_{frame}.json").write_text(__import__("json").dumps(res))
    return res


if __name__ == "__main__":
    cmd, frame = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "table":
        a, b = map(int, sys.argv[3].split("-")); table(frame, range(a, b + 1))
    elif cmd == "recover":
        r = recover(frame); print(r); (CACHE / f"recover_{frame}.json").write_text(__import__("json").dumps(r))
    elif cmd == "ms":
        manuscript(frame)
    elif cmd == "check":  # fit half of the manuscript against the prior predictive of the no-message cell
        C = corpus(frame); o = C.stats(C.ids, 0, 1)
        z = np.load(CACHE / f"{frame}_0.npz")["x"][:, :15]
        print("fit-half obs ", dict(zip(NAMES, o.round(2))))
        print("prior 5%     ", dict(zip(NAMES, np.percentile(z, 5, 0).round(2))))
        print("prior 95%    ", dict(zip(NAMES, np.percentile(z, 95, 0).round(2))))
        S = Sur(frame, 0); u, d = S.fit(o); print("fit", theta(u).round(3), round(d, 1), "surrogate R2", S.r2[:15].round(2))
    elif cmd == "report":
        import json
        res = {f: {"recovery": json.loads((CACHE / f"recover_{f}.json").read_text()), "manuscript": json.loads((CACHE / f"ms_{f}.json").read_text())} for f in "AB"}
        # relative check, robust to a common level of misfit: dD = D_test(F@r) - D_test(none). Where does the
        # manuscript's dD fall among recovery texts that truly carry F@r, and among texts with no message?
        for f in "AB":
            a = np.load(CACHE / f"recover_{f}.npy"); T, D = a[:, 0].astype(int), a[:, 1:]
            cells = res[f]["manuscript"]["cells"]; rel = {}
            for j, (c, r) in enumerate(CELLS):
                if c is None or r < 0.5:
                    continue
                name = "".join(c) + f"@{r}"; ms = cells[name]["D_test"] - cells["none"]["D_test"]
                d1, d0 = D[T == j, j] - D[T == j, 0], D[T == 0, j] - D[T == 0, 0]
                rel[name] = dict(ms_dD=round(ms, 1), share_true_msg_texts_at_least_as_extreme=round(float(np.mean(d1 >= ms)), 2),
                                 true_msg_dD_range=[round(float(d1.min()), 1), round(float(d1.max()), 1)],
                                 share_no_msg_texts_at_least_as_extreme=round(float(np.mean(d0 >= ms)), 2), no_msg_dD_median=round(float(np.median(d0)), 1))
            res[f]["relative"] = rel
            print(f, {k: (v["ms_dD"], v["share_true_msg_texts_at_least_as_extreme"], v["true_msg_dD_range"], v["share_no_msg_texts_at_least_as_extreme"]) for k, v in rel.items()})
        res["split"] = json.loads((Path(__file__).parent / "results" / "r2_contest_split.json").read_text())
        save("r2_contest", res)
