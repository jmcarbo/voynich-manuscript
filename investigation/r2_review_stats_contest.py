"""Reviewer checks of the r2_contest result (statistics lens). Uses the author's cached tables, changes nothing.
  boot FRAME      more bootstrap draws for key cells (author: 20), D_fit and D_test
  recover FRAME   recovery repeated at the parameters FITTED to the manuscript (author: middle 60% of the prior box)
CONTEST_FIT=1 gives the swapped split."""
import json, sys
import numpy as np
from investigation.r2_contest_run import *

cmd, frame = sys.argv[1], sys.argv[2]
C = corpus(frame); ms = json.loads((CACHE / f"ms_{frame}.json").read_text())["cells"]
name = lambda j: "none" if CELLS[j][0] is None else "".join(CELLS[j][0]) + f"@{CELLS[j][1]}"
PAR = "beta s_sheet s_leaf c_exact c_alt rho nu".split()
th = lambda j: np.array([ms[name(j)]["theta"][p] for p in PAR])
o = np.r_[C.stats(C.ids, 0, 1), C.stats(C.ids, 1, 2)]
if cmd == "boot":
    rng = np.random.default_rng(99); want = sys.argv[3].split(",")
    for j in range(len(CELLS)):
        if name(j) not in want: continue
        S = Sur(frame, j); u, df, dt = S.score(o); n = int(sys.argv[4])
        B = np.array([S.score(C.simulate(theta(u), *CELLS[j], int(rng.integers(1 << 40))))[1:] for _ in range(n)])
        print(FIT, frame, name(j), f"D_fit {df:.1f} p_fit {(B[:,0]>=df).mean():.3f} | D_test {dt:.1f} p_test {(B[:,1]>=dt).mean():.3f} boot 50/90/95/99% {np.percentile(B[:,1],[50,90,95,99]).round(1)}",flush=True)
if cmd == "recover":
    u0 = (th(0) - LOW) / (HIGH - LOW); print("manuscript-fitted point in the prior box (author's recovery used 0.2-0.8):", dict(zip(PAR, u0.round(2))))
    S = surrogates(frame); rng = np.random.default_rng(5)
    D0 = np.array([[s.score(C.simulate(th(0), None, 0, int(rng.integers(1 << 40)), source=UNSEEN[0]))[2] for s in S] for _ in range(20)])
    print("no message, best cell rate>=0.5:", np.mean([CELLS[int(np.argmin(d))][1] >= .5 for d in D0]), " best cell rate>0:", np.mean([CELLS[int(np.argmin(d))][1] > 0 for d in D0]))
    for fam in FAMS:
        idx = [0] + [j for j, (c, r) in enumerate(CELLS) if c == fam]; e0 = np.array([estimate(d, fam) for d in D0]); row = {}
        for j in idx[2:]:
            e = []
            for k in range(8):
                x = C.simulate(th(j), *CELLS[j], int(rng.integers(1 << 40)), source=UNSEEN[k % 3]); d = np.full(len(CELLS), np.inf)
                for i in idx: d[i] = S[i].score(x)[2]
                e.append(estimate(d, fam))
            e = np.array(e); row[CELLS[j][1]] = (round(float((e >= .5).mean() - (e0 >= .5).mean()), 2), round(float((e > 0).mean() - (e0 > 0).mean()), 2))
        print(frame, "".join(fam), "J(est>=0.5), J(est>0) by true rate", row, "false >0:", round(float((e0 > 0).mean()), 2), flush=True)
