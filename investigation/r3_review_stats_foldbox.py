"""Review (statistics), contest: the 8x4 folded edge cipher (F8h@1.0) is 'firmly excluded', but its fitted parameters sit ON the
edge of the allowed box in both directions (beta 2.5 of max 2.5, line-edge exponent 2.6-3.0 of max 3.0). Same contest, same
400 draws, same surrogate and bootstrap, only the box is wider: beta to 6, lam to 7, gam to 4. If it now passes, the exclusion was
a limit of the prior. No message is given the same wide box as a control. Rule: as r3_contest_run (p_fit, p_test >= .05).
Run: FIT=0 python -m investigation.r3_review_stats_foldbox F8h@1.0 none
"""
import sys
import time
from pathlib import Path

import numpy as np

from investigation import r3_contest_lib as X
OUT = X.OUT.parent / "rev_stats" / "foldbox"; OUT.mkdir(parents=True, exist_ok=True)
X.OUT = OUT
from investigation import r3_contest_run as R

X.H10[0], X.H10[7], X.H10[8] = 6., 4., 7.
C = R.corpus(); o = C.both(C.ids)
for n in sys.argv[1:]:
    t0 = time.time(); R.WANT[:] = [n]; R.table(); S = R.Sur(n); u, df, dt = S.score(o); rng = np.random.default_rng(8); B = []
    for b in range(100):
        sd = int(rng.integers(1 << 40)); B.append(S.score(C.sim(u, X.CELL[n], sd))[1:])
    B = np.array(B); mu = (R.feats(u) @ S.W)[0]; print(R.tag, n, "wide box: D_fit", round(df, 1), "p_fit", (B[:, 0] >= df).mean(), "D_test", round(dt, 1), "p_test", (B[:, 1] >= dt).mean(), "theta", dict(zip(X.PARAMS, X.theta(u).round(2))),
          "z_test", {a: b for a, b in zip(X.NAMES, ((o[15:] - mu[15:]) / S.sd[15:]).round(1).tolist()) if abs(b) >= 2}, "z_fit", {a: b for a, b in zip(X.NAMES, ((o[:15] - mu[:15]) / S.sd[:15]).round(1).tolist()) if abs(b) >= 2}, f"{time.time()-t0:.0f}s", flush=True)
