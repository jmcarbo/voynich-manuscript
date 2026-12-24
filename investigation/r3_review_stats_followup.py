"""Review (statistics), two follow-ups.
fold: F8h@1.0 at its best point in the WIDE box (r3_review_stats_foldbox), scored without surrogate as in r3_review_stats_contestdirect.
it:   attack (a) on IT-edition no-message texts of the round 3 contest (Rule 2, line edges in the null), same six moduli, 18,900 tokens:
      is IT's J = .0057, above every null the author had, still above nulls that contain Rule 2?
Run: FIT=0 python -m investigation.r3_review_stats_followup fold ; ED=IT FIT=0 python -m investigation.r3_review_stats_followup it"""
import json
import sys
import time

import numpy as np

from investigation import r3_contest_lib as X
base = X.OUT
if sys.argv[1] == "fold":
    X.OUT = base.parent / "rev_stats" / "foldbox"; X.H10[0], X.H10[7], X.H10[8] = 6., 4., 7.
from investigation import r3_contest_run as R
from investigation.r3_review_stats_contestdirect import maha

C = R.corpus(); t0 = time.time()
if sys.argv[1] == "fold":
    o = C.both(C.ids)
    for n in ("F8h@1.0",):
        S = R.Sur(n); u, _, _ = S.score(o); rng = np.random.default_rng(77); T = np.array([C.sim(u, X.CELL[n], int(rng.integers(1 << 40))) for _ in range(200)])
        U = np.array([S.fit(t[:15])[0] for t in T]); U = np.clip(u + U - U.mean(0), 0, 1); T2 = np.array([C.sim(v, X.CELL[n], int(rng.integers(1 << 40))) for v in U])
        for nm, Z in (("exact", T), ("jittered", T2)):
            for h, s in (("fit", slice(0, 15)), ("held-out", slice(15, 30))):
                D, p, med, z = maha(o[s], Z[:, s]); print(R.tag, n, "wide box", nm, h, f"D {D:.0f} median {med:.0f} p {p:.3f}", {X.NAMES[j]: round(float(z[j]), 1) for j in range(15) if abs(z[j]) >= 2.5}, f"{time.time()-t0:.0f}s", flush=True)
else:
    from investigation import r3_attack_lib as A
    from investigation.r3_attack_run import MODULI
    th = np.array(json.loads((base / f"ms_{'IT1'}.json").read_text())["cells"]["none"]["theta"])
    for s in range(3):
        w = C.make(th, X.CELL["none"], 7100 + s); t = [C.types[x] for x in w][:18900]; js = {n: round(A.dsum_beam(t, n)["J"], 4) for n in MODULI}
        print("IT no message with Rule 2", s, "max J", max(js.values()), js, f"{time.time()-t0:.0f}s", flush=True)
