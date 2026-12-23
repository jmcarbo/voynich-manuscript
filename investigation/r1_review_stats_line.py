"""Reviewer: is the line itself a unit of vocabulary (beyond page and place in line), and is the lag-1 excess of
r1_review_stats_order2 still there without paragraph-first lines? Lags 1-5; same exchange test, near pairs dropped.
Also the share expected if words near in the text but in the NEXT line are used instead of the same line."""
import numpy as np
import investigation.r1_review_stats_order2 as o2
from investigation.common import save
from investigation.r1_crypt_within_hand import BLOCK, block
out = {}
for n in ("ZL", "IT", "naibbe:it_dante", "timm1", "v12", "la_pliny", "tr_nt"):
    rng = np.random.default_rng(12); row = {}; bl = [[x for x in block(n, w) if n.startswith("timm") or not x.start] for w in BLOCK.values()]
    for lag in (1, 2, 3, 4, 5):
        r = [o2.excess(b, lag, 2, True, rng, B=25) for b in bl]; w = np.array([x[3] for x in r], float); w /= w.sum(); e = sum(a * x[0] for a, x in zip(w, r)); s = np.sqrt(sum((a * x[1]) ** 2 for a, x in zip(w, r))); row[f"lag{lag}"] = [round(float(e), 3), round(float(s), 3)]
    out[n] = row; print(n, row, flush=True)
save("r1_review_stats_line", out)
