"""Calibration of r1_review_stats_order2.
 null  : manuscript after swapping words between slots of the same page with equal first two and last two glyphs
         (every touching two-glyph pair stays put). Edge-only dependence is intact, so excess must be ~0.
 line  : manuscript with interior words of each line shuffled: what likeness inside a line alone gives.
 edge3 : w' held to its first THREE glyphs. far2: pairs up to two edits apart dropped as well."""
import numpy as np

import investigation.r1_review_stats_order2 as o2
from investigation import r1_crypt_lib as lib
from investigation.common import save
from investigation.r1_crypt_within_hand import BLOCK, block
from investigation.r1_ling_tokens import lev


def total(blocks, lag, edge, drop, rng):
    r = [o2.excess(b, lag, edge, drop, rng, B=30) for b in blocks]; w = np.array([x[3] for x in r], float); w /= w.sum()
    return float(sum(a * x[0] for a, x in zip(w, r))), float(np.sqrt(sum((a * x[1]) ** 2 for a, x in zip(w, r)))), float(sum(a * x[2] for a, x in zip(w, r)))


out = {}
for n in ("ZL", "IT", "naibbe:it_dante", "naibbe_pliny", "timm1", "v12", "la_pliny"):
    rng = np.random.default_rng(8); B = [block(n, w) for w in BLOCK.values()]; row = {}
    row["edge-preserving swap, lag1"] = [round(x, 3) for x in np.mean([total([lib.swap_same_edges(b, rng, 2)[0] for b in B], 1, 2, True, rng)[:1] for _ in range(4)], 0)]
    row["line shuffle, lag1"] = [round(x, 3) for x in np.mean([total([lib.shuffle_lines(b, rng) for b in B], 1, 2, True, rng)[:1] for _ in range(4)], 0)]
    for lag in (1, 2): row[f"edge3 lag{lag}"] = [round(x, 3) for x in total(B, lag, 3, True, rng)]
    keep = o2.near; o2.near = lambda a, b: keep(a, b) or lev(lib.glyphs(a), lib.glyphs(b)) <= 2
    for lag in (1, 2): row[f"far2 lag{lag}"] = [round(x, 3) for x in total(B, lag, 2, True, rng)]
    o2.near = keep; out[n] = row; print(n, row, flush=True)
save("r1_review_stats_order3", out)
