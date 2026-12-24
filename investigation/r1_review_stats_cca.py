"""Is crypt1's 'about 0 beyond two glyphs' a property of the manuscript or of the settings (350 features,
8 directions, fixed ridge)? Same function, same blocks, other settings, excess over line shuffles.
Settings: (features, directions, folds)."""
import sys
import numpy as np
from investigation import r1_crypt_lib as lib
from investigation.common import save
from investigation.r1_crypt_within_hand import BLOCK, block
out = {}
for n in sys.argv[1:] or ["ZL", "IT", "naibbe_pliny", "naibbe:it_dante", "timm1", "v12"]:
    B = [block(n, w) for w in BLOCK.values()]; row = {}; rng = np.random.default_rng(1)
    for top, K, ridge in ((350, 8, .02), (80, 8, .02), (40, 4, .02), (350, 3, .3)):
        e = np.zeros((3, 2)); s = np.zeros((3, 2)); m = []
        for i, L in enumerate(B):
            d = lib.Design(L, top); f = lambda ls: np.array([lib.dependence(d, lib.pairs(ls), q, folds=5, K=K, ridge=ridge) for q in (1, 2)])
            nul = np.array([f(lib.shuffle_lines(L, rng)) for _ in range(4)]); e[i] = f(L) - nul.mean(0); s[i] = nul.std(0, ddof=1); m.append(len(lib.pairs(L)))
        w = np.array(m) / sum(m); row[f"top{top} K{K} ridge{ridge}"] = dict(edge1=round(float(w @ e[:, 0]), 3), edge2=round(float(w @ e[:, 1]), 3), sd2=round(float(np.sqrt(((w * s[:, 1]) ** 2).sum())), 3), blocks2=e[:, 1].round(2).tolist())
    out[n] = row; print(n, row, flush=True)
save("r1_review_stats_cca", out)
