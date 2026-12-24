"""Can an unfitted message-free process give the manuscript's page pattern in Herbal A
(weak exact clustering of rare words, R2 about 1.7-2.8, stronger near-form clustering,
Rnear about 2.3-2.7, and a page jump in near-forms), which no control in seman-1 matched?

Process 'alter-copy' (no message, three settings fixed in advance, not tuned):
 each token on a page is, with probability f, a fresh draw from a global pool, else a copy
 of a random earlier token of the SAME page with exactly one glyph changed (substitute,
 insert or delete; glyphs drawn from the pool's glyph frequencies). Pool = Herbal A
 (ZL) token frequencies, or the 6-seed-independent Timm text, to show the pool does not
 matter. Pages have Herbal A's 95 page sizes and names.
Measures are those of seman-1 (r1_seman_rarepairs.R) and seman-7 (page jump, split by
cut type, from r1_review_nomsg_pagejump).
"""
import random

import numpy as np

from investigation.common import _generated, save, voynich, words
from investigation.r1_review_nomsg_pagejump import jump, units
from investigation.r1_seman_rarepairs import R


def generate(names, sizes, pool, f, seed):
    rng = random.Random(seed)
    glyphs = [g for w in pool for g in w]
    out = []
    for n in sizes:
        page = []
        for _ in range(n):
            if not page or rng.random() < f:
                page.append(rng.choice(pool))
                continue
            w = rng.choice(page)
            k = rng.randrange(len(w) + 1)
            op = rng.random()
            if op < 0.5 and k < len(w):
                w = w[:k] + rng.choice(glyphs) + w[k + 1:]
            elif op < 0.75 or len(w) < 3:
                w = w[:k] + rng.choice(glyphs) + w[k:]
            else:
                w = w[:k] + w[k + 1:] if k < len(w) else w[:-1]
            page.append(w)
        out.append(page)
    return out


if __name__ == "__main__":
    names, U = units(voynich("ZL", L="A", H="1", I="H"))
    sizes = [len(u) for u in U]
    pools = {"HerbalA pool": words(voynich("ZL", L="A", H="1", I="H")), "Timm pool": _generated("timm").split()}
    res = {"ZL": R(U, 200)}
    print("ZL", {k: res["ZL"][k] for k in ("R2", "R2_ci", "Rnear", "Rnear_ci")})
    for pn, pool in pools.items():
        for f in (0.3, 0.5, 0.7):
            rows = []
            for s in range(4):
                P = generate(names, sizes, pool, f, s)
                r = R(P, 2); j = jump(names, P, boot=30)
                rows.append([r["R2"], r["Rnear"], j["all cuts"]["all"][0], j["all cuts"]["near"][0], j["all cuts"]["nearrare"][0], j["same leaf"]["all"][0], j["other leaf"]["all"][0]])
            m = np.array(rows, float)
            res[f"NONE altercopy {pn} f={f}"] = {"R2": m[:, 0].round(2).tolist(), "Rnear": m[:, 1].round(2).tolist(),
                                                 "jump all/near/nearrare": m[:, 2:5].mean(0).round(2).tolist(),
                                                 "jump exact same leaf/other leaf": m[:, 5:7].mean(0).round(2).tolist()}
            print(f"altercopy {pn} f={f}", res[f"NONE altercopy {pn} f={f}"], flush=True)
    save("r1_review_nomsg_altercopy", res)
