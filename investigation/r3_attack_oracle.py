"""Round 3 attack, (c) follow-up: is the folded-edge null a search failure or a blind statistic?

Score every folded positive control at its TRUE key (glyph -> class map, best of the 4! x 2! labelings onto the
attacker's folded model) and compare with tau from r3_attack_c.json (nulls, found keys, same model).
Decision rule (set before running): true-key score > tau -> the search failed, more effort could give power;
true-key score <= tau -> even a perfect search cannot separate this cipher from the no-message habits with this
statistic, so the folded edge class cannot be decided this way.
"""
import itertools
import json
from pathlib import Path

import numpy as np

import investigation.r3_attack_lib as A
import investigation.r3_attack_run as R
from investigation.common import save


def true_score(tok, cls, m):
    s_, lo, hi, K = A.edge_stream(tok)
    ga = {}; gz = {}
    for w, c in zip(tok, cls):
        if c >= 0:
            ga[A.units(w)[0]] = c // 2; gz[A.units(w)[-1]] = c % 2
    Au = sorted({A.units(w)[0] for w in tok}); Zu = sorted({A.units(w)[-1] for w in tok})
    best = -9e9
    for p4 in itertools.permutations(range(4)):
        for p2 in ((0, 1), (1, 0)):
            fix = np.r_[[p4[ga.get(u, 0)] for u in Au], [4 + p2[gz.get(u, 0)] for u in Zu]].astype(np.int32)
            s, _ = A.solve(s_, m, fix, fix, sweeps=1, restarts=1)
            best = max(best, s)
    return best


if __name__ == "__main__":
    res = json.loads((Path(__file__).parent / "results" / "r3_attack_c.json").read_text()); out = {}
    for fr in ("B", "A"):
        st = R.load(fr)
        for N in R.SIZES[fr]:
            v = res[f"{fr}|{N}"]
            for name, tok, tr, o in R.texts(fr, N, st):
                if not name.startswith("pos|fold"):
                    continue
                l = name.split("|")[2]; cls = [c if t >= 0 else -1 for c, t in zip(o["truth_cls"][:N], tr)]
                ts = true_score(tok, cls, A.lm(l, folded=True))
                nl = [v["scores"][k][l] for k in v["scores"] if k in R.NULLS]
                out[f"{fr}|{N}|{name}"] = dict(true_key=round(ts, 4), found=v["scores"][name][l], tau=v["tau"][l], null_max=max(nl), null_min=min(nl),
                                              verdict="search failure" if ts > v["tau"][l] else "blind statistic")
                print(fr, N, name, out[f"{fr}|{N}|{name}"], flush=True)
    save("r3_attack_oracle", out)
