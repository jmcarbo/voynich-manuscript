"""Excess of the within-hand dependence over shuffles that keep lines or pages intact.

The statistic of r1_crypt_within_hand has a positive floor when tokens of one line or
one page resemble each other (topic, scribal drift, self-citation), because such
clustering also makes neighbours alike. Here the same statistic is computed on
  line   interior tokens of every clean line permuted (first and last stay)
  page   interior tokens permuted among all clean lines of the same page, each
         token keeping its place-in-line class (2nd, 3rd ... from the start)
six times each, and the observed value is reported as excess over the shuffle mean,
with z = excess / sd of the shuffles. Blocks A hand 1, B hand 2, B hand 3; five folds.

Predictions for the excess at edge 2 (beyond the two signs on each side of a space)
  N, C (Naibbe), K with manuscript-like word repetition: clearly > 0 in every block
  S, T, G and a pure boundary habit: about 0
Usage: python -m investigation.r1_crypt_calibrate corpus [...]   (appends)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import Line, save
from investigation.r1_crypt_within_hand import BLOCK, block

OUT = Path(__file__).parent / "results" / "r1_crypt_calibrate.json"


def page_shuffle(lines, rng):
    slots = defaultdict(list)
    out = [list(x.words) for x in lines]
    for i, x in enumerate(lines):
        if x.clean:
            for j in range(1, len(x.words) - 1):
                slots[x.page, min(j, 4)].append((i, j))
    for s in slots.values():
        new = [out[i][j] for i, j in s]
        for (i, j), k in zip(s, rng.permutation(len(s))):
            out[i][j] = new[k]
    return [Line(x.page, x.para, w, x.start, x.end, x.meta, x.clean) for x, w in zip(lines, out)]


def run(name, reps=6):
    rng, rows = np.random.default_rng(11), {}
    for b, where in BLOCK.items():
        lines = block(name, where)
        d = lib.Design(lines)
        stat = lambda ls: [lib.dependence(d, lib.pairs(ls), e, folds=5) for e in (0, 1, 2)]
        seen = np.array(stat(lines))
        r = {"pairs": len(lib.pairs(lines)), "observed": seen.tolist()}
        for tag, f in (("line", lib.shuffle_lines), ("page", page_shuffle)):
            null = np.array([stat(f(lines, rng)) for _ in range(reps)])
            r[f"excess_{tag}"] = (seen - null.mean(0)).tolist()
            r[f"sd_{tag}"] = null.std(0, ddof=1).tolist()
        rows[b] = r
    n = np.array([r["pairs"] for r in rows.values()], float)
    w = n / n.sum()
    for tag in ("line", "page"):
        rows[f"mean_{tag}"] = [float(x) for x in sum(a * np.array(r[f"excess_{tag}"]) for a, r in zip(w, rows.values()) if isinstance(r, dict))]
        rows[f"sd_{tag}"] = [float(x) for x in np.sqrt(sum((a * np.array(r[f"sd_{tag}"]))**2 for a, r in zip(w, list(rows.values())[:3])))]
    return rows


if __name__ == "__main__":
    table = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in sys.argv[1:]:
        table[name] = r = run(name)
        save("r1_crypt_calibrate", table)
        f = lambda v: " ".join(f"{x:5.2f}" for x in v)
        print(f"{name:22s} excess over line shuffle e0,e1,e2 {f(r['mean_line'])} (sd {f(r['sd_line'])}) | over page shuffle {f(r['mean_page'])} (sd {f(r['sd_page'])}) | blocks e2 line "
              + " ".join(f"{b}:{r[b]['excess_line'][2]:.2f}" for b in BLOCK), flush=True)
