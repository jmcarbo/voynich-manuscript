"""The dependence test of r1_crypt_dependence repeated inside one hand and Currier variety.

Why: a Naibbe text whose key changes four times (control rekey7000) scores as low as
the whole manuscript, so pooling varieties that may use different keys is unfair to
the cipher. One hand writing one variety should use one key. Three independent blocks:
A hand 1, B hand 2, B hand 3. Controls are cut to the very same clean lines, so sample
size and layout agree. Five folds of pages, to learn from 80 percent of the data.

Predictions at edge 1 (touching signs, page and place in line removed)
  one-key token ciphers of language (N, C, K)   > 0 in every block
  boundary habit, S without reuse of last token, T  about 0
The fraction of meaningless tokens a Naibbe-like cipher would need is read off the
nulls controls. Mean over blocks is weighted by the number of pairs.
Usage: python -m investigation.r1_crypt_within_hand [corpus ...]   (appends)
"""

import json
import sys
from pathlib import Path

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import save, voynich

BLOCK = {"A1": dict(L="A", H="1"), "B2": dict(L="B", H="2"), "B3": dict(L="B", H="3")}
OUT = Path(__file__).parent / "results" / "r1_crypt_within_hand.json"


def block(name, where):
    frame = voynich("IT" if name == "IT" else "ZL")
    keep = [all(x.meta.get(k) == v for k, v in where.items()) for x in frame]
    if name in ("ZL", "IT"):
        lines = frame
    elif name == "ZLjoined":
        return [x for x in lib.corpus(name) if all(x.meta.get(k) == v for k, v in where.items())]
    else:
        lines = lib.corpus(name)
        if not name.startswith("timm"):
            lines = lib.mask_like(lines)
        else:  # own pages: same number of lines, same share masked
            lines = [lib.Line(x.page, x.para, x.words, x.start, x.end, {}, f.clean) for x, f in zip(lines, frame)]
    return [x for x, k in zip(lines, keep) if k]


if __name__ == "__main__":
    table = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in sys.argv[1:]:
        rows = {}
        for b, where in BLOCK.items():
            lines = block(name, where)
            ps = lib.pairs(lines)
            if len(ps) < 800:
                continue
            d = lib.Design(lines)
            rows[b] = {"pairs": len(ps), **{f"edge{e}": lib.dependence(d, ps, e, folds=5, boot=200) for e in (0, 1, 2)}}
            rows[b]["lag2_edge1"] = lib.dependence(d, lib.pairs(lines, 2), 1, folds=5, boot=200)
        n = np.array([r["pairs"] for r in rows.values()], float)
        w = n / n.sum()
        rows["mean"] = {k: [float(sum(a * r[k][0] for a, r in zip(w, rows.values()))),
                            float(np.sqrt(sum((a * r[k][1])**2 for a, r in zip(w, rows.values()))))]
                        for k in ("edge0", "edge1", "edge2", "lag2_edge1")}
        table[name] = rows
        save("r1_crypt_within_hand", table)
        show = lambda r: " ".join(f"{r[k][0]:5.2f}({r[k][1]:.2f})" for k in ("edge0", "edge1", "edge2", "lag2_edge1"))
        print(f"{name:26s}", " | ".join(f"{b} n={r.get('pairs', int(n.sum()))} {show(r)}" for b, r in rows.items()), flush=True)
