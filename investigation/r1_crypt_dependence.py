"""Does the token before tell us anything about the next token, once the glyphs that touch are known?

Necessary consequence tested. In any cipher that turns consecutive pieces of a
message into consecutive tokens with a fixed table, a token T can be read on its
own (T fixes its plaintext piece P), and the choice among alternatives is
independent from token to token. Then I(T;T') = I(P;P') exactly: homophones cannot
hide the dependence between neighbouring pieces of language, they only make it
harder to estimate. So a learned measure of dependence must be clearly positive.

Measure: held-out canonical correlation (r1_crypt_lib.dependence) between interior
neighbours, after removing page, place in line and
  edge 0  nothing more                     (all order information)
  edge 1  last glyph of w, first of w'     (beyond the touching glyphs)
  edge 2  last two of w, first two of w'
at lag 1 and, as a control for clustering of similar tokens in a line, lag 2.

Predictions
  N  natural language, also under simple, homophonic or in-word transposition
     ciphers: large at edge 0, still clearly positive at edges 1 and 2
  C  Naibbe: positive at every edge, because one letter occupies several glyphs
  K  code book: positive at every edge if words repeat often enough
  S  self-citation: copying is positional, so near 0, except where the program has
     an explicit follow rule or reuses the token it just wrote
  T  table or grille with independent draws: 0 at every edge
  G  human gibberish: unknown in advance, small positive from alternation habits
  Boundary habit only (pen or euphony): large at edge 0, 0 at edges 1 and 2

Usage: python -m investigation.r1_crypt_dependence [corpus ...]   (appends to the saved table)
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import natural_names, save

OUT = Path(__file__).parent / "results" / "r1_crypt_dependence.json"
VOYNICH_LIKE = ["ZL", "IT", "naibbe_pliny", "v12", "v13", "timm1", "timm2", "timm3", "timm4", "timm5", "timm6"]


def measure(lines, seed=0):
    rng, d = np.random.default_rng(seed), lib.Design(lines)
    n = Counter(w for x in lines for w in x.words)
    row = {"pairs": len(lib.pairs(lines)),  # share of tokens whose type is frequent: a proxy for power
           "share_types_20plus": sum(c for c in n.values() if c >= 20) / n.total()}
    for lag in (1, 2):
        ps = lib.pairs(lines, lag)
        for e in (0, 1, 2):
            row[f"lag{lag}_edge{e}"], row[f"lag{lag}_edge{e}_se"] = lib.dependence(d, ps, e, boot=200)
    row["null_line_shuffle_edge0"] = lib.dependence(d, lib.pairs(lib.shuffle_lines(lines, rng)), 0)
    for e in (1, 2):
        swapped, moved = lib.swap_same_edges(lines, rng, e)
        row[f"null_same_edges_edge{e}"], row[f"moved_edge{e}"] = lib.dependence(d, lib.pairs(swapped), e), moved
    return row


def load(name):
    if "@" in name:  # 'control@ZL/B_bath_h2': the control cut to the same lines
        name, part = name.split("@")
        frame = lib.corpus(part)
        keep = {(x.page, x.para, i) for i, x in enumerate(lib.voynich(part.split("/")[0]))
                if any(x is y for y in frame if y.page == x.page)}
        full = lib.mask_like(lib.corpus(name)) if not name.startswith("timm") else lib.corpus(name)
        if name.startswith("timm"):
            return full[: len(frame)]
        return [x for i, x in enumerate(full) if (x.page, x.para, i) in keep]
    own = name.startswith(("ZL", "IT")) or name == "gibberish" or (name.startswith("timm") and name != "timm")
    lines = lib.corpus(name)
    return lines if own else lib.mask_like(lines)


if __name__ == "__main__":
    names = sys.argv[1:] or VOYNICH_LIKE + natural_names()
    table = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in names:
        table[name] = r = measure(load(name))
        save("r1_crypt_dependence", table)
        print(f"{name:28s} n={r['pairs']:5d} lag1 " + " ".join(f"{r[f'lag1_edge{e}']:6.3f}({r[f'lag1_edge{e}_se']:.3f})" for e in (0, 1, 2))
              + " | lag2 " + " ".join(f"{r[f'lag2_edge{e}']:6.3f}" for e in (0, 1, 2))
              + f" | null {r['null_line_shuffle_edge0']:.3f} {r['null_same_edges_edge1']:.3f} {r['null_same_edges_edge2']:.3f} | common {r['share_types_20plus']:.2f}", flush=True)
