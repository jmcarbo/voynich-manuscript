"""Review (statistics), attack (a): is the power real for the ciphers the joined contest leaves standing?

r3_attack's positives were written with round 2's writer and round 2's no-message habits. The contest's survivors are other
texts: D and E of r3_contest_lib, written at the parameters fitted to the manuscript (Rule 2, line edges, patient writer).
 D      Dh@1.0 as fitted, class = glyph sum mod n (n letters)                      -> attack with the true n
 Dalt   the same, but the scribe counts e-runs, i-runs with n, and qo as single signs -> attack still assumes single glyphs
 E      Eh@1.0 as fitted, sums mod 100 with homophonic differences                 -> attack with moduli 21-26, plus J at the true key
 IT     nulls the author did not have: IT shuffled within lines (his shuffles were ZL only), same six moduli
Rule fixed before the run: detected if J > the author's tau (.0060 at 18,900 tokens, .0280 at 7,000).
Run: python -m investigation.r3_review_stats_attackpower D | Dalt | E | IT
"""
import json
import re
import sys
import time

import numpy as np

from investigation import r3_attack_lib as A
from investigation import r3_contest_lib as X
from investigation import r3_contest_run as R
from investigation.r3_attack_run import MODULI, load

TAU = {18900: .0060, 7000: .0280}


def J(c, n):
    h = lambda x: float(A.H(np.bincount(x, minlength=n)[None])[0]); return h(c) - h((c[1:] - c[:-1]) % n)


if __name__ == "__main__":
    m = sys.argv[1]; t0 = time.time()
    if m == "IT":
        st = load("B")["ms_IT"]["tokens"]; from investigation.common import voynich; from investigation.r3_attack_run import clean, WHERE
        lines = [clean(x.words) for x in voynich("IT", **WHERE["B"])]
        for s in range(1, 4):
            rng = np.random.default_rng(900 + s); t = [w for l in lines for w in (l[i] for i in rng.permutation(len(l)))][:18900]
            js = {n: round(A.dsum_beam(t, n)["J"], 4) for n in MODULI}; print("IT shuffled within lines", s, "max J", max(js.values()), js, f"{time.time()-t0:.0f}s", flush=True)
        sys.exit()
    C = R.corpus(); M = json.loads((X.OUT / f"ms_{R.tag}.json").read_text())["cells"]
    if m == "Dalt":
        X.LB.U = re.compile(r"c[tkpf]h|[cs]h|e+|i+n?|qo|.")
    kind = "Eh@1.0" if m == "E" else "Dh@1.0"; th = np.array(M[kind]["theta"])
    for i, src in enumerate(X.UNSEEN[:3 if m != "E" else 2]):
        w, car, sym, S, ext, diff = made = C.make(th, X.CELL[kind], 4000 + i, src, full=True); t = [C.types[x] for x in w]; c = ext[:len(C.types)][w].astype(np.int64)
        n = 100 if m == "E" else diff; print(m, src, "n", n, "tokens", len(t), "reader decodes", round(X.decode(C, made), 3), "J true key", round(J(c[:18900], n), 4), "at 7000", round(J(c[:7000], n), 4), flush=True)
        for N in (18900, 7000) if m != "E" else (18900,):
            js = {k: round(A.dsum_beam(t[:N], k)["J"], 4) for k in ((n,) if m != "E" else MODULI)}
            print("   N", N, "J found", js, "tau", TAU[N], "DETECTED" if max(js.values()) > TAU[N] else "missed", f"{time.time()-t0:.0f}s", flush=True)
