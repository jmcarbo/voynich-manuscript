"""Round 3 adjudicator: is attack (a)'s statistic J = H(class) - H(class difference) blind to the contest's E cipher
(glyph sums mod 100, each letter owning several of the 100 differences), the cipher contest3-2 says survives?

attack-1 excludes the NON-homophonic differential cipher at moduli 21-26. E uses modulus 100 and homophonic differences,
so its difference stream is flattened by design. Oracle test (best case for the attacker): the TRUE mod-100 class table
is applied to (i) E texts at the manuscript-fitted E habits, (ii) no-message texts at the fitted no-message habits,
(iii) the manuscript itself, and to Dh@1.0 texts with their own table as a reference. If J(E, true key) sits in the range
of (ii) and (iii), attack (a) cannot exclude E even with the key in hand.
Also: share of true E letters recoverable from the difference alone (by construction 1.0) and entropy of differences.
Run: python -m investigation.r3_review_adjudicator_ejblind
"""
import json

import numpy as np

from investigation import r3_contest_lib as X
from investigation.r1_prod_edges import segments
from investigation.common import save


def H(c, n):
    p = np.bincount(c, minlength=n) / len(c); p = p[p > 0]; return float(-(p * np.log2(p)).sum())


def J(w, table, n):
    c = table[w]; d = (c[1:] - c[:-1]) % n
    return round(H(c, n) - H(d, n), 4), round(H(c, n), 3), round(H(d, n), 3)


if __name__ == "__main__":
    C = X.Corpus(segments("ZL"), "B", fit=0)
    M = json.loads((X.OUT / "ms_ZL0.json").read_text())["cells"]
    out = {}
    rng = np.random.default_rng(4)
    for cell, reps in (("Eh@1.0", 4), ("Dh@1.0", 2)):
        th = np.array(M[cell]["theta"])
        rows = []
        for r in range(reps):
            made = C.make(th, X.CELL[cell], int(rng.integers(1 << 40)), X.UNSEEN[r % 3], full=True)
            w, car, sym, S, ext, diff = made
            V = len(C.types); table = ext[:V]; n = 100 if cell.startswith("E") else S
            acc = X.decode(C, made)
            nul = [J(C.make(np.array(M["none"]["theta"]), X.CELL["none"], int(rng.integers(1 << 40))), table, n)[0] for _ in range(3)]
            rows.append(dict(J_true_key=J(w, table, n), decode_acc=round(acc, 3), J_same_key_on_no_message=nul,
                             J_same_key_on_manuscript=J(C.ids, table, n)[0], tokens=int(len(w))))
            print(cell, rows[-1], flush=True)
        out[cell] = rows
    save("r3_review_adjudicator_ejblind", out)
