"""Reviewer check: which order is raised, q- then sh- (claim edge-1) or sh- then q- (claim transfer-2)?
Raw ordered counts of first glyphs of touching inner-line words, with two simple expectations:
(a) last-glyph rule: sum_z n(first=a,last=z) P(next first=b | z), per block; (b) the same per block and page."""
from collections import Counter
from investigation.r1_crypt_lib import glyphs as G
from investigation import r2_transfer_lib as L
for ed in ("ZL", "IT"):
    for clean in (True,):
        fr = L.frame(ed)
        tot = {}
        for b in L.BLOCK:
            P = [(G(u)[0], G(u)[-1], G(v)[0]) for c, x in fr if c == b and x.clean for u, v in zip(x.words, x.words[1:])]
            zf = Counter((z, f) for _, z, f in P); z_ = Counter(z for _, z, _ in P); az = Counter((a, z) for a, z, _ in P); obs = Counter((a, f) for a, _, f in P)
            row = {}
            for a, f in (("sh", "q"), ("q", "sh"), ("ch", "q"), ("q", "ch"), ("q", "q"), ("sh", "sh"), ("ch", "ch"), ("ch", "sh"), ("sh", "ch")):
                e = sum(n * zf[z, f] / z_[z] for (a2, z), n in az.items() if a2 == a)
                row[f"{a}>{f}"] = (obs[a, f], round(e, 1))
            print(ed, b, len(P), row)
