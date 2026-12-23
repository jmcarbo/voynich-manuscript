"""Advocate-for-meaning check 4: can ONE message-carrying construction hit all the anti-meaning
statistics at once, including neighbour likeness (prod-6), which the plain word-pick cipher missed?

E3si(q): the word-pick edge cipher of r1_review_meaning_wordpick (letter pair -> first and last
glyph class; message kept in the classes), with sheet-specific word choice (habit drift), and with
INERTIA: with probability q the writer picks, among the 40 commonest words of the required class,
the one closest in spelling to the word just written. Drift and inertia touch only the free choice
inside a class, so the plaintext information per token is unchanged (about 6.5 of 7.4 bits).
Run: python -m investigation.r1_review_meaning_inertia
"""
import random

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import Line, natural_text, save, voynich, words, wrap
from investigation.r1_ling_tokens import lev
from investigation.r1_review_meaning_likeness import likeness
from investigation.r1_review_meaning_wordpick import classes, score


def inertia(text, q, seed=1):
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    seq, cls, bits = classes(text)
    top = {k: c.most_common(40) for k, c in cls.items()}
    toks = [rng.choices(*zip(*top[k]))[0] for k in seq]
    lines = lib.mask_like(wrap(toks))
    tables, out, j, prev = {}, [], 0, ""
    for x in lines:
        sh = (x.meta.get("Q"), x.meta.get("B"))
        if sh not in tables:
            tables[sh] = {}
            for k, v in top.items():
                ws_, cs_ = zip(*v)
                tables[sh][k] = (list(ws_), nrng.dirichlet(0.5 * np.sqrt(np.array(cs_, float)) + 0.05))
        ws = []
        for _ in x.words:
            cand, wt = tables[sh][seq[j]]
            if prev and rng.random() < q:
                d = [lev(prev, c) for c in cand]
                best = min(d)
                pool = [(c, p) for c, p, e in zip(cand, wt, d) if e == best]
                w = rng.choices(*zip(*pool))[0]
            else:
                w = rng.choices(cand, wt)[0]
            ws.append(w); prev = w; j += 1
        out.append(Line(x.page, x.para, ws, x.start, x.end, x.meta, x.clean))
    return out, bits


if __name__ == "__main__":
    rng = np.random.default_rng(9)
    res = {}
    for src in ("it_dante", "la_pliny"):
        for q in (0.3, 0.6):
            lines, bits = inertia(natural_text(src), q)
            name = f"E3si{q}:{src}"
            r = score(name, lines, rng)
            r["likeness_lenmatched"] = likeness(lines, B=100)
            r["bits"] = [round(b, 2) for b in bits]
            r["sample"] = words(lines)[300:316]
            print(name, "likeness", r["likeness_lenmatched"], "bits", r["bits"], r["sample"], flush=True)
            res[name] = r
    save("r1_review_meaning_inertia", res)
