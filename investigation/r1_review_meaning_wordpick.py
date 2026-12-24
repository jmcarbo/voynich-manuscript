"""Advocate-for-meaning check 2: a 'word-pick' edge cipher written in the manuscript's own words.

Construction (carries a real plaintext, one fixed key, hand-operable with a word list):
plaintext letters (spaces dropped) are cut into pairs (a, b). Letter a fixes the FIRST glyph of
the token (17 commonest manuscript initials, letters assigned by frequency rank, rare letters
folded together); letter b fixes the LAST glyph (the manuscript's 8 common finals y n l r o m s d,
letters folded by rank, so b is partly ambiguous, as in an abjad). The writer then writes any
manuscript word type with that first and last glyph, chosen with the manuscript's frequencies.
E3  : one fixed choice table for the whole book.
E3s : the writer's choice among words of a class is re-drawn on every folded sheet (habit drift;
      the drift carries no message, the classes still do).

Scored on the panel's anti-meaning statistics, with ZL and the Naibbe cipher alongside:
 bits    plaintext information kept per token (H(pair) - H(pair | classes)), out of H(pair)
 dep     crypt1: within-hand canonical dependence, raw and over one line shuffle, edges 0/1/2
 h2      crypt4: next-glyph entropy, bench units
 order   ling-1/2: coll_J2 and dgain2, pooled Currier B
 rep1    ling-3: identical neighbours / page bag, frames S, H, B
 phi     prior-3: page unevenness of top-15 and ranks 40-150 tokens, gap = log2(mid/top)
 R2      seman-1: words used twice on one Herbal A page / chance
 like1   prod-6: neighbours within one edit over same-page pairs (points)
Run: python -m investigation.r1_review_meaning_wordpick
"""
import random
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import Line, natural_text, save, voynich, words, wrap
from investigation.r1_crypt_within_hand import BLOCK
from investigation.r1_ling_order import heldout, prepare, residual
from investigation.r1_ling_tokens import FRAMES, block_perm, codes
from investigation.r1_prior_topics import STRATA, profile
from investigation.r1_prod_breaks import memory
from investigation.r1_prod_edges import as_segments
from investigation.r1_review_meaning_edgecipher import h2
from investigation.r1_seman_pagejump import pages
from investigation.r1_seman_rarepairs import R

U = re.compile(r"c[tkpf]h|[cs]h|.")


def book():
    ws = words(voynich("ZL"))
    g = [U.findall(w) for w in ws]
    first = [k for k, _ in Counter(x[0] for x in g if len(x) >= 2).most_common(17)]
    last = [k for k, _ in Counter(x[-1] for x in g if len(x) >= 2).most_common(8)]
    cls = defaultdict(Counter)
    for w, x in zip(ws, g):
        if len(x) >= 2 and x[0] in first and x[-1] in last:
            cls[x[0], x[-1]][w] += 1
    return first, last, cls


def classes(text, limit=36000):
    letters = lib.latin_letters(text)[: 2 * limit + 2]
    first, last, cls = book()
    rank = [x for x, _ in Counter(letters).most_common()]
    A = {x: first[i % len(first)] for i, x in enumerate(rank)}
    Z = {x: last[i % len(last)] for i, x in enumerate(rank)}
    pairs = [(letters[i], letters[i + 1]) for i in range(0, len(letters) - 1, 2)][:limit]
    H = lambda c: (lambda p: float(-(p * np.log2(p)).sum()))(np.array(list(c.values()), float) / sum(c.values()))
    joint = Counter((p, (A[p[0]], Z[p[1]])) for p in pairs)
    bits = (H(Counter(pairs)), H(Counter(pairs)) - (H(joint) - H(Counter(k for _, k in joint.elements()))))
    seq = [(A[a], Z[b]) for a, b in pairs]
    seq = [k if k in cls else (A[a], "y") for k, (a, b) in zip(seq, pairs)]
    return seq, cls, bits


def wordpick(text, drift, seed=1):
    rng = random.Random(seed)
    seq, cls, bits = classes(text)
    pick = lambda k, table: rng.choices(list(table[k]), list(table[k].values()))[0]
    toks = [pick(k, cls) for k in seq]
    lines = lib.mask_like(wrap(toks))
    if drift:  # re-choose words inside each class with sheet-specific weights
        j, sheet_tables = 0, {}
        out = []
        nrng = np.random.default_rng(seed)
        for x in lines:
            sh = (x.meta.get("Q"), x.meta.get("B"))
            if sh not in sheet_tables:
                sheet_tables[sh] = {k: Counter(dict(zip(c, nrng.dirichlet(0.5 * np.array(list(c.values()), float) ** 0.5 + 0.05))))
                                    for k, c in cls.items()}
            ws = []
            for _ in x.words:
                ws.append(pick(seq[j], sheet_tables[sh])); j += 1
            out.append(Line(x.page, x.para, ws, x.start, x.end, x.meta, x.clean))
        lines = out
    return lines, bits


def sub(lines, where):
    return [x for x in lines if all(x.meta.get(k) == v for k, v in where.items())]


def dep(lines, rng):
    out, w = {}, []
    for b, where in BLOCK.items():
        ls = sub(lines, where); d = lib.Design(ls)
        st = lambda q: np.array([lib.dependence(d, lib.pairs(q), e, folds=5) for e in (0, 1, 2)])
        raw = st(ls); out[b] = (raw, raw - st(lib.shuffle_lines(ls, rng))); w.append(len(lib.pairs(ls)))
    w = np.array(w, float) / sum(w)
    return [sum(a * v[k] for a, v in zip(w, out.values())).round(3).tolist() for k in (0, 1)]


def order(lines, rng):
    types, t, line, page, clean, pos = d = prepare(lines, True)
    r, near, i = residual(*d, rng, B=20)
    h = heldout(types, t, page, near, i, rng)
    g0 = codes(page, pos)
    base = [heldout(types, t[block_perm(g0, rng)], page, near, i, rng) for _ in range(2)]
    return round(r["coll_J2"], 3), round(r["z_coll_J2"], 1), round(h["gain2"] - float(np.mean([b["gain2"] for b in base])), 3)


def rep1(lines):
    lines = [x for x in lines if x.words]
    ws = [w for x in lines for w in x.words]
    types, t = np.unique(ws, return_inverse=True)
    lens = np.array([len(x.words) for x in lines]); line = np.repeat(np.arange(len(lines)), lens)
    pg = {p: i for i, p in enumerate(dict.fromkeys(x.page for x in lines))}
    page = np.repeat([pg[x.page] for x in lines], lens); clean = np.repeat([x.clean for x in lines], lens)
    M = np.zeros((len(types), len(pg))); np.add.at(M, (t, page), 1); n = M.sum(0)
    same = (M * (M - 1)).sum(0) / np.maximum(n * (n - 1), 1)
    i = np.arange(len(t) - 1); i = i[(line[i] == line[i + 1]) & clean[i]]
    return round(float((t[i] == t[i + 1]).sum() / same[page[i]].sum()), 2)


def score(name, lines, rng, do_dep=True):
    r = {"h2": h2(lines), "types": len(set(words(lines)))}
    if do_dep:
        r["dep_raw"], r["dep_excess_line"] = dep(lines, rng)
    r["order_BB"] = order(sub(lines, FRAMES["BB"]), rng)
    r["rep1_SHB"] = [rep1(sub(lines, FRAMES[f])) for f in "SHB"]
    r["phi"] = {}
    for k, where in STRATA.items():
        p = profile(sub(lines, where))
        r["phi"][k] = [round(p["top"], 3), round(p["mid"], 3), round(float(np.log2(max(p["mid"], 1e-3) / max(p["top"], 1e-3))), 2)]
    q = R(pages(sub(lines, dict(L="A", H="1", I="H"))), 100)
    r["R2_herbalA"] = [q["R2"], q["R2_ci"], q["Rnear"]]
    m = memory(as_segments(lines), 50)
    r["like1"] = [round(100 * m["inside_lag1"][0], 2), round(100 * m["same_page"], 2)]
    print(name, r, flush=True)
    return r


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    res = {}
    res["ZL"] = score("ZL", voynich("ZL"), rng, do_dep=False)
    res["naibbe:la_pliny"] = score("naibbe:la_pliny", lib.mask_like(lib.corpus("naibbe:la_pliny")), rng, do_dep=False)
    for src in ("la_pliny", "it_dante"):
        for drift in (False, True):
            lines, bits = wordpick(natural_text(src), drift)
            name = f"E3{'s' if drift else ''}:{src}"
            print(name, "bits per token: H(pair) %.2f, kept %.2f" % bits)
            res[name] = score(name, lines, rng) | {"bits": [round(b, 2) for b in bits], "sample": words(lines)[200:212]}
    save("r1_review_meaning_wordpick", res)
