"""Advocate-for-meaning check: an 'edge-carrier' verbose cipher.

Claim under test (crypt1, crypt3, ling-1, ling-4): dependence between neighbouring tokens that is
confined to the glyphs touching at the space is the mark of a writing rule, not of a message passed
through whole tokens; such dependence is said to rule out language encoded token by token under one key.

Construction (one fixed key, no null TOKENS, carries the whole plaintext, hand-operable):
the plaintext letter stream (spaces dropped, as in Naibbe) is cut into PAIRS of letters.
Each pair (a, b) becomes one token  ONSET[a] + filler + CODA[b].
ONSET and CODA are the manuscript's own commonest word beginnings and endings, assigned to
letters by frequency rank; the filler (the null middle) is drawn at random from the manuscript's
own word middles. Variant E1 uses single glyph units at both edges; E2 uses the manuscript's
multi-glyph onsets (qo, ok, ch, ...) and codas (dy, aiin, ol, ...).
So neighbouring plaintext letters b_i, a_{i+1} meet exactly at the space: if the message is the
only source of dependence, the cipher shows coupling of the touching glyphs and little else.

Run: python -m investigation.r1_review_meaning_edgecipher [quick]
"""
import random
import re
import sys
from collections import Counter

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import Line, natural_text, save, voynich, words, wrap
from investigation.r1_crypt_within_hand import BLOCK

U = re.compile(r"c[tkpf]h|[cs]h|.")
ONSET = re.compile(r"^(qo|q|o|y|d|s|l|r|a)?(ckh|cth|cph|cfh|ch|sh|k|t|p|f)?")
CODA = re.compile(r"(dy|y|aiin|ain|iin|in|air|ar|or|al|ol|am|om|an|r|l|m|n|s|d|o|g)$")


def inventories(mode):
    ws = words(voynich("ZL"))
    on, co, mid = Counter(), Counter(), []
    for w in ws:
        g = U.findall(w)
        if len(g) < 2:
            continue
        if mode == "E1":
            p, s = g[0], g[-1]
            m = "".join(g[1:-1])
        else:
            p = ONSET.match(w).group(0)
            c = CODA.search(w)
            s = c.group(0) if c else ""
            if not p or not s or len(p) + len(s) > len(w):
                continue
            m = w[len(p):len(w) - len(s)]
        on[p] += 1; co[s] += 1; mid.append(m)
    return [k for k, _ in on.most_common()], [k for k, _ in co.most_common()], mid


def edge_cipher(text, mode, seed=1, limit=36000):
    rng = random.Random(seed)
    letters = lib.latin_letters(text)[: 2 * limit + 2]
    rank = [x for x, _ in Counter(letters).most_common()]
    on, co, mid = inventories(mode)
    A = {x: on[i % len(on)] for i, x in enumerate(rank)}
    Z = {x: co[i % len(co)] for i, x in enumerate(rank)}
    out = []
    for i in range(0, len(letters) - 1, 2):
        out.append(A[letters[i]] + rng.choice(mid) + Z[letters[i + 1]])
        if len(out) >= limit:
            break
    return out


def corpus(name):
    if name in ("ZL", "IT"):
        return voynich(name)
    mode, src = name.split(":")
    return lib.mask_like(wrap(edge_cipher(natural_text(src), mode)))


def within(name, shuffles=1):
    """Raw within-hand dependence at edges 0,1,2 and excess over line shuffles (crypt1's statistic)."""
    rng = np.random.default_rng(11)
    full, keepk = corpus(name), None
    frame = voynich("IT" if name == "IT" else "ZL")
    rows, w = {}, []
    for b, where in BLOCK.items():
        keep = [all(x.meta.get(k) == v for k, v in where.items()) for x in frame]
        lines = [x for x, k in zip(full, keep) if k]
        d = lib.Design(lines)
        stat = lambda ls: np.array([lib.dependence(d, lib.pairs(ls), e, folds=5) for e in (0, 1, 2)])
        raw = stat(lines)
        null = np.mean([stat(lib.shuffle_lines(lines, rng)) for _ in range(shuffles)], 0)
        rows[b] = {"pairs": len(lib.pairs(lines)), "raw": raw.round(3).tolist(), "excess_line": (raw - null).round(3).tolist()}
        w.append(len(lib.pairs(lines)))
    w = np.array(w, float) / sum(w)
    for k in ("raw", "excess_line"):
        rows["mean_" + k] = (sum(a * np.array(r[k]) for a, r in zip(w, rows.values()))).round(3).tolist()
    return rows


def h2(lines):
    t = [U.findall(x) for x in words(lines)]
    pair = Counter(p for g in t for p in zip(g, g[1:]))
    first = Counter()
    for (a, _), n in pair.items():
        first[a] += n
    H = lambda c: (lambda p: float(-(p * np.log2(p)).sum()))(np.array(list(c.values()), float) / sum(c.values()))
    return round(H(pair) - H(first), 3)


if __name__ == "__main__":
    names = ["ZL", "E1:la_pliny", "E2:la_pliny", "E2:it_dante"]
    if len(sys.argv) > 1 and sys.argv[1] != "quick":
        names = sys.argv[1:]
    res = {}
    for n in names:
        lines = corpus(n)
        ws = words(lines)
        r = {"h2_bench": h2(lines), "mean_len": round(float(np.mean([len(x) for x in ws])), 2),
             "types": len(set(ws)), "sample": ws[100:112]}
        r["within"] = within(n)
        res[n] = r
        print(n, {k: v for k, v in r.items() if k != "within"}, "| raw e0,e1,e2", r["within"]["mean_raw"],
              "| excess over line shuffle", r["within"]["mean_excess_line"],
              "| blocks raw", {b: r["within"][b]["raw"] for b in BLOCK}, flush=True)
    save("r1_review_meaning_edgecipher", res)
