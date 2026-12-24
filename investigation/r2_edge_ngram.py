"""Does the stream of word edges F1 L1 F2 L2 ... (first glyph, last glyph of each token, line by line)
have structure beyond the first order? A message written in reading order predicts higher-order structure
in it; a boundary habit predicts structure at the touching pair only.

Model: interpolated Witten-Bell n-gram over the edge symbols (16 first glyphs + other, 8 last glyphs + other,
line-start marker), orders 1-5, trained on the tuning half of the sheets of ONE hand block and scored on the
held-out half (r2_edge_lib.sheet_half); blocks A1, B2, B3, weighted by tokens. Cross-entropy is given per
token (two symbols). gain(n) = H(n-1) - H(n).
Null: interior tokens shuffled within each line, train and test alike (each token keeps its own F and L,
lines keep their first and last token); 6 shuffles. excess(n) = gain(n) - mean null gain(n), mbit per token.
  order 2  touching rule (L -> next F); F -> own L survives the shuffle
  order 3  F1 and L1 of r2_edge_residual (already counted there: NOT a new effect)
  order 4-5 new: dependence reaching over a whole token or more
PREDICTIONS, before the run: readable texts (word edges) and un-transposed edge ciphers give
excess(4)+excess(5) clearly > 0; v12 (boundary rule only) gives about 0 at orders 3-5.
DECISION: the manuscript shows 'higher-order structure' if excess(4)+excess(5) on the held-out half exceeds
3 null sd AND exceeds the largest value among the message-free generators (v12, timm1); otherwise 'first
order only'. The swapped halves are reported as a check, not as replication.
Run: python -m investigation.r2_edge_ngram
"""
from collections import Counter, defaultdict

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation import r2_edge_lib as E
from investigation.common import natural_text, save, voynich
from investigation.r2_edge_frontier import cipher, taste
from investigation.r2_edge_residual import corpus

ORDER, BOS = 5, 99


def streams(t, order, rows):
    out = []
    for r in np.nonzero(rows)[0]:
        n = t.n[r]
        F, L = t.F[r, order[r, :n]], t.L[r, order[r, :n]]
        s = np.empty(2 * n, int)
        s[0::2], s[1::2] = F, 50 + L
        out.append(s.tolist())
    return out


def fit(lines):
    c = [defaultdict(Counter) for _ in range(ORDER)]
    for s in lines:
        s = [BOS] * (ORDER - 1) + s
        for i in range(ORDER - 1, len(s)):
            for k in range(ORDER):
                c[k][tuple(s[i - k:i])][s[i]] += 1
    return c


def xent(c, lines, V=28):
    """Bits per token at each order 1..ORDER."""
    tot, n = np.zeros(ORDER), 0
    for s in lines:
        s = [BOS] * (ORDER - 1) + s
        for i in range(ORDER - 1, len(s)):
            p = 1 / V
            for k in range(ORDER):
                h = c[k].get(tuple(s[i - k:i]))
                if h:
                    tot_h = sum(h.values())
                    p = (h[s[i]] + len(h) * p) / (tot_h + len(h))
                tot[k] -= np.log2(p)
            n += 1
    return 2 * tot / n


def shuffled(t, rng):
    o = t.order()
    for r in range(len(t.n)):
        n = t.n[r]
        if t.clean[r] and n > 3:
            o[r, 1:n - 1] = 1 + rng.permutation(n - 2)
    return o


def gains(t, order, train, test):
    h = xent(fit(streams(t, order, train)), streams(t, order, test))
    return 1000 * (h[:-1] - h[1:]), h


def analyse(t, rng, reps=6):
    half = E.sheet_half(t)
    out = {}
    for split, (a, b) in (("held", (0, 1)), ("swap", (1, 0))):
        exc, null_sd, H1, w = [], [], [], []
        for blk in E.BLOCK:
            rows = t.block == blk
            g, h = gains(t, t.order(), rows & (half == a), rows & (half == b))
            nul = np.array([gains(t, o, rows & (half == a), rows & (half == b))[0]
                            for o in (shuffled(t, rng) for _ in range(reps))])
            exc.append(g - nul.mean(0))
            null_sd.append(nul.std(0, ddof=1))
            H1.append(h[0])
            w.append(t.n[rows & (half == b)].sum())
        w = np.array(w, float) / sum(w)
        e = (w[:, None] * np.array(exc)).sum(0)
        sd = np.sqrt((w[:, None] ** 2 * np.array(null_sd) ** 2).sum(0))
        sd45 = float(np.sqrt((w ** 2 * np.array([(x[2] ** 2 + x[3] ** 2) for x in null_sd])).sum()))
        out[split] = {"excess_o2_o5": [round(float(x), 1) for x in e], "null_sd": [round(float(x), 1) for x in sd],
                      "o45": round(float(e[2] + e[3]), 1), "o45_sd": round(sd45, 1),
                      "H1_bits_per_token": round(float(np.dot(w, H1)), 3),
                      "blocks": {b: [round(float(x), 1) for x in v] for b, v in zip(E.BLOCK, exc)}}
    return out


def build(name, t0, G):
    if name.startswith("cipher:"):  # cipher:lang:kF:kL:beta:q:sheet:trans
        _, lang, kF, kL, beta, q, sh, tr = name.split(":")
        return cipher(t0, natural_text(lang), int(kF), int(kL), float(beta), float(q), sh == "1", tr == "1", G)[0]
    if name.startswith("words:"):  # plain readable text: its own word edges, poured into the frame
        return E.Text(lib.mask_like(lib.corpus(name[6:])))
    return E.Text(corpus(name))


NAMES = ["ZL", "IT", "v12", "v13", "timm1", "ZLnull", "words:la_pliny", "words:it_dante", "words:de_herbarium",
         "cipher:la_pliny:16:8:1:0:0:0",  # unfolded pair cipher (round 1's E3 edges): fails F1
         # fitted frontier points of r2_edge_fitted (single key, reading order; page transposition)
         "cipher:la_pliny:4:4:1.29:0:0:0", "cipher:it_dante:8:4:1.8:0:0:0", "cipher:de_herbarium:4:2:1.38:0:0:0",
         "cipher:la_pliny:8:8:1.52:0:0:1"]

if __name__ == "__main__":
    import sys
    t0 = E.Text(voynich("ZL"))
    G = taste(t0, E.sheet_half(t0) == 0)
    res = {}
    for name in sys.argv[1:] or NAMES:
        res[name] = analyse(build(name, t0, G), np.random.default_rng(4))
        r = res[name]
        print(f"{name:32s} held exc2-5 {r['held']['excess_o2_o5']} sd {r['held']['null_sd']} o45 {r['held']['o45']}({r['held']['o45_sd']})"
              f" | swap {r['swap']['excess_o2_o5']} o45 {r['swap']['o45']} | H1 {r['held']['H1_bits_per_token']}", flush=True)
    save("r2_edge_ngram", res)
