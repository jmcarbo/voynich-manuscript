"""Is a message hidden in ONE feature of each token (steganography, acrostic, tag letters)?

If only one feature of a token carries the message (its first sign, its gallows, its
length ...) and the rest is filler, the sequence of that feature over the tokens is a
substitution-enciphered text. Letters of a text depend on the letter two and three
places back, so the feature must show excess mutual information at lags 2 and 3 over
random orders of the same line. Lag 1 is reported but does not discriminate, because
a writing habit at the space also creates it.

Predictions, bits per token above within-line shuffles, given place in line
  acrostic (message in the first sign)  > 0 at lags 1, 2 for that feature
  N, C with real tokens                 > 0 at lag 1, usually at lag 2
  S, T, G, boundary habit               0 at lags 2 and 3 (S may add clustering)
Interior tokens of clean lines only. Tests: 8 features x 3 lags per corpus.
Second part: how much of all order information is the choice of an initial q?

Usage: python -m investigation.r1_crypt_carriers
"""

import sys

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import Line, natural, save
from investigation.r1_crypt_dependence import load

G = lib.glyphs
CARRIER = {
    "first": lambda w: G(w)[0], "second": lambda w: G(w)[1:2], "last": lambda w: G(w)[-1],
    "second_last": lambda w: G(w)[-2:-1], "middle": lambda w: G(w)[len(G(w)) // 2],
    "length": lambda w: min(len(G(w)), 8), "gallows": lambda w: tuple(x for x in G(w) if set(x) & set("tkpf"))[:1],
    "e_and_i_runs": lambda w: (min(w.count("e"), 3), min(w.count("i"), 3)),
}


def table(lines, f):
    """Interior feature codes, one row per clean line, -1 padded. Rare values pooled."""
    rows = [[f(w) for w in x.words[1:-1]] for x in lines if x.clean and len(x.words) > 4]
    from collections import Counter
    n = Counter(v for r in rows for v in r)
    keep = {v: i + 1 for i, (v, _) in enumerate(n.most_common(20))}
    out = np.full((len(rows), 14), -1)
    for i, r in enumerate(rows):
        r = r[:14]
        out[i, : len(r)] = [keep.get(v, 0) for v in r]
    return out


def mi(t, lag):
    a, b = t[:, :-lag], t[:, lag:]
    k = (a >= 0) & (b >= 0)
    c = np.zeros((21, 21))
    np.add.at(c, (a[k], b[k]), 1)
    p = c / c.sum()
    e = p.sum(1, keepdims=True) * p.sum(0)
    return float((p[p > 0] * np.log2(p[p > 0] / e[p > 0])).sum())


def shuffled(t, rng):
    """Permute each row's filled cells."""
    key = np.where(t >= 0, rng.random(t.shape), 2)
    return np.take_along_axis(t, key.argsort(1), 1)


def scan(lines, rng, reps=60):
    out = {}
    for name, f in CARRIER.items():
        t = table(lines, f)
        null = np.array([[mi(s, k) for k in (1, 2, 3)] for s in (shuffled(t, rng) for _ in range(reps))])
        for k in (1, 2, 3):
            x = mi(t, k)
            out[f"{name}_lag{k}"] = [x - null[:, k - 1].mean(), (x - null[:, k - 1].mean()) / null[:, k - 1].std()]
    return out


def without_q(lines):
    strip = lambda w: w[1:] if w[0] == "q" and len(w) > 1 else w
    return [Line(x.page, x.para, [strip(w) for w in x.words], x.start, x.end, x.meta, x.clean) for x in lines]


if __name__ == "__main__":
    rng, result = np.random.default_rng(5), {}
    for name in sys.argv[1:] or ["ZL", "IT", "ZL/B_stars_h3", "ZL/B_bath_h2", "ZL/A_herbal_h1", "acrostic:la_pliny",
                                 "acrostic:it_dante", "acrostic:la_pliny@ZL/B_stars_h3", "naibbe_pliny",
                                 "la_pliny", "it_dante", "timm1", "timm2", "v12"]:
        result[name] = r = scan(load(name), rng)
        print(f"{name:32s}", " ".join(f"{f[:6]}:" + "/".join(f"{1000 * r[f'{f}_lag{k}'][0]:.0f}({r[f'{f}_lag{k}'][1]:.0f})" for k in (1, 2, 3)) for f in CARRIER), flush=True)
    for name in ("ZL", "IT", "ZL/B_stars_h3", "IT/B_stars_h3", "naibbe_pliny", "timm1", "v12"):
        full = load(name)
        cut = without_q(full)
        r = {}
        for tag, ls in (("as_written", full), ("q_removed", cut)):
            d, p = lib.Design(ls), lib.pairs(ls)
            r[tag] = [lib.dependence(d, p, e, boot=200) for e in (0, 1)]
        result[f"q|{name}"] = r
        print(f"q test {name:16s}", {k: [f"{a:.2f}({b:.2f})" for a, b in v] for k, v in r.items()}, flush=True)
    save("r1_crypt_carriers", result)
