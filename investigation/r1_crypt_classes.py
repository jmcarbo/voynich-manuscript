"""Three necessary consequences that do not need word order, one per cipher class.

1 One sign per letter (simple or homophonic substitution, with or without true spaces).
  The next-sign uncertainty h2 = H(sign | previous sign) inside words cannot fall
  below the plaintext's: a one-to-one key leaves h2 unchanged and homophones raise it.
  Predicts h2 at least as large as in the least uncertain language. N under a one
  sign per letter script predicts the same. S, T, G, verbose ciphers: no constraint.
2 Spaces inserted at random into a continuous one-sign cipher stream. Signs then
  depend on each other across a space exactly as they do inside a token. Measured by
  I(second-last or last sign ; next sign) with a shuffle-bias correction. Predicts
  across/inside = 1. Real word boundaries predict less than 1.
3 Letters of each word put in alphabetical order (the transposition of Hauer and
  Kondrak 2016). A sorted word can never contain the same sign twice with another
  sign between. Predicts 0 percent of tokens with such a separated repeat.
  Random transposition predicts no fixed order of signs at all.

Run on both transcriptions with three definitions of a sign (EVA benches joined; also
i-runs and e-runs joined; plain EVA), on 23 readable texts and on ciphers made here.
Usage: python -m investigation.r1_crypt_classes
"""

from collections import Counter

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import natural, natural_names, save, words

import re

UNITS = {"bench": re.compile("c[tkpf]h|[cs]h|."), "runs": re.compile("c[tkpf]h|[cs]h|i+[nrlm]?|e+|."),
         "eva": re.compile(".")}


def entropy(c):
    p = np.array(list(c.values()), float)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def h2(tokens):
    pair = Counter(p for g in tokens for p in zip(g, g[1:]))
    first = Counter()
    for (a, _), n in pair.items():
        first[a] += n
    return entropy(pair) - entropy(first)


def mi(a, b, rng):
    """Plug-in mutual information minus its mean after shuffling b."""
    ia, ib = lib.groups(a), lib.groups(b)

    def raw(y):
        t = np.zeros((ia.max() + 1, ib.max() + 1))
        np.add.at(t, (ia, y), 1)
        p = t / t.sum()
        e = p.sum(1, keepdims=True) * p.sum(0)
        k = p > 0
        return (p[k] * np.log2(p[k] / e[k])).sum()
    return float(raw(ib) - np.mean([raw(rng.permutation(ib)) for _ in range(5)]))


def across(lines, unit, rng):
    """Bits the previous sign / the one before it give about the next, inside and across."""
    inside, over = [], []
    for x in lines:
        if not x.clean:
            continue
        g = [unit.findall(w) for w in x.words]
        for w in g:
            inside += [(w[i - 2], w[i - 1], w[i]) for i in range(2, len(w))]
        over += [(u[-2], u[-1], v[0]) for u, v in zip(g, g[1:]) if len(u) > 1]
    out = {}
    for name, t in (("inside", inside), ("across", over)):
        pick = rng.permutation(len(t))[:12000]
        a, b, c = zip(*[t[i] for i in pick])
        out[f"{name}_touching"], out[f"{name}_one_apart"] = mi(b, c, rng), mi(a, c, rng)
    return out


def separated_repeat(tokens):
    def bad(g):
        r = [x for i, x in enumerate(g) if not i or g[i - 1] != x]
        return len(set(r)) < len(r)
    long = [g for g in tokens if len(g) >= 3]
    return sum(map(bad, long)) / len(long)


def respaced(lines, seed):
    """Drop the spaces, cut each line again at random using its own token lengths."""
    rng, out = np.random.default_rng(seed), []
    for x in lines:
        s, cut, i = "".join(x.words), [], 0
        for n in rng.permutation([len(w) for w in x.words]):
            cut.append(s[i:i + n])
            i += n
        out.append(lib.Line(x.page, x.para, cut, x.start, x.end, x.meta, x.clean))
    return out


def row(lines, unit):
    rng = np.random.default_rng(0)
    t = [unit.findall(w) for w in words(lines)]
    return {"h2": h2(t), "signs": len(Counter(s for g in t for s in g)), "separated_repeat": separated_repeat(t),
            **across(lines, unit, rng)}


if __name__ == "__main__":
    result = {}
    for ed in ("ZL", "IT"):
        for u in UNITS:
            result[f"{ed}|{u}"] = row(lib.corpus(ed), UNITS[u])
    for part in lib.SUBSETS:
        result[f"ZL/{part}|bench"] = row(lib.corpus(f"ZL/{part}"), UNITS["bench"])
    for n in natural_names():
        result[n] = row(natural(n), UNITS["eva"])
    for n in ("la_pliny", "it_dante", "de_luther_nt", "he_nt"):
        result[f"respaced:{n}"] = row(respaced(natural(n), 1), UNITS["eva"])
        result[f"homophonic:{n}"] = row(lib.corpus(f"homophonic:{n}"), UNITS["eva"])
        result[f"homophonic2:{n}"] = row(lib.corpus(f"homophonic2:{n}"), UNITS["eva"])
        result[f"anagram:{n}"] = row(lib.corpus(f"anagram:{n}"), UNITS["eva"])
    for n in ("naibbe_pliny", "timm1", "v12"):
        result[n] = row(lib.corpus(n), UNITS["bench"])
    save("r1_crypt_classes", result)
    for k, r in result.items():
        print(f"{k:28s} h2 {r['h2']:.2f} signs {r['signs']:3d} sep.repeat {r['separated_repeat']:.3f}  touching in/across {r['inside_touching']:.2f}/{r['across_touching']:.3f}  one apart {r['inside_one_apart']:.2f}/{r['across_one_apart']:.3f}")
