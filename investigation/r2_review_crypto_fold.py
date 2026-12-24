"""Review, cryptologist lens: can the intended reader read edge-2's folded edge channel?

Edge-2's 3-bit frontier: plaintext letter pairs, first letter folded onto 4 first-glyph classes, second onto 2
last-glyph classes (1.5 bits per letter kept). If the edges are the whole message, the reader must restore
the letters from classes. Best case for the cipher: the reader has a character 6-gram model of the language
(trained on other text of the same author) and decodes by beam search. Folds: frequency-balanced
(as a camouflaging cipher would choose) and, for comparison, 8x4 and 4x4 classes, and 16x8 (unfolded-ish).
Letters only (a-z, no spaces), as in the ciphers tested; also with the word space kept as a letter.
"""
import json, math, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from investigation.common import natural_text

N = 6


def letters(src, keep_space):
    t = unicodedata.normalize("NFD", natural_text(src).lower())
    s = "".join(c if "a" <= c <= "z" else " " for c in t)
    s = " ".join(s.split())
    return s if keep_space else s.replace(" ", "")


def fold(text, k, rng):
    f = Counter(text); cls, mass = {}, np.zeros(k)
    for c, n in sorted(f.items(), key=lambda x: -x[1]):
        j = int(np.argmin(mass + 1e-9 * rng.random(k))); cls[c] = j; mass[j] += n
    return cls


class LM:
    def __init__(self, s):
        self.c = [defaultdict(Counter) for _ in range(N)]
        for i in range(len(s)):
            for n in range(N):
                if i - n >= 0:
                    self.c[n][s[i - n:i]][s[i]] += 1
        self.V = sorted(set(s))

    def lp(self, h, x):  # interpolated absolute discounting, recursive
        p = 1.0 / len(self.V)
        for n in range(0, N):
            if n > len(h):
                break
            ctx = h[len(h) - n:] if n else ""
            C = self.c[n].get(ctx)
            if not C:
                continue
            tot = sum(C.values()) if not hasattr(C, "_t") else C._t
            d = 0.75; p = (max(C[x] - d, 0) + d * len(C) * p) / tot
        return math.log(p)


def decode(lm, classes_seq, members, beam=48):
    B = [("", 0.0)]
    for cl in classes_seq:
        cand = []
        for h, s in B:
            hh = h[-(N - 1):]
            for x in members[cl]:
                cand.append((h + x, s + lm.lp(hh, x)))
        cand.sort(key=lambda z: -z[1]); B = cand[:beam]
    return B[0][0]


if __name__ == "__main__":
    rng = np.random.default_rng(3); res = {}
    for src in sys.argv[1:] or ("la_pliny", "it_dante"):
        for keep in (False, True):
            s = letters(src, keep); cut = int(len(s) * 0.85)
            lm = LM(s[:cut]); test = s[cut:cut + 2500]
            for k1, k2 in ((4, 2), (4, 4), (8, 4), (16, 8)):
                c1, c2 = fold(s, k1, rng), fold(s, k2, rng)
                seq = [("A", c1[ch]) if i % 2 == 0 else ("Z", c2[ch]) for i, ch in enumerate(test)]
                mem = defaultdict(list)
                for ch in set(s):
                    mem[("A", c1[ch])].append(ch); mem[("Z", c2[ch])].append(ch)
                out = decode(lm, seq, mem)
                acc = float(np.mean([a == b for a, b in zip(out, test)]))
                key = f"{src}|{'space' if keep else 'nospace'}|{k1}x{k2}"
                res[key] = dict(bits_per_token=round(math.log2(k1 * k2), 2), letter_acc=round(acc, 3), sample_true=test[200:260], sample_read=out[200:260])
                print(key, res[key]["bits_per_token"], res[key]["letter_acc"], "|", out[200:260], flush=True)
    (Path(__file__).parent / "results" / ("r2_review_crypto_fold_" + "_".join(sys.argv[1:] or ["all"]) + ".json")).write_text(json.dumps(res, indent=1))
