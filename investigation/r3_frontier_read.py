"""READABILITY of folded edge ciphers: share of plaintext words a reader who KNOWS THE KEY can restore from the class
stream alone, with NO word boundaries, using a strong letter model of the language trained on OTHER authors.

Stream: plaintext letters (r1 latin_letters per word: 23 letters), spaces dropped, cut into pairs in reading order;
the first letter of a pair is reduced to one of kF classes and the second to one of kL classes by frequency rank
mod k (the key of r3_frontier_lib.Plain, single key). Nulls, sheet keys and page transposition do not change what
a key-holding reader sees per message token, so readability depends on the fold only. The HYBRID (middle carries
the index in the class) is read exactly (100%) by construction.
Reader: interpolated absolute-discount character 6-gram over letters + word space, trained on texts by other
authors in the same language; beam search (64, states recombined on the last 5 symbols) that may insert a word
space before any letter at the model's cost.
  Latin    plaintext Pliny (Natural History);  reader trained on Vulgate NT, Apicius, Macer
  Italian  plaintext Dante;                    reader trained on Alberti (Della Pittura), Artusi, Diodati NT
  German   plaintext the German herbal;        reader trained on Luther NT, Goethe (Faust)
  English  plaintext Culpeper;                 reader trained on KJV NT, Secreta Alberti (1560s)
Measures per language and fold, on 2 passages of 1500 letters (start of the text, which the ciphers encode, and
the middle): letter accuracy, WORDS = share of plaintext words with every letter right, WORDS_SEG = also with the
reader's spaces at both ends. Also the reader's cross-entropy on the plaintext (bits per letter, per word).
PREDICTIONS (before running): words recovered 4x2 < 30%, 4x4 30-60%, 8x4 60-85%, 8x8 and 16x8 > 85%.
'Readable' is set at WORDS >= 80% (a reader can fill single gaps from context; below that most sentences break).
Run: python -m investigation.r3_frontier_read
"""
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import RAW, natural_text, tokens
from investigation.common import SCRATCH

SCR = SCRATCH / "r3_frontier"
MT = RAW / "meaningful/texts"
LANGS = {
    "la": ("la_pliny", ["la_vulgate_nt", "la_apicius_recipes", "la_macer_herbal"]),
    "it": ("it_dante", ["it_pittura", "it_artusi_recipes", MT / "Historical - Italian - Literary - NT - Diodati.txt"]),
    "de": ("de_herbarium", ["de_luther_nt", RAW / "de_faust.txt"]),
    "en": ("en_culpeper_herbal", [MT / "Historical - English - Literary - NT (KJV).txt", MT / "Historical - English - Technical - Secreta Alberti.txt"]),
}
FOLDS = [(4, 2), (4, 4), (8, 2), (8, 4), (8, 8), (16, 8)]
N, D, BEAM, CAP = 6, 0.75, 64, 700000


def words_of(src):
    if isinstance(src, Path):
        text = src.read_text("utf-8", "replace")
        if "*** START OF" in text:
            text = re.split(r"\*\*\* ?(?:START|END) OF[^\n]*", text)[1]
    else:
        text = natural_text(src)
    return [w for w in (lib.latin_letters(x) for x in tokens(text)) if w]


class LM:
    def __init__(self, text, alphabet):
        self.A = alphabet
        self.ix = {c: i for i, c in enumerate(alphabet)}
        self.c = []
        for n in range(N):
            cnt = Counter(text[i - n:i + 1] for i in range(n, len(text)))
            tab = {}
            for g, k in cnt.items():
                tab.setdefault(g[:-1], np.zeros(len(alphabet)))[self.ix[g[-1]]] += k
            self.c.append(tab)
        self.vec = lru_cache(None)(self._vec)

    def _vec(self, ctx):
        p = np.full(len(self.A), 1.0 / len(self.A))
        for n in range(0, len(ctx) + 1):
            C = self.c[n].get(ctx[len(ctx) - n:] if n else "")
            if C is None:
                break
            p = (np.maximum(C - D, 0) + D * (C > 0).sum() * p) / C.sum()
        return np.log2(p)

    def xent(self, s):
        return -sum(self.vec(s[max(0, i - N + 1):i])[self.ix[s[i]]] for i in range(1, len(s))) / (len(s) - 1)


def decode(lm, obs, members):
    """obs: list of class ids; members[class] -> letter indices. Returns decoded letters and space flags."""
    sp = lm.ix[" "]
    beam = [("", 0.0, -1)]  # ctx, score, backpointer
    back = []
    for t, cl in enumerate(obs):
        mem = np.array(members[cl])
        sc, hi, li, sf = [], [], [], []
        for h, (ctx, s, _) in enumerate(beam):
            v = lm.vec(ctx)
            sc.append(s + v[mem]); hi.append(np.full(len(mem), h)); li.append(mem); sf.append(np.zeros(len(mem), bool))
            if t > 0:
                v2 = lm.vec((ctx + " ")[-(N - 1):])
                sc.append(s + v[sp] + v2[mem]); hi.append(np.full(len(mem), h)); li.append(mem); sf.append(np.ones(len(mem), bool))
        sc, hi, li, sf = map(np.concatenate, (sc, hi, li, sf))
        order = np.argsort(-sc)
        new, seen = [], set()
        for k in order:
            ctx = (beam[hi[k]][0] + (" " if sf[k] else "") + lm.A[li[k]])[-(N - 1):]
            if ctx in seen:
                continue
            seen.add(ctx)
            new.append((ctx, float(sc[k]), (int(hi[k]), int(li[k]), bool(sf[k]))))
            if len(new) == BEAM:
                break
        back.append([x[2] for x in new])
        beam = new
    h, out = 0, []
    for t in range(len(obs) - 1, -1, -1):
        p, l, s = back[t][h]
        out.append((l, s))
        h = p
    out.reverse()
    return [lm.A[l] for l, _ in out], [s for _, s in out]


def score(wordsp, letters, spaces):
    i, ok, okseg = 0, 0, 0
    for w in wordsp:
        good = "".join(letters[i:i + len(w)]) == w
        ok += good
        okseg += good and (i == 0 or spaces[i]) and (i + len(w) >= len(letters) or spaces[i + len(w)])
        i += len(w)
    return ok / len(wordsp), okseg / len(wordsp)


if __name__ == "__main__":
    res = {}
    for lg, (plain, train) in LANGS.items():
        pw = words_of(plain)
        letters = "".join(pw)
        rank = {x: i for i, (x, _) in enumerate(Counter(letters).most_common())}
        tw = [w for src in train for w in words_of(src)]
        text = " ".join(tw)[:CAP]
        alphabet = sorted(set(text) | set(letters))
        lm = LM(text, alphabet)
        passages = []
        for start in (0, len(pw) // 2):  # whole words, about 1500 letters, starting on an even letter
            off = len("".join(pw[:start]))
            ws, n = [], 0
            if off % 2:
                start += 1
            for w in pw[start:]:
                ws.append(w)
                n += len(w)
                if n >= 1500:
                    break
            passages.append(ws)
        ptext = " ".join(passages[0])
        bpl = lm.xent(ptext)
        res[lg] = {"plain": plain, "train": [str(x) for x in train], "train_chars": len(text),
                   "bits_per_symbol": round(bpl, 3), "bits_per_word": round(bpl * len(ptext) / len(passages[0]), 2),
                   "letters_per_word": round(len(letters) / len(pw), 2)}
        for kF, kL in FOLDS:
            acc, wr, ws_ = [], [], []
            for ws in passages:
                s = "".join(ws)
                obs = [("F", rank[c] % kF) if i % 2 == 0 else ("L", rank[c] % kL) for i, c in enumerate(s)]
                members = {}
                for c, r in rank.items():
                    members.setdefault(("F", r % kF), []).append(lm.ix[c])
                    members.setdefault(("L", r % kL), []).append(lm.ix[c])
                cls = sorted(members)
                obs_i = [cls.index(o) for o in obs]
                dec, spaces = decode(lm, obs_i, [members[c] for c in cls])
                acc.append(np.mean([a == b for a, b in zip(dec, s)]))
                a, b = score(ws, dec, spaces)
                wr.append(a)
                ws_.append(b)
            res[lg][f"{kF}x{kL}"] = {"class_bits_per_token": round(math.log2(kF * kL), 2), "letter_acc": round(float(np.mean(acc)), 3),
                                    "words": round(float(np.mean(wr)), 3), "words_seg": round(float(np.mean(ws_)), 3),
                                    "by_passage": [round(float(x), 3) for x in wr], "sample": "".join(dec[:80])}
            print(lg, f"{kF}x{kL}", res[lg][f"{kF}x{kL}"], flush=True)
        print(lg, {k: res[lg][k] for k in ("bits_per_symbol", "bits_per_word", "letters_per_word", "train_chars")}, flush=True)
    (SCR / "read.json").write_text(json.dumps(res, indent=1))
