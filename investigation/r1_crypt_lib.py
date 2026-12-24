"""Shared code for the r1_crypt_* tests: ciphers applied to readable texts, and a
held-out measure of dependence between neighbouring tokens.

Ciphers (all applied token by token, in reading order, so all carry a message):
  naibbe    Greshko's verbose homophonic table, own re-implementation from his CSV
  homophonic  letters -> 1..5 signs, word spaces kept
  code      one-to-one word -> Voynich-like code group (nomenclator)
  codehom   the same, frequent words get many alternative groups (<= 12 uses each)
  anagram   letters of each word sorted (transposition inside the word)
  nulls(q)  meaningless tokens inserted so that a fraction q of tokens is null
  acrostic  message letter chooses the FIRST glyph of each token, the rest is filler
  rekey(n)  Naibbe with a fresh letter permutation every n tokens (default 170, one page)
  euphonic  Naibbe whose writer picks the spelling that best follows the previous token
Simple substitution with spaces is the readable text itself, because no statistic
used here depends on which sign stands for which letter.
"""

import csv
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from corpus import DATA, parse, verified
from investigation.common import (
    GRESHKO, Line, generated, gibberish, natural, natural_text, tokens, voynich, words, wrap,
)
from investigation.common import SCRATCH

TIMM_RUNS = Path(os.environ.get("TIMM_RUNS", SCRATCH / "crypt/run"))
DECK = ["alpha"] * 20 + ["beta1"] * 8 + ["beta2"] * 8 + ["beta3"] * 8 + ["gamma1"] * 4 + ["gamma2"] * 4


@lru_cache(None)
def naibbe_table():
    table = {}
    with open(GRESHKO / "references/naibbe_tables.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            state, name, letter = r["code"].split("_")
            table[state, name, letter] = r["glyphs"]
    return table


def latin_letters(text):
    text = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
    for a, b in {"æ": "ae", "œ": "oe", "ß": "ss", "ſ": "s", "w": "uu", "j": "i", "k": "c"}.items():
        text = text.replace(a, b)
    return re.sub("[^a-z]", "", text)


def chunks(letters, rng, single=17 / 36):
    i, out = 0, []
    while i < len(letters):
        n = 1 if rng.random() < single or i == len(letters) - 1 else 2
        out.append(letters[i:i + n])
        i += n
    return out


def naibbe(letters, seed, limit=36000, key=None):
    """Ciphertext tokens. key(i) may return a letter permutation for token i."""
    rng, t = random.Random(seed), naibbe_table()
    unigrams = {v for k, v in t.items() if k[0] == "unigram"}
    deck, out = [], []

    def draw():
        if not deck:
            deck.extend(rng.sample(DECK, len(DECK)))
        return deck.pop()

    for i, c in enumerate(chunks(letters[: 2 * limit], rng)[:limit]):
        if key:
            c = "".join(key(i)[x] for x in c)
        if len(c) == 1:
            out.append(t["unigram", draw(), c])
            continue
        for _ in range(100):
            w = t["prefix", draw(), c[0]] + t["suffix", draw(), c[1]]
            if w not in unigrams:
                break
        out.append(w)
    return out


@lru_cache(None)
def edge_taste():
    """How strongly the manuscript favours each (last sign, first sign) meeting at a space."""
    pair = Counter((glyphs(a)[-1], glyphs(b)[0]) for x in voynich() if x.clean for a, b in zip(x.words, x.words[1:]))
    n, a, b = pair.total(), Counter(), Counter()
    for (u, v), c in pair.items():
        a[u] += c
        b[v] += c
    return {k: c * n / a[k[0]] / b[k[1]] for k, c in pair.items() if a[k[0]] > 50 and b[k[1]] > 50}


def euphonic(letters, seed, limit=36000, tries=8):
    """Naibbe, but the writer picks among `tries` spellings of each piece the one that
    follows the previous token best (weights: the manuscript's own edge preferences)."""
    rng, t, taste, out = random.Random(seed), naibbe_table(), edge_taste(), []
    unigrams = {v for k, v in t.items() if k[0] == "unigram"}
    for c in chunks(letters[: 2 * limit], rng)[:limit]:
        options = []
        while len(options) < tries:
            if len(c) == 1:
                w = t["unigram", rng.choice(DECK), c]
            else:
                w = t["prefix", rng.choice(DECK), c[0]] + t["suffix", rng.choice(DECK), c[1]]
                if w in unigrams:
                    continue
            options.append(w)
        last = glyphs(out[-1])[-1] if out else None
        out.append(rng.choices(options, [taste.get((last, glyphs(w)[0]), 0.3) ** 2 for w in options])[0])
    return out


def vocabulary(seed):
    """Voynich-like code groups in random order: the word types of the v12 generator."""
    types = sorted(set(words(generated("v12"))) | set(words(generated("naibbe_pliny"))))
    random.Random(seed).shuffle(types)
    return types


def code(ws, seed, uses=None):
    rng, n = random.Random(seed), Counter(ws)
    pool, book = iter(vocabulary(seed)), {}
    for w, c in n.most_common():
        k = 1 if uses is None else -(-c // uses)
        book[w] = [g for g in (next(pool, None) for _ in range(k)) if g] or ["o" + w]
    return [rng.choice(book[w]) for w in ws]


def homophonic(ws, seed, most=5):
    rng, n = random.Random(seed), Counter(x for w in ws for x in w)
    signs, book, total = iter(range(0xE000, 0xF000)), {}, sum(n.values())
    for x, c in n.items():
        book[x] = [chr(next(signs)) for _ in range(min(most, 1 + int(40 * c / total)))]
    return ["".join(rng.choice(book[x]) for x in w) for w in ws]


def with_nulls(ws, q, seed):
    rng, out, i = random.Random(seed), [], 0
    while i < len(ws):
        if rng.random() < q:
            out.append(rng.choice(ws))
        else:
            out.append(ws[i])
            i += 1
    return out


def acrostic(letters, seed, limit=36000):
    """Letter -> first glyph class of a manuscript token; the token itself is filler.

    A 17-letter alphabet is folded onto the manuscript's eleven commonest openings.
    """
    rng = random.Random(seed)
    by = defaultdict(list)
    for w in words(voynich()):
        by[glyphs(w)[0]].append(w)
    openings = [g for g, _ in Counter({g: len(v) for g, v in by.items()}).most_common(11)]
    letters = letters[:limit]
    rank = {x: i % 11 for i, (x, _) in enumerate(Counter(letters).most_common())}
    return [rng.choice(by[openings[rank[x]]]) for x in letters]


def timm(seed):
    """Timm and Schinner's program compiled from source, 4,200 lines, own lines and pages."""
    rows = [x.split() for x in (TIMM_RUNS / f"s{seed}/generate/generated_text.txt").read_text().splitlines()
            if x and not x.startswith("#")]
    return [Line(f"t{i // 29}", i // 29, r, False, False) for i, r in enumerate(rows) if r]


def human_gibberish():
    """All volunteers pooled, one 'page' each, cut into 8-token lines (own breaks vary)."""
    out = []
    for name, rows in gibberish().items():
        ws = [w for r in rows for w in r]
        out += [Line(name, 0, ws[i:i + 8], False, False) for i in range(0, len(ws), 8)]
    return out


def zl_joined():
    """ZL with every uncertain space (comma) read as no space."""
    text = verified(DATA / "ZL3b-n.txt")
    text = "\n".join(a + sep + b.replace(",", "") if a.startswith("<f") else a + sep + b
                     for a, sep, b in (x.partition(">") for x in text.split("\n")))
    meta, rows = parse(text)
    return [Line(r.page, 0, r.words, r.start, r.end, meta[r.page], r.usable) for r in rows if r.words]


SUBSETS = {"B_bath_h2": dict(L="B", I="B", H="2"), "B_stars_h3": dict(L="B", I="S", H="3"),
           "A_herbal_h1": dict(L="A", I="H", H="1"), "B_herbal_h2": dict(L="B", I="H", H="2")}


def corpus(name):
    """Resolve 'method:source' to Line records. 'ZL/B_bath_h2' is one hand, section and variety."""
    if name == "ZLjoined":
        return zl_joined()
    if "/" in name:
        edition, part = name.split("/")
        return voynich(edition, **SUBSETS[part])
    if name in ("ZL", "IT"):
        return voynich(name)
    if name.startswith("timm") and name != "timm":
        return timm(int(name[4:]))
    if name == "gibberish":
        return human_gibberish()
    if ":" not in name:
        return generated(name) if name in ("naibbe_pliny", "timm", "v12", "v13") else natural(name)
    method, source = name.split(":")
    text = natural_text(source)
    if method == "naibbe":
        return wrap(naibbe(latin_letters(text), 1))
    if method == "euphonic":
        return wrap(euphonic(latin_letters(text), 1))
    if method.startswith("nulls"):
        return wrap(with_nulls(naibbe(latin_letters(text), 1), float(method[5:]), 2))
    if method.startswith("rekey"):
        keys, span = {}, int(method[5:] or 170)  # 170 tokens is about one page

        def key(i):
            page = i // span
            if page not in keys:
                abc = "abcdefghilmnopqrstuvxyz"
                keys[page] = dict(zip(abc, random.Random(page).sample(abc, len(abc))))
            return keys[page]
        return wrap(naibbe(latin_letters(text), 1, key=key))
    if method == "acrostic":
        return wrap(acrostic(latin_letters(text), 1))
    ws = tokens(text)[:36000]
    if method.startswith("codehom"):
        return wrap(code(ws, 1, int(method[7:] or 12)))
    if method.startswith("homophonic"):
        return wrap(homophonic(ws, 1, int(method[10:] or 5)))
    return wrap({"code": lambda: code(ws, 1), "anagram": lambda: ["".join(sorted(w)) for w in ws]}[method]())


GLYPH = re.compile("c[tkpf]h|[cs]h|.")


@lru_cache(200000)
def glyphs(w):
    """EVA benches as one sign. Readable texts contain few such runs and only lose detail."""
    return tuple(GLYPH.findall(w))


@lru_cache(200000)
def features(w):
    g = glyphs(w)
    out = {("w", w), ("len", min(len(g), 9))}
    out |= {("p", g[:k]) for k in (1, 2, 3)} | {("s", g[-k:]) for k in (1, 2, 3)}
    out |= {("has", x) for x in g} | {("p2", g[1:2]), ("s2", g[-2:-1])}
    return tuple(out)


def groups(values):
    index = {}
    return np.array([index.setdefault(v, len(index)) for v in values])


def dummies(values, floor=1):
    v = list(values)
    n = Counter(v)
    g = groups([x if n[x] >= floor else None for x in v])
    return sp.csr_matrix((np.ones(len(g)), (np.arange(len(g)), g)))


def pairs(lines, lag=1):
    """Interior pairs (w, w') at this lag on clean lines, never the first or last token."""
    out = []
    for x in lines:
        n = len(x.words)
        if x.clean:
            out += [(x.words[i], x.words[i + lag], x.page, min(i, 6), min(n - 1 - i, 7))
                    for i in range(1, n - 1 - lag)]
    return out


class Design:
    """Fixes the feature list on a corpus so every shuffle is scored the same way."""

    def __init__(self, lines, top=350):
        n = Counter(f for x in lines for w in x.words for f in features(w))
        self.index = {f: i for i, (f, c) in enumerate(n.most_common(top))}
        self.pages = groups([x.page for x in lines])

    def matrix(self, ws):
        r, c = [], []
        for i, w in enumerate(ws):
            for f in features(w):
                if f in self.index:
                    r.append(i)
                    c.append(self.index[f])
        return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(ws), len(self.index)))


def residual(X, Z):
    A = (Z.T @ Z).toarray() + 1e-6 * np.eye(Z.shape[1])
    return X.toarray() - Z @ np.linalg.solve(A, (Z.T @ X).toarray())


def dependence(design, ps, edge=0, folds=2, K=8, ridge=0.02, boot=0):
    """Held-out canonical correlation between neighbours, summed over K directions.

    Page, place in line and (edge > 0) the last `edge` glyphs of w or the first
    `edge` glyphs of w' are regressed out first. If neighbours interact only
    through those touching glyphs, p(w,w') = p(w)p(w')g(last,first), the expected
    value is 0 whatever g is. Directions are learnt on half the pages and scored
    on the other half, so noise averages to 0 instead of adding up. With boot > 0
    also returns a standard error from resampling whole pages of the scored half.
    """
    left, right, page, a, b = zip(*ps)
    base = [dummies(page), dummies(a), dummies(b)]
    zx = base + ([dummies([glyphs(w)[-edge:] for w in left], 3)] if edge else [])
    zy = base + ([dummies([glyphs(w)[:edge] for w in right], 3)] if edge else [])
    X = residual(design.matrix(left), sp.hstack(zx).tocsr())
    Y = residual(design.matrix(right), sp.hstack(zy).tocsr())
    fold = np.array([hash_page(p) % folds for p in page])
    total, draws, rng = np.zeros(K), np.zeros(boot), np.random.default_rng(1)
    for k in range(folds):
        tr, te = fold != k, fold == k
        x, y = X[tr], Y[tr]
        n = len(x)

        def root(M):
            C = M.T @ M / n
            v, U = np.linalg.eigh(C)
            keep = v > 1e-9
            return U[:, keep] / np.sqrt(v[keep] + ridge * v.mean() + 1e-4)
        wx, wy = root(x), root(y)
        U, _, V = np.linalg.svd(wx.T @ (x.T @ y / n) @ wy)
        px, py = X[te] @ (wx @ U[:, :K]), Y[te] @ (wy @ V[:K].T)
        den = np.sqrt((px**2).sum(0) * (py**2).sum(0)) + 1e-12
        total += (px * py).sum(0) / den * te.mean()
        if boot:
            g = groups([q for q, z in zip(page, te) if z])
            G = sp.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))))
            a, b, c = G @ (px * py), G @ px**2, G @ py**2
            m = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), boot)
            draws += ((m @ a) / np.sqrt((m @ b) * (m @ c))).sum(1) * te.mean()
    return (float(total.sum()), float(draws.std())) if boot else float(total.sum())


@lru_cache(None)
def hash_page(p):
    import zlib
    return zlib.crc32(str(p).encode()) >> 3


def shuffle_lines(lines, rng):
    """Interior tokens of each clean line in random order."""
    out = []
    for x in lines:
        ws = x.words
        if x.clean and len(ws) > 3:
            mid = [ws[i] for i in rng.permutation(np.arange(1, len(ws) - 1))]
            ws = [ws[0], *mid, ws[-1]]
        out.append(Line(x.page, x.para, ws, x.start, x.end, x.meta, x.clean))
    return out


def swap_same_edges(lines, rng, edge=1):
    """Permute interior tokens inside a page among slots whose token has the same first and
    last `edge` glyphs. Every glyph pair touching across a space stays where it was."""
    slots = defaultdict(list)
    out = [list(x.words) for x in lines]
    for i, x in enumerate(lines):
        if x.clean:
            for j in range(1, len(x.words) - 1):
                g = glyphs(x.words[j])
                slots[x.page, g[:edge], g[-edge:]].append((i, j))
    moved = total = 0
    for s in slots.values():
        total += len(s)
        new = [out[i][j] for i, j in s]
        order = rng.permutation(len(s))
        for (i, j), k in zip(s, order):
            moved += out[i][j] != new[k]
            out[i][j] = new[k]
    return [Line(x.page, x.para, w, x.start, x.end, x.meta, x.clean) for x, w in zip(lines, out)], moved / total


def mask_like(lines, edition="ZL"):
    """Give a control the manuscript's clean-line mask so sample sizes match."""
    frame = voynich(edition)
    return [Line(x.page, x.para, x.words, x.start, x.end, x.meta, f.clean) for x, f in zip(lines, frame)]
