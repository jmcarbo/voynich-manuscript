"""Crux 'transfer': is there ORDER between neighbouring words beyond their edges, and does it transfer?

Shared code. Statement of method, predictions and decision rule: r2_transfer_order.py.
Three blocks, one hand + one variety + one section each: A1 (hand 1 herbal), B2 (hand 2 biological),
B3 (hand 3 stars). Every control is poured into the lines of these same blocks with ZL's clean-line mask.
"""
import random
from collections import Counter, defaultdict

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import Line, generated, natural_text, tokens, voynich, words, wrap

BLOCK = {"A1": dict(L="A", H="1", I="H"), "B2": dict(L="B", H="2", I="B"), "B3": dict(L="B", H="3", I="S")}
G = lib.glyphs


def frame(edition="ZL"):
    out = []
    for b, where in BLOCK.items():
        out += [(b, x) for x in voynich(edition, **where)]
    return out


def pour(ws):
    fr = frame()
    ls = wrap(ws, [x for _, x in fr])
    return [(b, Line(x.page, x.para, y.words, x.start, x.end, x.meta, x.clean)) for (b, x), y in zip(fr, ls)]


def mood(beta, seed=5, chain=True, rho=1., trend=False):
    """Message-free. Each line gets a random taste over coarse word features (strength beta); words are
    drawn with replacement from the page's own words, weighted by taste and by the manuscript's own
    preference for (last glyph, next first glyph). No order beyond the touching glyphs, by construction.
    rho < 1: the taste drifts from word to word (autocorrelation rho), so near neighbours are more alike.
    trend: one taste for the whole book that turns from -beta at the line's start to +beta at its end."""
    rng = np.random.default_rng(seed); fr = frame(); page = defaultdict(list); lift = {}
    for b in BLOCK:
        P = Counter((G(u)[-1], G(v)[0]) for c, x in fr if c == b and x.clean for u, v in zip(x.words, x.words[1:]))
        n, r, c = P.total(), Counter(), Counter()
        for (u, v), k in P.items(): r[u] += k; c[v] += k
        lift[b] = {k: (m + 1) * n / (r[k[0]] * c[k[1]] + n / 20) for k, m in P.items()}
    for _, x in fr: page[x.page] += x.words
    out = []; fixed = defaultdict(rng.standard_normal)
    for b, x in fr:
        bag = page[x.page]; z = fixed if trend else defaultdict(rng.standard_normal)
        fs = [(("len", min(len(G(w)), 8)), ("mid", G(w)[len(G(w)) // 2]), ("1", G(w)[0]), ("-1", G(w)[-1])) for w in bag]; ws = []
        for _ in x.words:
            if ws and rho < 1:
                for f in z: z[f] = rho * z[f] + np.sqrt(1 - rho ** 2) * rng.standard_normal()
            if trend or not ws or rho < 1:
                t = np.exp((2 * len(ws) / max(len(x.words) - 1, 1) - 1 if trend else 1) * beta * np.array([sum(z[f] for f in v) for v in fs]))
            p = t * np.array([lift[b].get((G(ws[-1])[-1], G(w)[0]), .3) for w in bag]) if ws and chain else t
            ws.append(bag[rng.choice(len(bag), p=p / p.sum())])
        out.append((b, Line(x.page, x.para, ws, x.start, x.end, x.meta, x.clean)))
    return out


def corpus(name):
    """[(block, Line)]"""
    if name in ("ZL", "IT"):
        return frame(name)
    if name in ("v12", "v13"):
        ls = [Line(x.page, x.para, y.words, x.start, x.end, x.meta, x.clean) for x, y in zip(voynich(), generated(name))]
        return [(b, x) for b, wh in BLOCK.items() for x in ls if all(x.meta.get(k) == v for k, v in wh.items())]
    if name.startswith("trend"):
        return mood(float(name[5:]), trend=True)
    if name.startswith("moodAR"):
        return mood(float(name[6:]), rho=.7)
    if name.startswith("mood"):
        return mood(float(name[4:]))
    if name.startswith("timm"):
        return pour(words(lib.timm(int(name[4:]))))
    if name == "naibbe_pliny":
        return pour(words(generated(name)))
    if name == "naibbe3texts":  # one key, a different plaintext for every hand
        fr = frame(); out = []
        for b, s in zip(BLOCK, ("la_pliny", "it_dante", "de_luther_nt")):
            f = [x for c, x in fr if c == b]
            out += [(b, Line(x.page, x.para, y.words, x.start, x.end, x.meta, x.clean)) for x, y in zip(f, wrap(lib.naibbe(lib.latin_letters(natural_text(s)), 1), f))]
        return out
    if name.startswith(("naibbeS:", "naibbeH:")):  # new letter key for every sheet / hand
        by = name[6]; src = name[8:]; fr = frame(); abc = "abcdefghilmnopqrstuvxyz"; ident = []
        for b, x in fr: ident += [x.meta["Q"] + x.meta["B"] if by == "S" else b] * len(x.words)
        ident += ident[-1:] * 40000
        def key(i): u = ident[i]; return dict(zip(abc, random.Random(u).sample(abc, len(abc))))
        return pour(lib.naibbe(lib.latin_letters(natural_text(src)), 1, key=key))
    if name.startswith("wordpick"):
        from investigation.r1_review_meaning_wordpick import classes
        rng = random.Random(1); seq, cls, _ = classes(natural_text(name.split(":")[1]))
        return pour([rng.choices(list(cls[k]), list(cls[k].values()))[0] for k in seq])
    if ":" in name:
        return pour(words(lib.corpus(name)))
    return pour(tokens(natural_text(name)))


def families(ws):
    """Nine coarse views of a word, the same for both neighbours."""
    top = {w for w, _ in Counter(ws).most_common(60)}
    get = lambda g, i: g[i] if -len(g) <= i < len(g) else "_"
    for w in ws:
        g = G(w)
        yield (("w", w if w in top else "*"), ("len", min(len(g), 9)), ("mid", g[len(g) // 2]), *((i, get(g, i)) for i in (0, 1, 2, -3, -2, -1)))


class Text:
    """Token table with one-hot features, page / sheet / block labels and place in line."""

    def __init__(self, name, top="coarse", lines=None):
        self.L = L = lines or corpus(name)
        L = [(b, x) for b, x in L if x.clean and len(x.words) > 3]
        self.lines = L; self.w = [w for _, x in L for w in x.words]
        n = self.len = np.array([len(x.words) for _, x in L]); self.n = len(self.w)
        self.line = np.repeat(np.arange(len(L)), n)
        self.i = np.arange(self.n) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n); self.r = np.repeat(n, n) - 1 - self.i
        cod = lambda v: np.unique(np.array([str(x) for x in v]), return_inverse=True)[1]
        self.page = np.repeat(cod([b + x.page for b, x in L]), n)
        self.block = np.repeat([list(BLOCK).index(b) for b, _ in L], n)
        self.sheet = np.repeat(cod([b + x.meta["Q"] + x.meta["B"] for b, x in L]), n)
        self.inner = (self.i > 0) & (self.r > 0)
        self.features(top)

    def features(self, top):
        fs = list(families(self.w)) if top == "coarse" else [lib.features(w) for w in self.w]
        c = Counter(f for x in fs for f in set(x))
        keep = [f for f, k in c.most_common(None if top == "coarse" else int(top)) if k >= 50]
        at = {f: j for j, f in enumerate(keep)}
        F = np.zeros((self.n, len(keep)), np.float32)
        for k, x in enumerate(fs):
            for f in x:
                if f in at: F[k, at[f]] = 1
        p = np.mean([F[self.block == b].mean(0) for b in np.unique(self.block)], 0)
        self.names, self.F = keep, F / np.sqrt(np.maximum(p, 1e-9)).astype(np.float32)
