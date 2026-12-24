"""Shared code for the r2_topic_* tests: does page-specific vocabulary remain once sheet and leaf habits are removed?

Habits are removed by conditioning, not by a model. Two sides of one leaf share the leaf's and the
sheet's habits but (in the herbal) show different plants. So:
  R1 = matches between lines of ONE page / matches between lines on the TWO SIDES of one leaf   (page beyond leaf)
  R2 = the two sides of one leaf / the two leaves of one folded sheet                            (leaf beyond sheet)
  R3 = the two leaves of one sheet / pages of other sheets                                       (sheet habit)
All are token-pair match rates, never within a line, combined over leaves or sheets by Mantel-Haenszel.
A text with one subject per page has R1 > 1 and R2 = R3 = 1. Habit that drifts by leaf or sheet has R1 = 1, R2 or R3 > 1.
The null for R1 moves whole lines between the pages of a leaf (first lines of paragraphs among themselves).

Kernels (what counts as a match)
  rare   same word, used 2-12 times in the stratum, weight 1/(f-1)      PRIMARY
  all    same word, any frequency
  near   different words one edit apart, both used at most 12 times
  skel   same (first glyph, last glyph) sequence over 2 or 3 consecutive words, sequence used at most 12 times
  gram   tf-idf of glyph 2-4-grams (omnibus; any distributed page habit)
"""
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from investigation import r1_crypt_lib as lib
from investigation.common import Line, RAW, macer, natural_text, tokens, voynich
from investigation.r1_seman_pagejump import near_codes

KERNELS = ("rare", "all", "near", "skel", "gram")
HERBAL = dict(L="A", H="1", I="H")
STARS = dict(L="B", H="3", I="S")
leaf = lambda p: re.match(r"f\d+", p)[0]
sheet = lambda x: x.meta["Q"] + x.meta["B"]


def halves(lines):
    """Tuning and held-out sheets: alternate sheets in book order."""
    names = list(dict.fromkeys(sheet(x) for x in lines))
    return [[x for x in lines if names.index(sheet(x)) % 2 == h] for h in (0, 1)]


def feats(lines, kind):
    if kind in ("rare", "all", "near"):
        return [x.words for x in lines]
    if kind == "skel":
        out = []
        for x in lines:
            e = [(lib.glyphs(w)[0], lib.glyphs(w)[-1]) for w in x.words]
            out.append([tuple(e[i:i + n]) for n in (2, 3) for i in range(len(e) - n + 1)])
        return out
    return [[g for w in x.words for s in ["<" + w + ">"] for n in (2, 3, 4) for g in (s[i:i + n] for i in range(len(s) - n + 1))] for x in lines]


def counts(lines, kind, rare=12):
    F = feats(lines, kind)
    f = Counter(g for q in F for g in q); voc = sorted(f); ix = {g: i for i, g in enumerate(voc)}
    r = np.repeat(np.arange(len(F)), [len(q) for q in F]); c = np.array([ix[g] for q in F for g in q], int)
    C = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(F), len(voc)))
    fr = np.array([f[g] for g in voc], float); K = None
    if kind in ("rare", "skel"):
        w = np.where((fr >= 2) & (fr <= rare), 1 / np.maximum(fr - 1, 1), 0)
    elif kind == "all":
        w = np.ones(len(voc))
    elif kind == "gram":
        w = np.log(len(F) / np.bincount(C.nonzero()[1], minlength=len(voc))) ** 2
    else:
        V = len(voc); w = None; code = near_codes(voc)
        a, b = np.divmod(code, V) if len(code) else (np.zeros(0, int), np.zeros(0, int))
        k = (fr[a] <= rare) & (fr[b] <= rare) if len(a) else np.zeros(0, bool)
        K = sp.csr_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(V, V))
    n = np.asarray(C.sum(1)).ravel()
    return C, (C @ K if K is not None else C @ sp.diags(w)), n


def cls(lines):
    return np.array([x.start for x in lines], int)


def leaf_blocks(lines, kind, gap=1, rare=12):
    """Per leaf with 2+ pages: (S, D, page label, class, sheet), S match weight, D token pairs, line by line."""
    C, CW, n = counts(lines, kind, rare)
    pg = np.array([x.page for x in lines]); lf = np.array([leaf(p) for p in pg]); out = []
    for l in dict.fromkeys(lf):
        i = np.where(lf == l)[0]
        if len(set(pg[i])) < 2:
            continue
        S = (CW[i] @ C[i].T).toarray(); D = np.outer(n[i], n[i]).astype(float)
        far = np.abs(np.subtract.outer(np.arange(len(i)), np.arange(len(i)))) >= gap
        out.append((S * far, D * far, lib.groups(pg[i]), cls([lines[j] for j in i]), sheet(lines[i[0]])))
    return out


def r1(blocks, labels=None):
    a = b = 0.0
    for q, (S, D, g, _, _) in enumerate(blocks):
        g = g if labels is None else labels[q]; same = g[:, None] == g[None]
        A, N, B, M = (S * same).sum(), (D * same).sum(), (S * ~same).sum(), (D * ~same).sum()
        if N > 0 and M > 0:
            a += A * M / (N + M); b += B * N / (N + M)
    return a / b if b else np.nan


def permute(blocks, rng):
    out = []
    for _, _, g, c, _ in blocks:
        h = g.copy()
        for k in (0, 1):
            i = np.where(c == k)[0]; h[i] = g[rng.permutation(i)]
        out.append(h)
    return out


def accuracy(blocks, labels=None):
    """Share of lines closer (per token pair) to the other lines of their own page than to the leaf's other page(s)."""
    hit = tot = 0
    for q, (S, D, g, _, _) in enumerate(blocks):
        g = g if labels is None else labels[q]; same = g[:, None] == g[None]
        x = (S * same).sum(1) / np.maximum((D * same).sum(1), 1e-9); y = (S * ~same).sum(1) / np.maximum((D * ~same).sum(1), 1e-9)
        ok = ((D * same).sum(1) > 0) & (x != y); hit += (x > y)[ok].sum(); tot += ok.sum()
    return hit / max(tot, 1)


def r23(lines, kind, rare=12):
    """R2 and R3 from page-by-page sums."""
    C, CW, n = counts(lines, kind, rare); pages = list(dict.fromkeys(x.page for x in lines)); ix = {p: i for i, p in enumerate(pages)}
    G = sp.csr_matrix((np.ones(len(lines)), ([ix[x.page] for x in lines], np.arange(len(lines)))))
    S = ((G @ CW) @ (G @ C).T).toarray(); m = G @ n; D = np.outer(m, m); np.fill_diagonal(S, 0); np.fill_diagonal(D, 0)
    lf = lib.groups([leaf(p) for p in pages]); d = {x.page: sheet(x) for x in lines}; sh = lib.groups([d[p] for p in pages])
    L = lf[:, None] == lf[None]; H = sh[:, None] == sh[None]
    a = b = 0
    for s in set(sh):
        i = sh == s; X = np.outer(i, i); A, N, B, M = (S * (X & L)).sum(), (D * (X & L)).sum(), (S * (X & ~L)).sum(), (D * (X & ~L)).sum()
        if N and M:
            a += A * M / (N + M); b += B * N / (N + M)
    far = (S * ~H).sum() / (D * ~H).sum(); con = H & ~L
    return a / b if b else np.nan, ((S * con).sum() / (D * con).sum()) / far if far and con.any() else np.nan, far


def boot(blocks, rng, n=400):
    v = [r1([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5]).round(3).tolist()


def test(lines, kind, rng, perms=400, gap=1, rare=12, ci=True):
    b = leaf_blocks(lines, kind, gap, rare); o = r1(b); null = np.array([r1(b, permute(b, rng)) for _ in range(perms)])
    out = dict(R1=round(float(o), 3), null=round(float(null.mean()), 3), p=round(float((1 + (null >= o).sum()) / (1 + perms)), 4), z=round(float((o - null.mean()) / null.std()), 2))
    if ci:
        out["ci"] = boot(b, rng)
    return out


def observables(lines):
    """The manuscript's own level of variation, none of it about pages: vocabulary size, repeat rate, near/exact ratio, sheet habit."""
    ws = [w for x in lines for w in x.words]; _, hab, far = r23(lines, "all")
    f = Counter(ws); voc = sorted(f); V = len(voc); fr = np.array([f[w] for w in voc], float); a, b = np.divmod(near_codes(voc), V)
    return dict(ttr=len(f) / len(ws), rep=1000 * far, near=float((fr[a] * fr[b]).sum() / (fr * (fr - 1)).sum()), habit=hab)


# ---------- readable one-entry-per-page texts ----------

def _split(text, pattern):
    p = re.split(pattern, text)
    return p[1:]


@lru_cache(None)
def entries(name):
    if name == "la_macer":
        e = [tokens(v) for v in macer().values()]
    elif name == "en_culpeper":
        t = natural_text("en_culpeper_herbal"); e = [tokens(x) for x in _split(t, r"\n\s{4}[A-Z][A-Z ,'’\-]+\.[^\n]*\n")]
    elif name == "de_herbarium":
        t = natural_text("de_herbarium"); e = [tokens(x) for x in _split(t, r"\n[^\n]{0,40}\b(?:[ivxl]+|erst|f.nfft|achtzehend)\.?\s+(?:[Cc]api\w*)[ .]*\n")]
    elif name == "nl_cruydeboeck":
        t = natural_text("nl_cruydeboeck"); e = [tokens(x) for x in _split(t, r"\n[^\n]*\bVan [A-Z][^\n]*Cap\. ?[IVXx]+\.?")]
    elif name == "it_artusi":
        t = natural_text("it_artusi_recipes"); e = [tokens(x) for x in _split(t, r"\n\d+\. [A-Z]")]
    elif name == "la_apicius":
        t = natural_text("la_apicius_recipes")
        t = "\n".join(x for x in t.splitlines() if not re.match(r"\s{4}\S.*(\d |[EV|_])", x)); e = [tokens(re.sub(r"[+†<>\d()]", " ", x)) for x in _split(t, r"\(\d+\)")]
    return [x for x in e if len(x) >= 12]


def assign(name, units, rng, spare=1.0):
    """One entry per unit, never reusing text. units: [(key, sheet, tokens needed)]. Fresh entries first; when they run
    out, the unread rest of a long entry goes to a page of another sheet (this can only weaken the subject signal).
    Units no entry can fill are left out. `spare` asks for a longer stream (ciphers use more or fewer words per token)."""
    left = {i: e for i, e in enumerate(entries(name))}; used, last, out = Counter(), defaultdict(set), {}
    for key, sh, n in units:
        n = int(n * spare) + 1
        ok = [i for i, e in left.items() if len(e) >= n and i not in last[sh]]
        if not ok:
            continue
        low = min(used[i] for i in ok); i = int(rng.choice([j for j in ok if used[j] == low])); out[key] = left[i][:n]; left[i] = left[i][n:]; used[i] += 1; last[sh].add(i)
    return out


def pour(frame, streams, key=lambda x: x.page):
    """Fill each unit of the frame with its own token stream, keeping tokens per line; short streams stop early."""
    pos, out = Counter(), []
    for x in frame:
        k = key(x); w = streams.get(k, [])[pos[k]:pos[k] + len(x.words)]; pos[k] += len(x.words)
        if w:
            out.append(Line(x.page, x.para, list(w), x.start, x.end, x.meta, x.clean))
    return out


def units(frame, key=lambda x: x.page):
    n, sh = Counter(), {}
    for x in frame:
        n[key(x)] += len(x.words); sh[key(x)] = sheet(x)
    return [(k, sh[k], c) for k, c in n.items()]


# ---------- adding variation, and ciphers ----------

def shorten(w, k):
    """Abbreviation: first letter plus the next consonants, k signs in all (k=0: leave the word whole)."""
    return w if not k else (w[0] + re.sub("[aeiouyàèìòùáéíóúůüôŏõŭũ]", "", w[1:]))[:k]


def vary(lines, k, g, alpha, seed):
    """Abbreviate, then give a share g of the letters a second written form. Each sheet has its own preference
    between the two forms, Beta(alpha, alpha); within the sheet the writer picks freely at that rate."""
    rng = np.random.default_rng(seed); al = sorted({c for x in lines for w in x.words for c in w}); act = {c for c in al if rng.random() < g}; pref = {}
    out = []
    for x in lines:
        s = sheet(x); ws = []
        for w in x.words:
            v = []
            for c in shorten(w, k):
                if c in act:
                    if (s, c) not in pref:
                        pref[s, c] = rng.beta(alpha, alpha)
                    c = c if rng.random() < pref[s, c] else chr(0xE000 + ord(c))
                v.append(c)
            ws.append("".join(v))
        out.append(Line(x.page, x.para, ws, x.start, x.end, x.meta, x.clean))
    return out


def letters_of(streams, need):
    return {k: lib.latin_letters(" ".join(v)) for k, v in streams.items()}


def naibbe_pages(frame, streams, seed, drift=None, key=lambda x: x.page):
    """Naibbe, each unit from its own entry. drift: per-sheet Dirichlet preference among the six tables."""
    rng = random.Random(seed); nr = np.random.default_rng(seed); t = lib.naibbe_table(); names = list(dict.fromkeys(lib.DECK)); base = np.array([lib.DECK.count(n) for n in names]) / len(lib.DECK)
    out, w = {}, {}
    for k, sh, n in units(frame, key):
        if k not in streams:
            continue
        w.setdefault(sh, base if drift is None else nr.dirichlet(drift * base * 6)); d = lambda: rng.choices(names, w[sh])[0]
        L = "".join(c for c in lib.latin_letters(" ".join(streams[k])) if ("unigram", "alpha", c) in t)
        out[k] = [t["unigram", d(), c] if len(c) == 1 else t["prefix", d(), c[0]] + t["suffix", d(), c[1]] for c in lib.chunks(L, rng)][:n]
    return pour(frame, out, key)


def edge_pages(frame, streams, seed, drift=True, key=lambda x: x.page):
    """Edge cipher of r1_review_meaning_wordpick (first glyph = letter 1, last glyph = letter 2, free middle), one entry per unit."""
    from investigation.r1_review_meaning_wordpick import book
    first, last, cl = book(); rng = random.Random(seed); nr = np.random.default_rng(seed); L = letters_of(streams, 0)
    rank = [c for c, _ in Counter("".join(L.values())).most_common()]; A = {x: first[i % len(first)] for i, x in enumerate(rank)}; Z = {x: last[i % len(last)] for i, x in enumerate(rank)}
    tab, out = {}, {}
    for k, sh, n in units(frame, key):
        if k not in streams:
            continue
        if sh not in tab:
            tab[sh] = {c: (list(v), nr.dirichlet(0.5 * np.array(list(v.values()), float) ** .5 + .05) if drift else np.array(list(v.values()), float)) for c, v in cl.items()}
        s = L[k]; ks = [(A[s[i]], Z[s[i + 1]]) for i in range(0, len(s) - 1, 2)][:n]
        out[k] = [rng.choices(*tab[sh][q if q in cl else (q[0], "y")])[0] for q in ks]
    return pour(frame, out, key)
