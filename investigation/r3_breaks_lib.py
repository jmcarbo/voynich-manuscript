"""Shared code for the r3_breaks_* tests: neighbour pairs of words by the kind of boundary between them.

pairs(rows) returns one record per pair of neighbouring readable words, in reading order (a = earlier word,
b = later word). kind is
  within  same line, no drawing between them        gap    same line, a drawing between them
  break   last word of a line, first of the next line of the same paragraph (consecutive loci, not a title)
  para    last word of a paragraph, first word of the next paragraph on the same page
Unreadable words stay in place as None, so no pair ever jumps over one. rows() keeps the file's order.
"""
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from corpus import DATA, parse, verified

KINDS = ["within", "gap", "break", "para"]
SIGN = re.compile(r"c[tkpf]h|ch|sh|[a-z]")
GAL = {"t", "k", "p", "f", "cth", "ckh", "cph", "cfh"}
CLASSES = ["ch", "sh", "q", "o", "d", "y", "s", "gal", "l", "rest"]


@dataclass
class Row:
    page: str
    index: int
    tag: str
    start: bool
    end: bool
    parts: list  # list of segments, each a list of words or None
    block: str
    sheet: str
    meta: dict = field(default_factory=dict)


def block(m):
    L, H = m.get("L"), m.get("H")
    if L == "A":
        return "A1" if H == "1" else "Ax"
    if L == "B":
        return {"2": "B2", "3": "B3"}.get(H, "Bx")
    return "x"


def rows(edition="ZL"):
    text = verified(DATA / {"ZL": "ZL3b-n.txt", "IT": "IT2a-n.txt"}[edition])
    meta, _ = parse(text)
    out, index = [], 0
    for line in text.splitlines():
        m = re.fullmatch(r"<([^.>]+)\.([^,>]+),([^>]+)>\s*(.*)", line)
        if not m:
            continue
        index += 1
        page, _, tag, raw = m.groups()
        if tag[1] != "P":
            continue
        raw = re.sub(r"<![^>]*>", "", raw)
        start, end = tag[0] in "@*" or "<%>" in raw, "<$>" in raw
        body = re.sub(r"<[!@][^>]*>|<[%$]>", "", raw)
        parts = []
        for part in re.split(r"<[~-]>", body):
            while True:
                part, k = re.subn(r"\[([^:\[\]]+):[^\[\]]*\]", r"\1", part)
                if not k:
                    break
            words = []
            for w in re.split(r"[.,\s]+", part.replace("{", "").replace("}", "")):
                w = w.lower().strip("'-!;:")
                if w:
                    words.append(w if re.fullmatch("[a-z]+", w) else None)
            parts.append(words)
        md = meta[page]
        out.append(Row(page, index, tag, start, end, parts, block(md), f"{md.get('Q')}{md.get('B')}", md))
    return out


def cls(w):
    g = SIGN.match(w)[0]
    return g if g in CLASSES else "gal" if g in GAL else "rest"


def last(w):
    return w[-1] if w[-1] in "ynrlmos" else "*"


@dataclass
class Pair:
    kind: str
    a: str
    b: str
    block: str
    sheet: str
    page: str
    pos: int  # place of a in its line, from 0
    left: int  # words after b in the line (0 = b is line-final); -1 for break and para
    seg: int  # place of a in its segment


def pairs(rs):
    out = []
    for k, r in enumerate(rs):
        flat = [(w, s, j) for s, p in enumerate(r.parts) for j, w in enumerate(p)]
        n = len(flat)
        for i in range(n - 1):
            (a, s, j), (b, t, _) = flat[i], flat[i + 1]
            if a and b:
                out.append(Pair("within" if s == t else "gap", a, b, r.block, r.sheet, r.page, i, n - 2 - i, j))
        if k + 1 < len(rs):
            q = rs[k + 1]
            if q.page != r.page or q.index != r.index + 1 or not r.parts[-1] or not q.parts[0] or "=" in q.tag[0] + r.tag[0]:
                continue
            a, b = r.parts[-1][-1], q.parts[0][0]
            if a and b:
                kind = "para" if (r.end or q.start) else "break"
                out.append(Pair(kind, a, b, r.block, r.sheet, r.page, n - 1, -1, len(r.parts[-1]) - 1))
    return out


def tables(ps, strata, one=("sh",), two=("ch",), target="q", side="next"):
    """stratum -> 2x2 [[two&not, two&target],[one&not, one&target]]. side='prev' looks at the word before."""
    T = defaultdict(lambda: np.zeros((2, 2)))
    for p in ps:
        x, y = (p.a, p.b) if side == "next" else (p.b, p.a)
        c = cls(x)
        if c in one or c in two:
            T[strata(p)][int(c in one), int(cls(y) == target)] += 1
    return T


def mh(T):
    """Mantel-Haenszel odds ratio, observed and expected target count for group one, sd, informative n."""
    num = den = a = e = v = 0.0
    m = 0
    for t in T.values():
        n = t.sum()
        r, c = t[1].sum(), t[:, 1].sum()
        if n < 2 or r in (0, n) or c in (0, n):
            continue
        num += t[1, 1] * t[0, 0] / n
        den += t[1, 0] * t[0, 1] / n
        a += t[1, 1]; e += r * c / n; m += r
        v += r * (n - r) * c * (n - c) / (n * n * (n - 1))
    return dict(OR=(num + .25) / (den + .25), obs=a, exp=e, sd=v ** .5, n_one=m, z=(a - e) / v ** .5 if v else 0.0)


def logp(T, psi):
    """Exact conditional log-likelihood of the group-one target counts at odds ratio psi (noncentral hypergeometric)."""
    from scipy.special import gammaln
    ch = lambda n, k: gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    psi = np.atleast_1d(np.asarray(psi, float)); out = np.zeros(len(psi))
    for t in T.values():
        r1, r0, c = t[1].sum(), t[0].sum(), t[:, 1].sum()
        k = np.arange(max(0, c - r0), min(c, r1) + 1)
        if len(k) < 2:
            continue
        w = ch(r1, k) + ch(r0, c - k) + np.log(psi)[:, None] * k
        m = w.max(1)
        i = int(t[1, 1] - k[0])
        out += w[:, i] - m - np.log(np.exp(w - m[:, None]).sum(1))
    return out


GRID = np.exp(np.linspace(np.log(.05), np.log(40), 401))


def cond(T):
    """Conditional maximum-likelihood odds ratio with a 95% profile-likelihood interval."""
    l = logp(T, GRID)
    i = int(l.argmax()); ok = np.nonzero(l > l[i] - 1.92)[0]
    return [round(float(GRID[i]), 2), round(float(GRID[ok[0]]), 2), round(float(GRID[ok[-1]]), 2)]
