"""Adjudicator check of topic-1, independent code: in Herbal A hand 1, pages that own a word (used on >= 2 of the
page's lines and nowhere else in the section), against lines shuffled within leaves (keeps leaf habits) and
within sheets. Also the IT-ZL difference in the rare-word same-page ratio is not re-derived here.
Run: python -m investigation.r2_review_adj_pageown"""
import re
from collections import Counter, defaultdict
import numpy as np
from investigation.common import voynich

def own(lines):
    tot = Counter(w for _, ws in lines for w in ws)
    pg = defaultdict(lambda: defaultdict(set))
    for i, (p, ws) in enumerate(lines):
        for w in set(ws): pg[p][w].add(i)
    return sum(any(len(ix) >= 2 and sum(1 for _, ws in lines for v in ws if v == w) == tot[w] and
                   all(w not in ws for q, ws in lines if q != p) for w, ix in d.items()) for p, d in pg.items())

def own_fast(lines):
    tot = Counter(w for _, ws in lines for w in ws)
    where = defaultdict(set); nlines = defaultdict(lambda: defaultdict(int))
    for p, ws in lines:
        for w in set(ws): where[w].add(p); nlines[p][w] += 1
    return sum(any(len(where[w]) == 1 and k >= 2 for w, k in d.items()) for p, d in nlines.items())

rng = np.random.default_rng(1)
for ed in ("ZL", "IT"):
    L = [x for x in voynich(ed, L="A", H="1", I="H")]
    lines = [(x.page, x.words) for x in L]
    leaf = [re.match(r"f\d+", x.page)[0] for x in L]
    sheet = [f"{x.meta.get('Q')}{x.meta.get('B')}" for x in L]
    obs = own_fast(lines)
    res = {}
    for nm, grp in (("leaf", leaf), ("sheet", sheet)):
        null = []
        for _ in range(300):
            pages = [p for p, _ in lines]; idx = defaultdict(list)
            for i, g in enumerate(grp): idx[g].append(i)
            new = list(pages)
            for g, ix in idx.items():
                perm = rng.permutation(ix)
                for a, b in zip(ix, perm): new[a] = pages[b]
            null.append(own_fast([(new[i], ws) for i, (_, ws) in enumerate(lines)]))
        null = np.array(null); res[nm] = (round(null.mean(), 1), round(float(np.mean(null <= obs)), 3))
    print(ed, "pages", len(set(p for p, _ in lines)), "lines", len(lines), "observed pages owning a word", obs, "null mean, P(null<=obs):", res)
