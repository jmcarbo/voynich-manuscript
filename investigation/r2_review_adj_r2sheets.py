"""Adjudicator check of contest-3/4: is Herbal A's half-to-half R2 gap (1.13 vs 0.31) spread over sheets or held by
a few? R2 counts words used exactly twice in the stratum whose two uses fall on one page. Here: those same-page
pairs per folded sheet, against the number expected from page sizes, by contest half (alternating sheets in book
order, as in r2_contest_lib), ZL. Run: python -m investigation.r2_review_adj_r2sheets"""
from collections import Counter, defaultdict
import numpy as np
from investigation.r1_prod_edges import segments
from investigation.r2_contest_lib import Corpus

C = Corpus(segments("ZL"), "A", fit=0)
f, w = C.f, np.array(C.raw)
cnt = Counter(w)
pages = f["page"]; n = len(w)
size = Counter(pages.tolist())
p2 = sum(s * (s - 1) for s in size.values()) / (n * (n - 1))
two = [x for x, c in cnt.items() if c == 2]
pos = defaultdict(list)
for i, x in enumerate(w):
    if cnt[x] == 2: pos[x].append(i)
same = Counter(); tot = Counter()
for x, (a, b) in pos.items():
    if pages[a] == pages[b]: same[f["sheet"][a]] += 1
for i in range(n): pass
sh_half = {int(s): int(h) for s, h in zip(f["sheet"], f["half"])}
sh_pages = defaultdict(set)
for pg, s in zip(pages, f["sheet"]): sh_pages[int(s)].add(int(pg))
exp = {s: len(two) * sum(size[p] * (size[p] - 1) for p in ps) / (n * (n - 1)) for s, ps in sh_pages.items()}
rows = sorted(exp, key=lambda s: -same[s])
print("words used twice:", len(two), "same-page total", sum(same.values()), "expected", round(len(two) * p2, 1))
for h in (0, 1):
    ss = [s for s in rows if sh_half[s] == h]
    print(f"half {h}: sheets {len(ss)} same-page {sum(same[s] for s in ss)} expected {sum(exp[s] for s in ss):.1f}; per sheet (obs/exp):",
          [f"{same[s]}/{exp[s]:.1f}" for s in ss])

# Part 2: the same count in texts generated at the fitted no-message and best message parameters (r2_contest ms A)
import json
from investigation.r2_contest_run import CACHE
from investigation.r2_contest_lib import NAMES
ms = json.loads((CACHE / "ms_A.json").read_text())
def events(ids, half=None):
    keep = np.ones(len(ids), bool) if half is None else (f["half"] == half)
    ids = np.asarray(ids)[keep]; pg = pages[keep]; c = Counter(ids.tolist()); m = len(ids)
    sz = Counter(pg.tolist()); pp = sum(s * (s - 1) for s in sz.values()) / (m * (m - 1))
    first = {}; same2 = 0; tw = 0
    for v, p in zip(ids.tolist(), pg.tolist()):
        if c[v] == 2:
            if v in first: tw += 1; same2 += first[v] == p
            else: first[v] = p
    return same2, round(tw * pp, 2), round(float(np.log((same2 + 1) / (tw * pp + 1))), 2)
print("manuscript by half (same-page, expected, R2):", events(C.ids, 0), events(C.ids, 1))
for name in ("none", "Ls@1.0", "Ms@1.0"):
    th = np.array(list(ms["cells"][name]["theta"].values()))
    cell, rate = (None, 0.0) if name == "none" else ((name[0], name[1]), float(name.split("@")[1]))
    ev = [(events(C.generate(th, cell, rate, 900 + s)[0], 0), events(C.generate(th, cell, rate, 900 + s)[0], 1)) for s in range(8)]
    print(name, "per text, half0 / half1 same-page events:", [(a[0], b[0]) for a, b in ev], " R2:", [(a[2], b[2]) for a, b in ev])
