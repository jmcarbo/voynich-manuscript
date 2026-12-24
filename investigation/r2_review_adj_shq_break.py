"""Adjudicator check (remaining item of edge and transfer): does the sh- -> q- habit cross line breaks?
Odds ratio OR = odds(next word starts q | previous starts sh) / odds(next starts q | previous starts neither sh nor q),
within lines (interior pairs) and across line breaks (last word of a line -> first word of the next line, same
paragraph and page, both lines clean). Reverse q -> sh given too. Bootstrap CI over pages. Hands as blocks A1, B2, B3.
A continuous stream (message written straight through) predicts similar OR across breaks; a habit restarted at
each line predicts OR near 1 across breaks. Run: python -m investigation.r2_review_adj_shq_break"""
from collections import defaultdict
import numpy as np
from investigation.common import voynich

def first(w): return "sh" if w.startswith("sh") else "q" if w.startswith("q") else "ch" if w.startswith("ch") else "o"

def table(pairs):
    t = np.zeros((3, 2))
    for a, b in pairs:
        r = 0 if a == "sh" else 1 if a == "q" else 2
        t[r, int(b == "q")] += 1
    return t

def table_rev(pairs):
    t = np.zeros((3, 2))
    for a, b in pairs:
        r = 0 if a == "q" else 1 if a == "sh" else 2
        t[r, int(b == "sh")] += 1
    return t

orr = lambda t: ((t[0, 1] + .5) / (t[0, 0] + .5)) / ((t[2, 1] + .5) / (t[2, 0] + .5))
rng = np.random.default_rng(3)
for ed in ("ZL", "IT"):
    for blk, where in (("B (hands 2,3)", dict(L="B")), ("A1", dict(L="A", H="1"))):
        L = voynich(ed, **where)
        within, across = defaultdict(list), defaultdict(list)
        for x, y in zip(L, L[1:]):
            if x.clean and len(x.words) >= 3:
                within[x.page] += [(first(a), first(b)) for a, b in zip(x.words[1:-2], x.words[2:-1])]
            if x.clean and y.clean and x.page == y.page and x.para == y.para and x.words and y.words:
                across[x.page].append((first(x.words[-1]), first(y.words[0])))
        if L and L[-1].clean and len(L[-1].words) >= 3:
            pass
        pg = sorted(set(within) | set(across))
        out = []
        for nm, d in (("within", within), ("across", across)):
            for f, lab in ((table, "sh>q"), (table_rev, "q>sh")):
                allp = [p for k in pg for p in d.get(k, [])]
                t = f(allp); o = orr(t)
                bs = []
                for _ in range(400):
                    s = rng.choice(len(pg), len(pg)); bs.append(orr(f([p for i in s for p in d.get(pg[i], [])])))
                out.append(f"{nm} {lab} OR {o:.2f} [{np.percentile(bs, 2.5):.2f},{np.percentile(bs, 97.5):.2f}] n_prev={int(t[0].sum())} n_next_target={int(t[:,1].sum())}")
        print(ed, blk, "\n   " + "\n   ".join(out))
