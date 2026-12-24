"""Follow-ups to r3_breaks_cross. Written after its result (Rule 2 absent at line breaks) was known.

A ESCAPES. Could a straight-through stream still hide behind the break? If line-edge words are fillers added to a stream,
  the stream's neighbours are (last but one, first), (last, second) or (last but one, second) of the next line; if lines are
  read in another order, they are (last, last), (first, first) or (first, last), in either direction. Statistic: LLR of the
  within-line odds ratio against 1 (sh- against rest, block x last glyph), decision by the simulated distribution of LLR
  under both values, given the margins. PREDICTION: all prefer 1. Reference: lag 2 and 3 inside lines.
B PLACE. Odds ratio by place of the pair in the line; likelihood-ratio test of one common value. No prediction.
C WORDS. Tail version (shX against chX, same X, stratum block x X). Leave out the biggest contributors; rare words only
  (each word seen at most 3 times); rare q- words only. A stored-phrase habit dies without its few phrases; a glyph-level
  rule keeps its odds ratio. PREDICTION: glyph level. Heterogeneity between X by likelihood ratio, calibrated by simulation.
D SIGN. sh inside the word (dshedy against dchedy) instead of at its start: is the sign or its place what matters?
Run: python -m investigation.r3_breaks_anatomy
"""
import json
from collections import Counter, defaultdict

import numpy as np

from investigation import r3_breaks_lib as B
from investigation.common import save

REST = [c for c in B.CLASSES if c not in ("sh", "q")]
rng = np.random.default_rng(3)


def lines(rs):
    """Consecutive line pairs inside a paragraph."""
    for r, q in zip(rs, rs[1:]):
        if q.page == r.page and q.index == r.index + 1 and "=" not in q.tag[0] + r.tag[0] and not (r.end or q.start):
            yield r, q, [w for p in r.parts for w in p], [w for p in q.parts for w in p]


def P(r, a, b, **k):
    return B.Pair("x", a, b, r.block, r.sheet, r.page, k.get("pos", 0), k.get("left", 0), 0)


st = lambda p: (p.block, B.last(p.a))


def draw(T, psi, n=400):
    """Simulated LLR(within value against 1) for tables with these margins at odds ratio psi."""
    out = np.zeros(n)
    for t in T.values():
        r1, r0, c = t[1].sum(), t[0].sum(), t[:, 1].sum(); k = np.arange(max(0, c - r0), min(c, r1) + 1)
        if len(k) < 2:
            continue
        lw = np.array([B.logp({0: np.array([[r0 - c + x, c - x], [r1 - x, x]])}, [1.0])[0] for x in k])
        p = np.exp(lw + k * np.log(psi)); p /= p.sum()
        q = lw + k * np.log(PSI); f = q - np.log(np.exp(q).sum()) - lw + np.log(np.exp(lw).sum())
        out += f[rng.choice(len(k), n, p=p)]
    return out


def report(ps, **kw):
    T = B.tables(ps, st, two=REST, **kw); m = B.mh(T)
    a, b = B.logp(T, [PSI, 1.0]); L = float(a - b); s, r = draw(T, PSI), draw(T, 1.0)
    return {"OR": B.cond(T), "obs": int(m["obs"]), "exp": round(float(m["exp"]), 1), "LLR": round(L, 2),
            "p if stream (LLR this low)": round(float((s <= L).mean()), 3), "p if none (LLR this high)": round(float((r >= L).mean()), 3)}


def common(Ts):
    """LR test that several sets of tables share one odds ratio."""
    ls = np.array([B.logp(T, B.GRID) for T in Ts]); tot = ls.sum(0)
    return 2 * float(ls.max(1).sum() - tot.max())


def main():
    global PSI
    from scipy.stats import chi2
    out = {}
    for ed in ("ZL", "IT"):
        rs = B.rows(ed); W = [p for p in B.pairs(rs) if p.kind == "within"]; o = out[ed] = {}
        PSI = B.cond(B.tables(W, st, two=REST))[0]
        # A
        sets = defaultdict(list)
        for r, q, x, y in lines(rs):
            if len(x) < 4 or len(y) < 4:
                continue
            for n, a, b in (("last>first", x[-1], y[0]), ("last-1>first", x[-2], y[0]), ("last>second", x[-1], y[1]), ("last-1>second", x[-2], y[1]),
                            ("last>next last", x[-1], y[-1]), ("next last>last", y[-1], x[-1]), ("first>next first", x[0], y[0]), ("next first>first", y[0], x[0]),
                            ("first>next last", x[0], y[-1]), ("next last>first", y[-1], x[0]), ("next first>last", y[0], x[-1])):
                if a and b:
                    sets[n].append(P(r, a, b))
        for r in rs:
            for s in r.parts:
                for g in (2, 3):
                    for a, b in zip(s, s[g:]):
                        if a and b: sets[f"inside lag {g}"].append(P(r, a, b))
        o["escapes"] = {k: report(v) for k, v in sets.items()}
        # B
        bins = {"pair 1-2": lambda p: p.pos == 0, "2-3": lambda p: p.pos == 1, "3-4": lambda p: p.pos == 2, "4-5": lambda p: p.pos == 3, "5-6": lambda p: p.pos == 4, "6-7": lambda p: p.pos == 5, "7+": lambda p: p.pos > 5}
        ends = {"b is last": lambda p: p.left == 0, "b last but 1": lambda p: p.left == 1, "b last but 2": lambda p: p.left == 2, "earlier": lambda p: p.left > 2}
        for nm, bb in (("place from start", bins), ("place from end", ends)):
            Ts = [B.tables([p for p in W if f(p)], st, two=REST) for f in bb.values()]; x = common(Ts)
            o[nm] = {**{k: B.cond(T) for k, T in zip(bb, Ts)}, "common value: LR, df, p": [round(x, 1), len(Ts) - 1, round(float(chi2.sf(x, len(Ts) - 1)), 4)]}
        Ts = [B.tables([p for p in W if f(p)], st, two=REST) for f in (lambda p: p.pos == 0, lambda p: p.pos > 0)]; x = common(Ts)
        o["first word against later words (chosen after seeing the table above)"] = [B.cond(T) for T in Ts] + [round(x, 1), round(float(chi2.sf(x, 1)), 4)]
        r1 = lambda ps: [np.mean([B.cls(p.b) == "q" for p in ps if (B.last(p.a) == "y") == y]).round(3) for y in (True, False)]
        o["Rule 1 for the first word: share of q- after y, after other; later words"] = [r1([p for p in W if p.pos == 0]), r1([p for p in W if p.pos > 0])]
        # C
        tail = lambda p: p.a[2:]; key = lambda p: (p.block, tail(p))
        F = Counter(w for r in rs for s in r.parts for w in s if w); T = B.tables(W, key)
        ex, per = Counter(), {}
        for (b, x), t in T.items():
            n = t.sum()
            if min(t.sum(0).min(), t.sum(1).min()) > 0: ex[x] += t[1, 1] - t[1].sum() * t[:, 1].sum() / n
        big = [x for x, _ in ex.most_common()]
        for x in big[:10]: per["sh" + x] = [B.cond({k: t for k, t in T.items() if k[1] == x}), round(float(ex[x]), 1)]
        g = {x: {k: t for k, t in T.items() if k[1] == x} for x in ex}; LR = common(list(g.values())); psi = B.cond(T)[0]
        sim = []
        for _ in range(60):
            S = []
            for x in g:
                q = {}
                for k, t in g[x].items():
                    r1, r0, c = t[1].sum(), t[0].sum(), t[:, 1].sum(); j = np.arange(max(0, c - r0), min(c, r1) + 1)
                    if len(j) < 2: continue
                    l = np.array([B.logp({0: np.array([[r0 - c + i, c - i], [r1 - i, i]])}, [1.0])[0] for i in j]) + j * np.log(psi)
                    i = rng.choice(j, p=np.exp(l - l.max()) / np.exp(l - l.max()).sum()); q[k] = np.array([[r0 - c + i, c - i], [r1 - i, i]], float)
                if q: S.append(q)
            sim.append(common(S))
        nq = Counter(p.b for p in W if B.cls(p.a) == "sh" and B.cls(p.b) == "q")
        drop = lambda n, m: B.tables([p for p in W if tail(p) not in big[:n] and p.b not in [w for w, _ in nq.most_common(m)]], key)
        o["words"] = {
            "all tails": B.cond(T), "distinct sh- words before q-": len({p.a for p in W if B.cls(p.a) == "sh" and B.cls(p.b) == "q"}), "distinct q- words after sh-": len(nq), "pairs": sum(nq.values()),
            "commonest pairs": Counter(f"{p.a} {p.b}" for p in W if B.cls(p.a) == "sh" and B.cls(p.b) == "q").most_common(6),
            "top tails [OR, excess]": per, "tails above / below expectation": [sum(v > .05 for v in ex.values()), sum(v < -.05 for v in ex.values())], "share of net excess in top 1, 3, 10 tails": [round(sum(v for _, v in ex.most_common(n)) / sum(ex.values()), 2) for n in (1, 3, 10)],
            "one value for all tails: LR, simulated mean, p": [round(LR, 1), round(float(np.mean(sim)), 1), round(float(np.mean(np.array(sim) >= LR)), 3)],
            "without top 1 / 3 / 5 / 10 tails": [B.cond(drop(n, 0)) for n in (1, 3, 5, 10)], "without top 5 / 10 / 20 q- words": [B.cond(drop(0, n)) for n in (5, 10, 20)], "without top 10 of both": B.cond(drop(10, 10)),
            "sh/ch words seen <=3 times (block x last glyph)": B.cond(B.tables([p for p in W if F[p.a] <= 3], st)), "q- words seen <=3 times only": B.cond(B.tables([p for p in W if B.cls(p.b) != "q" or F[p.b] <= 3], key)),
            "both rare": B.cond(B.tables([p for p in W if F[p.a] <= 3 and (B.cls(p.b) != "q" or F[p.b] <= 3)], st))}
        # D
        inn = defaultdict(lambda: np.zeros((2, 2)))
        for p in W:
            a = p.a[1:] if p.a[0] not in "sc" or p.a[1:2] != "h" else ""
            if ("sh" in a) != ("ch" in a): inn[p.block, p.a[0], p.a.replace("sh", "ch")][int("sh" in a), int(B.cls(p.b) == "q")] += 1
        m = B.mh(inn); o["sh inside the word against ch inside, same word otherwise"] = {"OR": B.cond(inn), "obs": int(m["obs"]), "exp": round(float(m["exp"]), 1), "z": round(float(m["z"]), 1)}
        prev = B.tables(W, lambda p: (p.block, p.b[2:]), side="prev"); o["word BEFORE sh- against before ch- starts q-"] = B.cond(prev)
        for k, v in o.items():
            print(ed, k); [print("    ", a, b) for a, b in v.items()] if isinstance(v, dict) else print("    ", v)
    save("r3_breaks_anatomy", json.loads(json.dumps(out, default=float)))


if __name__ == "__main__":
    main()
