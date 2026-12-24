"""Are the single-sign sequences (f57v ring, columns on f49v, f66r, f76r, f75v) a key, an index or a text?

HONESTY. The sequences had been read by eye before this file was written, and the repeat on
f49v had been noticed. So the tests are exploratory; nulls and thresholds are fixed here first.

Rival accounts and what each predicts (alpha .01 per test, two-sided where noted):
  INITIAL  column signs are the starts of their lines  -> equality with the line's first glyph above
           chance, or a word-likeness gain when the sign is put before the line's first word (T4)
  VERTICAL a message or normal writing down the column -> sign-to-sign steps look like word-internal or
           word-to-word glyph steps more than the shuffled column does (T7)
  LIST     a sign list with a fixed order (alphabet, key, index letters) -> long repeated runs inside a
           column (T3), the same order shared between pages (T5), and no tie to the lines (T4 null)
  CIPHER ALPHABET for the book -> as LIST, and the ring's signs cover the glyphs of the running text (T2)
  FILLER   signs in no order  -> T3, T4, T5, T7 all null.

T1 f57v ring: share of cells equal to the cell P places on, for every P.
T2 share of running glyphs and of word tokens spelled only with ring signs; same for the 17 commonest glyphs.
T3 longest repeated run (non-overlapping) and count of equal bigram pairs; null: shuffle the column.
   Control: columns made of line-first glyphs of 26 consecutive real lines, and of the first letters of
   lines of natural texts in the same frame (an INITIAL column).
T4 null: shuffle column signs among the lines of the same page. T5 null: reorder the ring's 17 places at random.
"""

import random
import re
from collections import Counter, defaultdict
import json
from math import log

from corpus import DATA, verified
from investigation.common import natural, natural_names, save, voynich

N = 20000
MERGE = {"p": "f", "e": "c", "I": "c", "@192": "r"}  # f/p and I/c swap inside the ring itself; @192 = r is a guess


def signs(raw):
    raw = re.sub(r"<!.*?>|<%>|<\$>", "", raw)
    raw = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", raw)
    return [t for t in re.split(r"[.,\s]", raw) if t]


def records(edition):
    out = defaultdict(list)
    for l in verified(DATA / {"ZL": "ZL3b-n.txt", "IT": "IT2a-n.txt"}[edition]).splitlines():
        m = re.match(r"<([^.>]+)\.(\d+),([^>]+)>\s*(.*)", l)
        if m:
            out[m[1]].append((int(m[2]), m[3], m[4].replace("<->", ".")))
    return out


def norm(t):
    return "@169" if t.startswith("@169") else t.rstrip(";")


def columns(rec):
    """page -> list of (sign, first word of the line it stands beside or None)."""
    out = {}
    for page in ("f49v", "f76r", "f75v"):
        col, pend = [], None
        for _, tag, raw in rec[page]:
            t = signs(raw)
            if "L" in tag and len(t) == 1 and (len(t[0]) == 1 or t[0].startswith("@")):
                pend = norm(t[0])
                col.append([pend, None])
            elif "P" in tag and pend:
                col[-1][1] = t[0]
                pend = None
        out[page] = col
    col = [norm(signs(raw)[0]) for n, tag, raw in rec["f66r"] if 16 <= n <= 49]
    lines = [signs(raw)[0] for n, tag, raw in rec["f66r"] if 50 <= n <= 81]
    skip, first = {18, 26}, iter(lines)  # 34 signs beside 32 lines; my reading of the image leaves out two
    out["f66r"] = [[s, None if i in skip else next(first)] for i, s in enumerate(col)]
    return out


def longest(s):
    best = (0, None)
    for n in range(1, len(s) // 2 + 1):
        seen, hit = {}, None
        for i in range(len(s) - n + 1):
            k = tuple(s[i:i + n])
            if k in seen and i - seen[k] >= n:
                hit = k
            seen.setdefault(k, i)
        if not hit:
            break
        best = (n, hit)
    return best


def bigram_pairs(s):
    return sum(v * (v - 1) // 2 for v in Counter(zip(s, s[1:])).values())


def perm(stat, seq, rng, n=N):
    obs = stat(seq)
    s, ge, tot = list(seq), 0, 0
    for _ in range(n):
        rng.shuffle(s)
        v = stat(s)
        ge += v >= obs
        tot += v
    return {"observed": obs, "null_mean": round(tot / n, 3), "p_ge": round((ge + 1) / (n + 1), 5)}


def glyphs(w):
    return re.findall(r"@\d+;?|[cs]h|c[ktpf]h|.", w)


def main():
    rng = random.Random(3)
    res = {"tests_tried": 0}
    run = [x for x in voynich("ZL") if x.page not in ("f49v", "f66r", "f76r", "f75v", "f57v")]
    words = [w for x in run for w in x.words]
    freq = Counter(g for w in words for g in glyphs(w))
    for ed in ("ZL", "IT"):
        rec = records(ed)
        ring = [norm(t) for t in signs(next(r for n, _, r in rec["f57v"] if n == 3))]
        print(ed, "ring cells", len(ring), ring)
        L = len(ring)
        lag = {p: sum(a == b for a, b in zip(ring, ring[p:])) / (L - p) for p in range(1, L // 2 + 1)}
        top = sorted(lag, key=lag.get, reverse=True)[:4]
        by = [Counter(ring[i:68:17]) for i in range(17)]
        res[f"T1_{ed}"] = {"cells": L, "best_lags": {p: round(lag[p], 3) for p in top},
                           "median_lag": round(sorted(lag.values())[len(lag) // 2], 3),
                           "places_that_vary": {i + 1: dict(c) for i, c in enumerate(by) if len(c) > 1}}
        cols = columns(rec)
        for page, col in cols.items():
            s = [a for a, _ in col]
            print(ed, page, len(s), " ".join(s))
            m = [MERGE.get(a, a) for a in s]
            for label, q in (("strict", s), ("merged", m)):
                r = perm(lambda z: longest(z)[0], q, rng, 4000)
                r["run"] = " ".join(longest(q)[1] or ())
                res.setdefault(f"T3_{ed}", {})[f"{page}_{label}"] = {"longest": r, "bigrams": perm(bigram_pairs, q, rng, 4000)}
        # T4
        eqs, table = {}, Counter((a.words[i][-1], glyphs(a.words[i + 1])[0]) for a in run for i in range(len(a.words) - 1))
        lasts, firsts = Counter(), Counter()
        for (a, b), v in table.items():
            lasts[a] += v
            firsts[b] += v
        T = sum(table.values())
        vocab = Counter(words)

        def edge(a, w):
            b = glyphs(w)[0]
            return log((table[a, b] + 0.5) * T / ((lasts[a] + 5) * (firsts[b] + 5))) if a in lasts else 0

        pairs = {p: [(a, w) for a, w in c if w] for p, c in cols.items()}
        stats = {"equal_first_glyph": lambda a, w: glyphs(w)[0] == a, "edge_rule": edge,
                 "sign_plus_word_attested": lambda a, w: vocab[a + w] > 0}
        for name, f in stats.items():
            def total(shuffled):
                t = 0
                for p in pairs:
                    a = [x for x, _ in pairs[p]]
                    if shuffled:
                        rng.shuffle(a)
                    t += sum(f(x, w) for x, (_, w) in zip(a, pairs[p]))
                return t
            obs = total(False)
            null = [total(True) for _ in range(4000)]
            res.setdefault(f"T4_{ed}", {})[name] = {
                "lines": sum(map(len, pairs.values())), "observed": round(obs, 2), "null_mean": round(sum(null) / len(null), 2),
                "p_ge": round((1 + sum(v >= obs for v in null)) / 4001, 4), "p_le": round((1 + sum(v <= obs for v in null)) / 4001, 4)}
        # T5: order of the ring in the columns
        cyc = [by[i].most_common(1)[0][0] for i in range(17)]
        for label, mp in (("strict", {}), ("merged", MERGE)):
            C = [mp.get(a, a) for a in cyc]
            for page in ("f49v", "f66r", "f76r"):
                s = [mp.get(a, a) for a, _ in cols[page]]
                steps = [(a, b) for a, b in zip(s, s[1:])]

                def follow(order, d):
                    nxt = {(order[i], order[(i + k) % 17]) for i in range(17) for k in range(1, d + 1)}
                    return sum(x in nxt for x in steps), len({x for x in steps if x in nxt})
                for d in (1, 3):
                    obs, kinds = follow(C, d)
                    null = []
                    for _ in range(4000):
                        c = C[:]
                        rng.shuffle(c)
                        null.append(follow(c, d)[1])
                    res.setdefault(f"T5_{ed}", {})[f"{page}_{label}_within{d}"] = {
                        "steps": obs, "distinct": kinds, "null_distinct": round(sum(null) / 4000, 2),
                        "p_ge": round((1 + sum(v >= kinds for v in null)) / 4001, 4)}
            # shared bigrams between pages
            a, b = ([mp.get(x, x) for x, _ in cols[p]] for p in ("f49v", "f66r"))
            sh = lambda z: len(set(zip(a, a[1:])) & set(zip(z, z[1:])))
            res[f"T5_{ed}"][f"f49v_f66r_shared_bigrams_{label}"] = perm(sh, b, rng, 4000)
            res[f"T5_{ed}"][f"f49v_f66r_shared_bigrams_{label}"]["which"] = sorted(" ".join(x) for x in set(zip(a, a[1:])) & set(zip(b, b[1:])))
        # T7: vertical reading, word-internal glyph steps and word-to-word steps
        inner = Counter(x for w in words for x in zip(glyphs(w), glyphs(w)[1:]))
        n1, n2 = Counter(), Counter()
        for (x, y), v in inner.items():
            n1[x] += v
            n2[y] += v
        S = sum(inner.values())
        for page in ("f49v", "f66r", "f76r"):
            s = [a for a, _ in cols[page]]
            f = lambda z: sum(log((inner[x, y] + 0.5) * S / ((n1[x] + 5) * (n2[y] + 5))) for x, y in zip(z, z[1:]) if x in n1 and y in n2)
            res.setdefault(f"T7_{ed}", {})[page] = perm(f, s, rng, 4000)
        if ed == "ZL":
            use = set(ring) - {"@169", "@170", "@171", "@172"}
            top17 = {g for g, _ in freq.most_common(17)}
            cover = lambda S: (round(sum(v for g, v in freq.items() if g in S) / sum(freq.values()), 3),
                               round(sum(all(g in S for g in glyphs(w)) for w in words) / len(words), 3))
            res["T2"] = {"ring_glyph_share, word_share": cover(use), "with c as e": cover(use | {"e"}), "top17": cover(top17),
                         "missing_common": [g for g, _ in freq.most_common(17) if g not in use],
                         "ring_signs_in_running_text": {g: sum(w.count(g) for w in words) for g in ("v", "x", "@169", "@170", "@171", "@172", "f", "m")},
                         "glyphs": sum(freq.values()), "words": len(words)}
            colf = Counter(a for p in cols for a, _ in cols[p])
            first = Counter(glyphs(x.words[0])[0] for x in run)
            single = Counter(w for w in words if len(glyphs(w)) == 1)
            res["T6_counts"] = {"columns_together": dict(colf.most_common()), "line_first": dict(first.most_common(12)), "single_glyph_words": dict(single.most_common(12)), "all": dict(freq.most_common(17))}
    # T3 controls
    rows, k = [], 0
    ctl = {"voynich_line_first": [glyphs(x.words[0])[0] for x in run]}
    for n in natural_names():
        ctl[n] = [x.words[0][0] for x in natural(n)]
    out = {}
    for n, s in ctl.items():
        v = [longest(s[i:i + 26])[0] for i in range(0, len(s) - 26, 26)]
        out[n] = {"columns": len(v), "max": max(v), "share_ge5": round(sum(x >= 5 for x in v) / len(v), 4)}
    res["T3_controls_initial_columns"] = {"voynich_line_first": out["voynich_line_first"], "natural_max": max(o["max"] for n, o in out.items() if n[0] != "v" or n == "x"), "natural_columns": sum(o["columns"] for n, o in out.items() if n != "voynich_line_first"), "natural_share_ge5_max": max(o["share_ge5"] for n, o in out.items() if n != "voynich_line_first")}
    # T8 where the rare signs live; order of the f57v inner line against the ring; f116v words
    loc = Counter()
    for ed in ("ZL",):
        for page, rows in records(ed).items():
            for n, tag, raw in rows:
                kind = "key" if (page, n) in {("f57v", 3), ("f57v", 5)} or page in ("f49v", "f66r", "f76r", "f75v") and "L" in tag and len(signs(raw)) == 1 else tag[1]
                for t in signs(raw):
                    for g in ("v", "x", "@169", "@170", "@171", "@172", "@140", "@164", "@192", "@195"):
                        loc[g, kind] += len(re.findall(re.escape(g) + (";" if g[0] == "@" else ""), t + (";" if g[0] == "@" and t.startswith(g) and not t.endswith(";") else "")))
    res["T8_rare_sign_loci_ZL"] = {g: {k: v for (h, k), v in loc.items() if h == g and v} for g in ("v", "x", "@169", "@170", "@171", "@172", "@140", "@164", "@192", "@195")}
    inner = [norm(t) for t in signs(next(r for n, _, r in records("ZL")["f57v"] if n == 5))]
    ring = [norm(t) for t in signs(next(r for n, _, r in records("ZL")["f57v"] if n == 3))][:17]
    pos = {g: i for i, g in enumerate(ring)}
    seq = [pos[g] for g in inner if g in pos]
    conc = lambda z: sum((a < b) - (a > b) for i, a in enumerate(z) for b in z[i + 1:])
    res["T8_f57v_inner_vs_ring"] = {"inner_signs_in_ring": len(seq), "inner_tokens": len(inner), "positions": seq, **perm(conc, seq, rng, 20000)}
    allw = Counter(w for x in voynich("ZL") for w in x.words)
    res["T8_f116v_words_in_text"] = {w: allw[w] for w in ("oror", "aror", "sheey", "arar", "orar")}
    res["tests_tried"] = sum(json.dumps(v).count("p_ge") for v in res.values() if isinstance(v, dict))
    save("r3_gaps_keys", res)
    pass
    print(json.dumps(res, indent=0, ensure_ascii=False))


if __name__ == "__main__":
    main()
