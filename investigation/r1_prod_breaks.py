"""Three ways a fixed stream could still hide behind the lost dependence at breaks and gaps.

r1_prod_edges found almost no neighbour dependence across line breaks and drawing
gaps. Before calling lines separately composed, test the escapes.
 a  Edge editing: signs added or changed at line edges mask a continuous stream.
    Then words NOT at the edge keep their dependence across the break: the
    last-but-one word with the second word of the next line (three apart) keeps
    the interior value for three apart. Total variation (TV) between edge and
    interior glyph distributions bounds the edited share from below.
 b  Split words: pieces of one word either side of a gap or break. Then joining
    them gives real words more often than re-paired pieces do.
 c  Rounding or cramming at the margin (greedy control assumed a strict margin).
    Control: natural texts poured with nearest-word rounding, and with words cut
    at the exact margin.
Fixed streams (N, C): escape a, b or c must succeed. Composed lines (S, G, or a
message arranged line by line): all fail.
"""

from collections import Counter, defaultdict

import numpy as np

from investigation import common as c
from investigation.r1_prod_edges import as_segments, boundaries, carry, edges, segments, slope


def skip(segs, lag):
    """Boundary records for words `lag` apart. For breaks/gaps both edge words are skipped at lag 3."""
    out = {"interior": [], "gap": [], "break": []}
    for i, x in enumerate(segs):
        s = (x.meta.get("Q"), x.meta.get("L"), x.meta.get("H"))
        if x.clean:
            w = x.words[1:-1]
            out["interior"] += [(x.page, s, a, b) for a, b in zip(w, w[lag:])]
        y = segs[i + 1] if i + 1 < len(segs) else None
        if y and x.meta["edge"] != "end" and x.clean and y.clean and x.page == y.page:
            for back in range(1, lag + 1):
                fwd = lag - back
                if back == 1 and lag == 3 or fwd == 0 and lag == 3:
                    continue  # touches an edge word
                if len(x.words) > back and len(y.words) > fwd + 1:
                    out[x.meta["edge"]].append((x.page, s, x.words[-back], y.words[fwd]))
    return out


def tv(bounds):
    """Total variation from interior, less its expectation for samples of that size."""
    rng = np.random.default_rng(1)
    out = {}
    for side, pick in (("last_glyph", lambda r: r[2][-1]), ("first_glyph", lambda r: r[3][0])):
        base = Counter((r[1][1], pick(r)) for r in bounds["interior"])
        for k in ("gap", "break"):
            tot = n = 0
            for L in {r[1][1] for r in bounds[k]}:
                here = Counter(pick(r) for r in bounds[k] if r[1][1] == L)
                keys = sorted({g for l, g in base if l == L} | set(here))
                p = np.array([base[L, g] for g in keys], float) + 1e-9
                p /= p.sum()
                q = np.array([here[g] for g in keys], float)
                m = int(q.sum())
                noise = np.mean([abs(rng.multinomial(m, p) / m - p).sum() / 2 for _ in range(200)])
                tot += m * (abs(q / m - p).sum() / 2 - noise); n += m
            out[f"{side}_{k}"] = round(float(tot / max(n, 1)), 3)
    return out


def joins(segs, bounds, B=300):
    """How often left+right is a word seen at least 3 times, against re-paired pieces."""
    lex = Counter(w for x in segs for w in x.words)
    rng = np.random.default_rng(2)
    out = {}
    for k in ("interior", "gap", "break"):
        by = defaultdict(list)
        for p, s, a, b in bounds[k]:
            by[s].append((a, b))
        hit = lambda ab: sum(lex[a + b] >= 3 for a, b in ab)
        obs = sum(map(hit, by.values()))
        n = sum(map(len, by.values()))
        null = [sum(hit([(v[i][0], v[j][1]) for i, j in enumerate(rng.permutation(len(v)))]) for v in by.values()) for _ in range(B)]
        out[k] = {"n": n, "rate": round(obs / max(n, 1), 4), "repaired": round(float(np.mean(null)) / max(n, 1), 4), "sd": round(float(np.std(null)) / max(n, 1), 4)}
    return out


def pour(words, frame, mode):
    """Rounding to the nearest word end, or cutting words exactly at the margin."""
    mean = lambda ws: sum(map(len, ws)) / len(ws)
    scale = (mean(words[:40000]) + 1) / (mean([w for x in frame for w in x.words]) + 1)
    out, i, rest = [], 0, None
    for x in frame:
        room = scale * (sum(map(len, x.words)) + len(x.words))
        line, used = [], 0
        while i < len(words):
            w = rest or words[i]
            left = room - used
            if len(w) <= left or not line and mode == "round":
                line.append(w); used += len(w) + 1; i += 1; rest = None
            elif mode == "round":
                if left > len(w) / 2:
                    line.append(w); i += 1
                break
            else:
                cut = int(left)
                if cut >= 2 and len(w) - cut >= 2:
                    line.append(w[:cut]); rest = w[cut:]
                elif not line:
                    line.append(w); i += 1; rest = None
                break
        if not line:
            break
        out.append(c.Line(x.page, x.para, line, x.start, x.end, x.meta, x.clean))
    return out


def qo(bounds):
    out = {}
    for k, v in bounds.items():
        y = [r[3].startswith("qo") for r in v if r[2].endswith("y")]
        z = [r[3].startswith("qo") for r in v if not r[2].endswith("y")]
        out[k] = [round(float(np.mean(y)), 3), len(y), round(float(np.mean(z)), 3), len(z)]
    return out


def after(segs):
    """First-glyph and qo- shares after a gap, after a break and inside, on pages that have gaps."""
    pages = {x.page for x in segs if x.meta["edge"] == "gap"}
    b = boundaries([x for x in segs if x.page in pages])
    out = {}
    for k, v in b.items():
        n = Counter("qo" if r[3].startswith("qo") else r[3][0] for r in v)
        out[k] = {"n": len(v), **{g: round(m / len(v), 3) for g, m in n.most_common(9)}, "qo": round(n["qo"] / len(v), 3)}
    return out


def memory(segs, B=300):
    """Excess of near-identical words (at most one edit) at lags 1-4, over same-page pairs.

    Words at segment edges are dropped, so lag 3 is the first to span a break."""
    from investigation.r1_prod_vertical import edit
    pages = defaultdict(list)
    for x in segs:
        pages[x.page].append(x)
    recs, base = [], []
    rng = np.random.default_rng(3)
    for p, ls in enumerate(pages.values()):
        flat = [w for x in ls for w in x.words[1:-1]]
        if len(flat) < 20:
            continue
        i, j = rng.integers(len(flat), size=(2, 6 * len(flat)))
        base += [(p, 0, 0, flat[a], flat[b]) for a, b in zip(i, j) if a != b]
        for a, x in enumerate(ls):
            w = x.words
            for lag in (1, 2, 3, 4):
                recs += [(p, 1, lag, s, t) for s, t in zip(w[1:-1], w[1 + lag:-1])]
                if x.meta["edge"] == "break" and a + 1 < len(ls):
                    y = ls[a + 1].words
                    recs += [(p, 2, lag, w[-k], y[lag - k]) for k in range(2, lag) if len(w) > k and len(y) > lag - k + 1]
    allr = recs + base
    d = edit([r[3] for r in allr], [r[4] for r in allr]) <= 1
    P, K, G = (np.array([r[i] for r in allr]) for i in range(3))
    n = P.max() + 1
    boot = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, B)])
    tab = lambda m: (boot @ np.bincount(P[m], d[m], n)) / (boot @ np.bincount(P[m], None, n))
    b0 = tab(K == 0)
    out = {"same_page": round(float(b0[0]), 4)}
    for k, name in ((1, "inside"), (2, "across_break")):
        for lag in (1, 2, 3, 4):
            m = (K == k) & (G == lag)
            if m.sum() > 200:
                z = tab(m) - b0
                out[f"{name}_lag{lag}"] = [round(float(z[0]), 4), *np.percentile(z[1:], [2.5, 97.5]).round(4).tolist(), int(m.sum())]
    return out


def main():
    res = {}
    f = segments("ZL")
    for ed in ("ZL", "IT"):
        segs = segments(ed)
        b = boundaries(segs)
        r = res[ed] = {"tv": tv(b), "joins": joins(segs, b), "qo_after_y_vs_not": qo(b), "edges": edges(segs), "after": after(segs), "memory": memory(segs)}
        for lag in (2, 3):
            r[f"lag{lag}"] = carry(skip(segs, lag))
        for k, v in r.items():
            print(ed, k, v, flush=True)
        for L in "AB":
            s = [x for x in segs if x.meta.get("L") == L]
            res[f"{ed}_{L}"] = {"lag3": carry(skip(s, 3)), "tv": tv(boundaries(s)), "qo": qo(boundaries(s))}
            print(ed, L, res[f"{ed}_{L}"], flush=True)
    for g in ("v12", "v13"):
        res[g] = {"memory": memory(as_segments(c.generated(g)))}; print(g, res[g], flush=True)
    keep = ("tl_nt", "cu_marianus", "la_apicius_recipes", "la_macer_herbal", "zh_pinyin_matthew", "en_culpeper_herbal", "it_dante", "ar_quran")
    for n in keep:
        ws = c.tokens(c.natural_text(n))
        r = res[n] = {}
        for mode in ("strict", "round", "cut"):
            segs = c.wrap(ws, f) if mode == "strict" else pour(ws, f, mode)
            for x, y in zip(segs, f):
                x.clean = y.clean
            b = boundaries(segs)
            k, e = carry(b, 50), edges(segs, 50)
            r[mode] = {"gap_ratio": k["gap_ratio"], "break_ratio": k["break_ratio"], "break_share": e["break_share"], "gap_share": e["gap_share"], "slope": slope(segs, 50)["slope"], "joins": joins(segs, b, 50)["break"]}
            if mode == "strict":
                r["memory"] = memory(segs, 50); print(n, r["memory"])
                q = carry(skip(segs, 3), 50)
                r["lag3"] = {"interior": q["interior"], "break": q["break"], "gap": q["gap"]}
            print(n, mode, {a: (z[0] if isinstance(z, list) else z) for a, z in r[mode].items()}, r.get("lag3") if mode == "strict" else "", flush=True)
    c.save("r1_prod_breaks", res)


if __name__ == "__main__":
    main()
