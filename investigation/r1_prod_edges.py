"""Was a fixed stream of words poured into the lines, or was each line composed to fit?

Every line is cut into segments at drawing gaps. Word boundaries are of three
kinds: interior space, drawing gap, line break inside a paragraph.
Predictions, fixed before running.
 1 carry: strength of last-glyph / first-glyph dependence between neighbours, as a
      fraction of its interior value, position habits removed by re-pairing words
      of the same boundary kind inside the same quire/variety/hand.
      Fixed stream, N or C (and T read across a page): about 1 at gaps and breaks.
      Lines composed as units, S or G restarting at each line: near 0 at breaks.
 2 edges: a margin falls inside long words more often. For ANY fixed stream, strict
      or rounded to the nearest word, first-word excess + last-word excess equals
      Var(l)/E(l+1), l = word length. Fitting words to the space gives less.
 3 slope: line width regressed on length of the NEXT line's first word. A strict
      margin and fixed stream give about -0.5 whatever the noise in the margin.
      A writer who rounds, hyphenates or chooses a fitting word gives about 0.
 4 final m (known line-end sign): enriched before gaps too if it marks lack of space.
Controls are poured into the same segments, so drawings are in the same places.
"""

from collections import Counter, defaultdict

import warnings

import numpy as np

from corpus import DATA, parse, verified
from investigation import common as c
from investigation.r1_prod_vertical import timm_native

warnings.filterwarnings("ignore", "All-NaN")
KINDS = ["interior", "gap", "break"]


def segments(edition):
    """Line records per segment. meta gains edge = kind of boundary at the right end."""
    meta, rows = parse(verified(DATA / {"ZL": "ZL3b-n.txt", "IT": "IT2a-n.txt"}[edition]))
    out, para, prev = [], 0, None
    for r in rows:
        if not r.words:
            continue
        if prev is None or r.start or prev.end or prev.page != r.page:
            para += 1
            if out:
                out[-1].meta["edge"] = "end"
        parts = [p for p in r.parts if p]
        for i, p in enumerate(parts):
            edge = "gap" if i < len(parts) - 1 else "break"
            out.append(c.Line(r.page, para, p, i == 0, i == len(parts) - 1, {**meta[r.page], "edge": edge}, not r.dropped))
        prev = r
    out[-1].meta["edge"] = "end"
    return out


def as_segments(lines):
    out = []
    for i, x in enumerate(lines):
        last = i == len(lines) - 1 or lines[i + 1].para != x.para
        out.append(c.Line(x.page, x.para, x.words, True, True, {**x.meta, "edge": "end" if last else "break"}, x.clean))
    return out


def boundaries(segs):
    """kind -> list of (page, stratum, left word, right word)."""
    out = {k: [] for k in KINDS}
    for i, x in enumerate(segs):
        s = (x.meta.get("Q"), x.meta.get("L"), x.meta.get("H"))
        if x.clean:
            # skip the segment's own first and last words, which carry edge habits
            out["interior"] += [(x.page, s, a, b) for a, b in zip(x.words[1:-1], x.words[2:-1])]
        if x.meta["edge"] != "end" and i + 1 < len(segs) and x.clean and segs[i + 1].clean and segs[i + 1].page == x.page:
            out[x.meta["edge"]].append((x.page, s, x.words[-1], segs[i + 1].words[0]))
    return out


def carry(bounds, B=400, seed=2):
    """Mean cross-fitted association score minus its re-pairing expectation, by kind."""
    pages = sorted({p for v in bounds.values() for p, *_ in v})
    fold = {p: i % 4 for i, p in enumerate(pages)}
    group = lambda s: s[1] or "-"
    count = defaultdict(Counter)
    for p, s, a, b in bounds["interior"]:
        count[fold[p], group(s)][a[-1], b[0]] += 1
    lefts, rights = sorted({k[0] for q in count.values() for k in q}), sorted({k[1] for q in count.values() for k in q})
    il, ir = {x: i for i, x in enumerate(lefts)}, {x: i for i, x in enumerate(rights)}
    raw = defaultdict(lambda: np.zeros((len(lefts), len(rights))))
    for (f, g), q in count.items():
        for (a, b), n in q.items():
            for h in range(4):
                if h != f:
                    raw[h, g][il[a], ir[b]] += n
    score = {}
    for k, t in raw.items():
        e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
        score[k] = np.log((t + 1) / (e + 1))
    per = {}
    for kind, v in bounds.items():
        cells = defaultdict(list)
        for p, s, a, b in v:
            if a[-1] in il and b[0] in ir and (fold[p], group(s)) in score:
                cells[s].append((p, il[a[-1]], ir[b[0]]))
        d = defaultdict(lambda: [0.0, 0])
        for s, z in cells.items():
            if len(z) < 4:
                continue
            L, R = np.array([x[1] for x in z]), np.array([x[2] for x in z])
            for f in range(4):
                at = [i for i, x in enumerate(z) if fold[x[0]] == f]
                if not at:
                    continue
                M = score[f, group(s)]
                null = M[np.ix_(L[at], R)].mean(1)
                for i, m in zip(at, null):
                    d[z[i][0]][0] += M[L[i], R[i]] - m
                    d[z[i][0]][1] += 1
        per[kind] = d
    rng = np.random.default_rng(seed)
    A = {k: np.array([per[k].get(p, [0, 0]) for p in pages]) for k in KINDS}
    w = np.vstack([np.ones(len(pages)), rng.multinomial(len(pages), np.ones(len(pages)) / len(pages), B)])
    with np.errstate(all="ignore"):
        m = {k: (w @ A[k][:, 0]) / (w @ A[k][:, 1]) for k in KINDS}
        out = {k: [round(float(m[k][0]), 4), *np.nanpercentile(m[k][1:], [2.5, 97.5]).round(4).tolist(), int(A[k][:, 1].sum())] for k in KINDS}
        for k in ("gap", "break"):
            z = m[k] / m["interior"]
            out[k + "_ratio"] = [round(float(z[0]), 3), *np.nanpercentile(z[1:], [2.5, 97.5]).round(3).tolist()]
    return out


def edges(segs, B=400, seed=4):
    """First + last word length excess at gaps and breaks over the fixed-stream value."""
    pages = sorted({x.page for x in segs})
    ix = {p: i for i, p in enumerate(pages)}
    # columns: n, sum, for interior, and before/after gap and break; plus interior squares
    T = np.zeros((len(pages), 11))
    for i, x in enumerate(segs):
        if not x.clean:
            continue
        p = ix[x.page]
        for w in x.words[1:-1]:
            T[p, 0] += 1; T[p, 1] += len(w); T[p, 2] += len(w) ** 2
        if x.meta["edge"] in ("gap", "break") and i + 1 < len(segs) and segs[i + 1].clean:
            o = 3 if x.meta["edge"] == "gap" else 7
            T[p, o] += 1; T[p, o + 1] += len(x.words[-1]); T[p, o + 2] += 1; T[p, o + 3] += len(segs[i + 1].words[0])
    rng = np.random.default_rng(seed)
    w = np.vstack([np.ones(len(pages)), rng.multinomial(len(pages), np.ones(len(pages)) / len(pages), B)]) @ T
    with np.errstate(all="ignore"):
        mean = w[:, 1] / w[:, 0]
        expect = (w[:, 2] / w[:, 0] - mean**2) / (mean + 1)
        out = {"expected": [round(float(expect[0]), 3)]}
        for k, o in (("gap", 3), ("break", 7)):
            last, first = w[:, o + 1] / w[:, o] - mean, w[:, o + 3] / w[:, o + 2] - mean
            for n, z in (("last", last), ("first", first), ("share", (last + first) / expect)):
                out[f"{k}_{n}"] = [round(float(z[0]), 3), *np.nanpercentile(z[1:], [2.5, 97.5]).round(3).tolist()]
    return out


def slope(segs, B=400, seed=6):
    """Width of a gap-free, non-final line on the next line's first-word length, within page."""
    data = defaultdict(list)
    for i, x in enumerate(segs[:-1]):
        y = segs[i + 1]
        if x.clean and y.clean and x.start and x.end and x.meta["edge"] == "break" and y.page == x.page and y.para == x.para:
            data[x.page].append((sum(map(len, x.words)) + len(x.words) - 1, len(y.words[0])))
    S = []
    for v in data.values():
        if len(v) >= 4:
            a = np.array(v, float)
            med = np.median(a[:, 0])
            a = a[abs(a[:, 0] - med) < 0.25 * med]
            if len(a) >= 4:
                a -= a.mean(0)
                S.append(((a[:, 0] * a[:, 1]).sum(), (a[:, 1] ** 2).sum(), (a[:, 0] ** 2).sum(), len(a)))
    S = np.array(S)
    rng = np.random.default_rng(seed)
    w = np.vstack([np.ones(len(S)), rng.multinomial(len(S), np.ones(len(S)) / len(S), B)]) @ S
    z = w[:, 0] / w[:, 1]
    return {"slope": [round(float(z[0]), 3), *np.percentile(z[1:], [2.5, 97.5]).round(3).tolist()], "lines": int(S[:, 3].sum()), "sd_width": round(float(np.sqrt(S[:, 2].sum() / S[:, 3].sum())), 2)}


def finals(segs, sign="m"):
    n, h = Counter(), Counter()
    for x in segs:
        for w in x.words[:-1]:
            n["interior"] += 1; h["interior"] += w[-1] == sign
        n[x.meta["edge"]] += 1; h[x.meta["edge"]] += x.words[-1][-1] == sign
    return {k: [round(h[k] / max(n[k], 1), 4), h[k], n[k]] for k in ("interior", "gap", "break", "end")}


def go(res, name, segs):
    b = boundaries(segs)
    r = {"carry": carry(b), "edges": edges(segs), **slope(segs)}
    res[name] = r
    k, e = r["carry"], r["edges"]
    print(f"{name:20s} int {k['interior'][0]:.3f} gap {k['gap_ratio']} brk {k['break_ratio']} | exp {e['expected'][0]} gap {e['gap_share']} brk last {e['break_last'][0]} first {e['break_first'][0]} share {e['break_share']} | slope {r['slope']} n={r['lines']} sd {r['sd_width']}", flush=True)


def main():
    res = {}
    frames = {ed: segments(ed) for ed in ("ZL", "IT")}
    for ed, f in frames.items():
        go(res, ed, f)
        res[ed]["final_m"] = finals(f); print("   final m", res[ed]["final_m"])
        for tag, t in {"A": lambda m: m.get("L") == "A", "B": lambda m: m.get("L") == "B", "B_bio": lambda m: m.get("L") == "B" and m["I"] == "B", "B_stars": lambda m: m.get("L") == "B" and m["I"] == "S", "B_herbal": lambda m: m.get("L") == "B" and m["I"] == "H", "A_herbal": lambda m: m.get("L") == "A" and m["I"] == "H"}.items():
            sub = [x for x in f if t(x.meta)]
            go(res, f"{ed}_{tag}", sub)
            res[f"{ed}_{tag}"]["final_m"] = finals(sub); print("   final m", res[f"{ed}_{tag}"]["final_m"])
    go(res, "timm_native", as_segments(timm_native()))
    for g in ("v12", "v13"):
        go(res, g, as_segments(c.generated(g)))
    f = frames["ZL"]
    go(res, "naibbe", c.wrap(c._generated("naibbe_pliny").split(), f))
    for n in c.natural_names():
        if n != "nah_nican":
            segs = c.wrap(c.tokens(c.natural_text(n)), f)
            for x, y in zip(segs, f):
                x.clean = y.clean
            go(res, n, segs)
    c.save("r1_prod_edges", res)


if __name__ == "__main__":
    main()
