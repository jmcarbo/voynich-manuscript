"""How much shared vocabulary is tied to a page, a leaf, a sheet, or nothing?

Each page is cut into a top and a bottom half. Halves are compared: same page,
other side of the leaf, same sheet face, same sheet other face, facing page of
another sheet, elsewhere in the quire (same Currier variety and hand).
Predictions, fixed before running.
  N or C describing the drawn plant: a page bonus far above the leaf and sheet
      bonus, since each page has its own plant (Macer, one plant a page, shows it).
  N or C, running text on loose sheets: smooth decay page > leaf > face > across.
  S reusing what is in view: page > face > across when the sheet lies flat.
  G, T with drifting habits: small page bonus, plateau across the whole sheet.
Differences get intervals from resampling whole sheets within quires.
"""

from collections import defaultdict

import numpy as np

from investigation import common as c
from investigation.r1_prod_pages import geometry, kernel, relation, sheet_order

REL = ["page", "leaf", "face", "across", "facing", "near", "other"]


def halves(lines, geo, near=True, need=16):
    pages = defaultdict(list)
    for x in lines:
        if x.page in geo:
            pages[x.page] += x.words
    pages = {p: w for p, w in pages.items() if len(w) >= 2 * need}
    index, K = kernel(sorted({w for ws in pages.values() for w in ws}))
    units, F = [], []
    for p, ws in pages.items():
        for h, part in enumerate((ws[: len(ws) // 2], ws[len(ws) // 2:])):
            v = np.zeros(len(index))
            for w in part:
                v[index[w]] += 1 / len(part)
            units.append((p, h)); F.append(v)
    F = np.array(F)
    return units, F @ (K @ F.T) if near else F @ F.T


def rows(units, S, geo):
    """(relation, sheet key, sheet key, similarity relative to stratum mean)."""
    strata = defaultdict(list)
    for i, (p, _) in enumerate(units):
        strata[geo[p][0]].append(i)
    out = []
    for s, v in strata.items():
        if len({geo[units[i][0]][1] for i in v}) < 2:
            continue
        ps = [(i, j) for a, i in enumerate(v) for j in v[a + 1:]]
        mean = np.mean([S[i, j] for i, j in ps if units[i][0] != units[j][0]])
        for i, j in ps:
            p, q = units[i][0], units[j][0]
            r = "page" if p == q else relation(geo[p], geo[q])
            if r != "centre":
                out.append((r, (s, geo[p][1]), (s, geo[q][1]), S[i, j] / mean))
    return out


def summary(data, B=1000, seed=5):
    sheets = sorted({x[1] for x in data} | {x[2] for x in data})
    ix = {s: i for i, s in enumerate(sheets)}
    a, b = np.array([ix[x[1]] for x in data]), np.array([ix[x[2]] for x in data])
    r = np.array([REL.index(x[0]) for x in data])
    v = np.array([x[3] for x in data])
    quire = defaultdict(list)
    for s, i in ix.items():
        quire[s[0]].append(i)
    rng = np.random.default_rng(seed)
    def means(w):
        ww = np.where(a == b, w[a], w[a] * w[b])
        return np.bincount(r, ww * v, len(REL)) / np.maximum(np.bincount(r, ww, len(REL)), 1e-9)
    est = means(np.ones(len(sheets)))
    boots = []
    for _ in range(B):
        w = np.zeros(len(sheets))
        for g in quire.values():
            np.add.at(w, rng.choice(g, len(g)), 1)
        boots.append(means(w))
    boots = np.array(boots)
    ci = lambda z: [round(float(q), 3) for q in np.percentile(z, [2.5, 97.5])]
    k = {n: i for i, n in enumerate(REL)}
    diffs = {"page-leaf": ("page", "leaf"), "leaf-face": ("leaf", "face"), "face-across": ("face", "across"),
             "across-facing": ("across", "facing"), "face-facing": ("face", "facing"), "facing-other": ("facing", "other"), "near-other": ("near", "other")}
    return {"mean": {n: round(float(est[i]), 3) for n, i in k.items()},
            **{d: [round(float(est[k[x]] - est[k[y]]), 3), *ci(boots[:, k[x]] - boots[:, k[y]])] for d, (x, y) in diffs.items()}}


def macer_pages(frame):
    """Macer Floridus with one plant per page: each page draws from its own plant only."""
    plants = [c.tokens(t) for t in c.macer().values()]
    need = defaultdict(int)
    for x in frame:
        need[x.page] += len(x.words)
    out, i = [], 0
    for p in need:
        while len(plants[i % len(plants)]) < 40:
            i += 1
        ws = plants[i % len(plants)][: need[p]]
        i += 1
        sample = next(x for x in frame if x.page == p)
        out.append(c.Line(p, i, ws, True, True, sample.meta))
    return out


def main():
    res, book = {}, c.voynich()
    geo = geometry(book)
    herbal = {p: g for p, g in geo.items() if g[0][1:] == ("A", "1") and g[0][0] in "ABCDEFG"}
    text = {p: g for p, g in geo.items() if g[0][0] in "MT"}
    def go(name, lines, g, B=1000):
        res[name] = summary(rows(*halves(lines, g), g), B)
        print(f"{name:28s}", res[name]["mean"], {k: v for k, v in res[name].items() if k != "mean"}, flush=True)
    for ed in ("ZL", "IT"):
        for tag, g in (("all", geo), ("herbalA", herbal), ("bio+stars", text)):
            go(f"{ed}_{tag}", c.voynich(ed), g)
    go("macer_plant_per_page", macer_pages([x for x in book if x.page in herbal]), herbal, 200)
    for g in ("v12", "v13"):
        go(g, c.generated(g), geo, 200)
    for tag, frame in (("book", book), ("sheet", sheet_order(book)), ("flat", sheet_order(book, True))):
        got = []
        for n in c.natural_names():
            if n != "nah_nican":
                s = summary(rows(*halves(c.wrap(c.tokens(c.natural_text(n)), frame), geo), geo), 2)
                got.append([s["mean"][r] for r in REL])
        go(f"naibbe_{tag}", c.wrap(c._generated("naibbe_pliny").split(), frame), geo, 100)
        a = np.array(got)
        res[f"natural_{tag}"] = {"mean": dict(zip(REL, a.mean(0).round(3).tolist())), "sd": dict(zip(REL, a.std(0).round(3).tolist())),
                                 "page_share_kept_by_across": round(float(np.median((a[:, 3] - a[:, 6]) / (a[:, 0] - a[:, 6]))), 3),
                                 "all": a.round(3).tolist()}
        print(f"natural_{tag}", {k: v for k, v in res[f'natural_{tag}'].items() if k != "all"}, flush=True)
    c.save("r1_prod_levels", res)


if __name__ == "__main__":
    main()
