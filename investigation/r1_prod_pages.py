"""In what order were pages filled: book order, or one unfolded sheet at a time?

Relations between two pages of one quire, same Currier variety and hand:
  leaf      f2r-f2v, two sides of a leaf
  face      f2v-f7r, visible together when a sheet lies flat (centre spread excluded)
  across    f2r-f7r, f2v-f7v, same sheet but never visible together
  centre    the middle opening, both one sheet face and facing pages
  facing    f1v-f2r, facing pages belonging to two different sheets
  near      other pairs on neighbouring leaves of different sheets
  other     everything else in the stratum
Predictions, fixed before running.
  Continuous text in book order (plain N or C, bound order original): similarity
      falls with reading distance, so leaf >= facing > near > other, and face/across
      get no bonus beyond their distance.
  Sheet-by-sheet production (loose sheets, or S whose exemplar is the open sheet):
      face and across above other, facing no better than other. A scribe copying by
      eye from the open sheet (S) predicts face > across. Topic allotted by sheet
      (N) predicts face = across.
  T, G: no memory between pages unless the table or habit drifts with working time.
Similarity is the chance that two tokens drawn from the two pages match, exactly or
within one edit (near), divided by the stratum's mean over all pairs. 1 = average.
Seam: does the END of page p resemble the START of page q more than page-level
similarity predicts? Added value of the true next page in each candidate order.
Nulls: exchange whole sheets between nesting positions (facing, near), exchange right
leaves between sheets (face, across), exchange versos between leaves (leaf).
Controls: natural and generated streams poured in book order, and in sheet order.
"""

import re
import sys
from collections import Counter, defaultdict

import numpy as np

from investigation import common as c

REL = ["leaf", "face", "across", "centre", "facing", "near", "other"]


def kernel(types):
    """Sparse matrix K[u,v] = 1 if u, v are equal or one edit apart, as index lists."""
    index = {w: i for i, w in enumerate(types)}
    holes = defaultdict(set)
    for w, i in index.items():
        for j in range(len(w)):
            holes[w[:j] + "?" + w[j + 1:]].add(i)
            d = w[:j] + w[j + 1:]
            if d in index:
                holes["=" + w + d] |= {i, index[d]}
    from scipy.sparse import csr_matrix, identity
    ij = {(a, b) for s in holes.values() for a in s for b in s if a != b}
    A = csr_matrix((np.ones(len(ij)), tuple(np.array(sorted(ij)).T)), (len(types),) * 2)
    return index, A + identity(len(types), format="csr")


def geometry(lines):
    """page -> (stratum, sheet, leaf number, side) for ordinary two-page leaves."""
    out = {}
    for x in lines:
        m = re.fullmatch(r"f(\d+)([rv])", x.page)
        if not m or x.page == "f1r" or not x.meta.get("L"):
            continue
        h = "3" if x.meta["H"] == "@" else x.meta["H"]
        out[x.page] = ((x.meta["Q"], x.meta["L"], h), x.meta["B"], int(m[1]), m[2])
    keep = Counter((g[0], g[2]) for g in out.values())
    return {p: g for p, g in out.items() if keep[g[0], g[2]] == 2 or p == "f1v"}


def relation(a, b):
    (_, s, n, x), (_, t, m, y) = a, b
    if n > m:
        (s, n, x), (t, m, y) = (t, m, y), (s, n, x)
    if n == m:
        return "leaf"
    facing = m == n + 1 and x == "v" and y == "r"
    if s == t:
        return "centre" if facing else "face" if x != y else "across"
    return "facing" if facing else "near" if m == n + 1 else "other"


class Study:
    def __init__(self, lines, near, block=60, geo=None):
        self.geo = geo or geometry(lines)
        pages = defaultdict(list)
        for x in lines:
            if x.page in self.geo:
                pages[x.page] += x.words
        self.pages = [p for p in self.geo if len(pages[p]) >= 20]
        self.index, K = kernel(sorted({w for p in self.pages for w in pages[p]}))
        def freq(ws):
            v = np.zeros(len(self.index))
            for w in ws:
                v[self.index[w]] += 1 / len(ws)
            return v
        k = lambda F, G: F @ (K @ G.T) if near else F @ G.T
        full = np.array([freq(pages[p]) for p in self.pages])
        n = [min(block, len(pages[p]) // 2) for p in self.pages]
        head = np.array([freq(pages[p][:m]) for p, m in zip(self.pages, n)])
        tail = np.array([freq(pages[p][-m:]) for p, m in zip(self.pages, n)])
        self.S = k(full, full)
        hh, tt = k(head, head), k(tail, tail)
        self.seam = k(tail, head) - (hh + tt) / 2  # rows end, columns start
        self.strata = defaultdict(list)
        for i, p in enumerate(self.pages):
            self.strata[self.geo[p][0]].append(i)
        self.strata = {s: v for s, v in self.strata.items() if len({self.geo[self.pages[i]][1] for i in v}) >= 2}

    def norm(self, matrix):
        """Divide by the stratum mean similarity. Seam is centred within strata too."""
        out = np.full_like(matrix, np.nan)
        for v in self.strata.values():
            a, b = np.ix_(v, v)
            off = ~np.eye(len(v), dtype=bool)
            mean = self.S[a, b][off].mean()
            block = matrix[a, b] / mean
            out[a, b] = block if matrix is self.S else block - block[off].mean()
        return out

    def pairs(self, geo=None):
        geo = geo or self.geo
        return [(i, j, relation(geo[self.pages[i]], geo[self.pages[j]]))
                for v in self.strata.values() for a, i in enumerate(v) for j in v[a + 1:]]

    def means(self, X, geo=None, only=None):
        acc = defaultdict(list)
        for i, j, r in self.pairs(geo):
            if only is None or self.geo[self.pages[i]][0] in only:
                acc[r].append(X[i, j])
        return {r: (float(np.mean(acc[r])) if acc[r] else np.nan, len(acc[r])) for r in REL}

    def seams(self, X):
        """Mean seam excess for: recto to verso, verso to facing recto, verso to conjugate recto, others."""
        acc = defaultdict(list)
        for v in self.strata.values():
            for i in v:
                for j in v:
                    if i == j:
                        continue
                    (_, s, n, x), (_, t, m, y) = self.geo[self.pages[i]], self.geo[self.pages[j]]
                    key = ("r>v leaf" if n == m and x == "r" else
                           "v>r centre" if s == t and m == n + 1 and (x, y) == ("v", "r") else
                           "v>r facing" if m == n + 1 and (x, y) == ("v", "r") else
                           "v>r sheet" if s == t and n < m and (x, y) == ("v", "r") else "rest")
                    acc[key].append(X[i, j])
        return {k: (float(np.mean(z)), float(np.std(z) / np.sqrt(len(z))), len(z)) for k, z in acc.items()}


def shuffled(study, rng, what):
    """Relabel geometry inside strata: 'sheets', 'right' leaves or 'versos'."""
    geo = dict(study.geo)
    for s, v in study.strata.items():
        sheets = defaultdict(dict)
        for i in v:
            _, b, n, x = study.geo[study.pages[i]]
            sheets[b][n, x] = study.pages[i]
        slots = {b: sorted({n for n, _ in d}) for b, d in sheets.items()}
        full = [b for b in sheets if len(slots[b]) == 2]
        if what == "sheets":
            to = dict(zip(full, rng.permutation(full)))
            for b in full:
                for (n, x), p in sheets[b].items():
                    q = slots[to[b]][slots[b].index(n)]
                    geo[p] = (s, to[b], q, x)
        elif what == "right":
            to = dict(zip(full, rng.permutation(full)))
            for b in full:
                for (n, x), p in sheets[b].items():
                    if n == slots[b][1]:
                        geo[p] = (s, to[b], slots[to[b]][1], x)
        else:
            versos = [(p, study.geo[p]) for d in sheets.values() for (n, x), p in d.items() if x == "v"]
            for (p, _), k in zip(versos, rng.permutation(len(versos))):
                geo[p] = versos[k][1]
    return geo


def run(lines, near, perms=2000, seed=3, geo=None):
    st = Study(lines, near, geo=geo)
    X = st.norm(st.S)
    obs = st.means(X)
    out = {"pages": sum(map(len, st.strata.values())), "sim": {r: [round(v, 4), n] for r, (v, n) in obs.items()}}
    rng = np.random.default_rng(seed)
    if perms:
        for what, rels in (("sheets", ["facing", "near"]), ("right", ["face", "across"]), ("versos", ["leaf"])):
            null = [st.means(X, shuffled(st, rng, what)) for _ in range(perms)]
            for r in rels:
                z = np.array([q[r][0] for q in null])
                out[f"p_{r}"] = [round(float(z.mean()), 4), round(float(z.std()), 4), round(float((1 + (z >= obs[r][0] - 1e-12).sum()) / (perms + 1)), 4)]
    out["seam"] = {k: [round(a, 4), round(b, 4), n] for k, (a, b, n) in st.seams(st.norm(st.seam)).items()}
    return out, st, X


def sheet_order(lines, flat=False):
    """The manuscript's lines in sheet-by-sheet working order inside each quire."""
    pos = {x.page: i for i, x in reversed(list(enumerate(lines)))}
    sheets = defaultdict(list)
    for p in sorted(pos, key=pos.get):
        x = lines[pos[p]]
        sheets[x.meta["Q"], x.meta.get("B")].append(p)
    order = []
    for ps in sheets.values():
        order += [ps[3], ps[0], ps[1], ps[2]] if flat and len(ps) == 4 else ps
    rank = {p: i for i, p in enumerate(order)}
    return sorted(lines, key=lambda x: rank[x.page])


def show(name, r):
    print(f"{name:26s}", " ".join(f"{k}={v[0]:.3f}({v[1]})" for k, v in r["sim"].items()))
    if "p_facing" in r:
        print(" " * 27 + " ".join(f"{k}: null {v[0]:.3f} sd {v[1]:.3f} p={v[2]:.4f}" for k, v in r.items() if k.startswith("p_")))
        print(" " * 27 + "seam " + " ".join(f"{k}={v[0]:+.3f}±{v[1]:.3f}({v[2]})" for k, v in r["seam"].items()), flush=True)


def main():
    res = {}
    for ed in ("ZL", "IT"):
        for near in (False, True):
            k = f"{ed}_{'near' if near else 'exact'}"
            res[k], st, X = run(c.voynich(ed), near, 1000)
            show(k, res[k])
            for tag, only in {"herbal_A": lambda s: s[1:] == ("A", "1") and s[0] in "ABCDEFG", "herbal_B": lambda s: s[1] == "B" and s[0] in "DEFGH",
                              "bio_M": lambda s: s[0] == "M", "stars_T": lambda s: s[0] == "T"}.items():
                m = st.means(X, only={s for s in st.strata if only(s)})
                res[f"{k}_{tag}"] = {r: [round(v, 4), n] for r, (v, n) in m.items()}
                print("   ", tag, " ".join(f"{r}={v:.3f}({n})" for r, (v, n) in m.items()), flush=True)
    book = c.voynich()
    geo = geometry(book)
    orders = {"book": book, "sheet": sheet_order(book), "flat": sheet_order(book, True)}
    names = [n for n in c.natural_names() if n != "nah_nican"]
    for tag, frame in orders.items():
        rows, seams = [], []
        for n in [*names, "naibbe_pliny"]:
            ws = c._generated(n).split() if n in c.generated_names() else c.tokens(c.natural_text(n))
            lines = c.wrap(ws, frame)
            r, *_ = run(lines, True, 0, geo=geo)
            res[f"{n}_{tag}"] = r
            if n == "naibbe_pliny":
                show(f"{n}_{tag}", r)
                continue
            rows.append([r["sim"][k][0] for k in REL])
            seams.append([r["seam"].get(k, [np.nan])[0] for k in ("r>v leaf", "v>r facing", "v>r sheet", "v>r centre")])
        a = np.array(rows)
        res[f"natural_{tag}"] = {"mean": dict(zip(REL, np.nanmean(a, 0).round(4).tolist())), "sd": dict(zip(REL, np.nanstd(a, 0).round(4).tolist())),
                                 "facing_beats_face": int((a[:, 4] > a[:, 1]).sum()), "of": int(np.isfinite(a[:, 1]).sum()),
                                 "seam": np.nanmean(seams, 0).round(4).tolist(), "seam_sd": np.nanstd(seams, 0).round(4).tolist()}
        print("NATURAL", tag, res[f"natural_{tag}"], flush=True)
    for g in ("v12", "v13"):
        res[g], *_ = run(c.generated(g), True, 0, geo=geo); show(g, res[g])
    c.save("r1_prod_pages", res)


if __name__ == "__main__":
    main()
