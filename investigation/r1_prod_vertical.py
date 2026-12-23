"""Were tokens copied, by eye, from the tokens written directly above them?

Predictions, fixed before running.
  N, C, K  A token stream is broken into lines at the margin. Which token happens
           to stand above which is an accident of layout, so vertical alignment
           adds no similarity beyond topic decay and line-position habits: D = 0.
  S        If the source word is found by looking up the page (Timm & Schinner's
           published generator takes the same position in 28% of the choices),
           similarity peaks straight above: D > 0, largest one line up. If the
           source is taken from anywhere on the page, D = 0 as for N and C.
  T        A grille moved over a table has no reason to align with the page: D = 0.
  G        Improvisers may glance up: D >= 0.

Statistic. For a token t in line i and lag k, let rank 0 be the token of line i-k
whose horizontal span covers the centre of t, and rank m the m-th token to its
right. s(k,m) is mean similarity. Both sides must exist out to the used rank, so
line ends never enter. C(k) = s(k,0) - [s(k,-2)+s(k,2)]/2 cancels linear decay
with reading distance. Position-in-line habits also give C > 0, at every lag,
so the copying statistic is D = mean C(1..3) - mean C(far lines, same page, lags 6-12).
Two extra versions: D1 uses lag 1 only; the wide version pools ranks -1,0,1 against -3,3.
Similarity: exact identity, exactly one edit, and 1 - edits / longer length.
Intervals: bootstrap over pages. Natural-language spread gives an empirical null.
Runs about four minutes; the argument "quick" skips the natural texts.
Power: the same statistic after planting copies from above at known rates.
"""

import random
import sys

import numpy as np

from investigation import common as c

LAGS = [1, 2, 3, *range(6, 13)]
M = 3


def edit(a, b):
    """Batch Levenshtein distance for two equal-length lists of strings."""
    n = max(map(len, a + b))
    code = lambda ws: np.array([[ord(x) for x in w.ljust(n, "\0")] for w in ws], np.int32)
    A, B = code(a), code(b)
    la, lb = np.array([len(x) for x in a]), np.array([len(x) for x in b])
    prev = np.tile(np.arange(n + 1, dtype=np.int16), (len(a), 1))
    table = np.empty((n + 1, len(a), n + 1), np.int16)
    table[0] = prev
    for i in range(1, n + 1):
        cur = np.empty_like(prev)
        cur[:, 0] = i
        for j in range(1, n + 1):
            cur[:, j] = np.minimum(np.minimum(cur[:, j - 1], prev[:, j]) + 1,
                                   prev[:, j - 1] + (A[:, i - 1] != B[:, j - 1]))
        table[i] = cur
        prev = cur
    r = np.arange(len(a))
    return table[la, r, lb]


def width(w, W=None):
    return sum(W.get(x, 1) for x in w) if W else len(w)


def pairs(lines, W=None):
    """(page index, lag, rank, target, source) for every admissible comparison."""
    pages = {}
    for x in lines:
        pages.setdefault(x.page, []).append(x)
    out = []
    for p, ls in enumerate(pages.values()):
        spans = []
        for x in ls:
            e = np.cumsum([0] + [width(w, W) + 1 for w in x.words])
            spans.append((e[:-1], e[1:], (e[:-1] + e[1:] - 1) / 2))
        for i, x in enumerate(ls):
            if not x.clean:
                continue
            for k in LAGS:
                if i - k < 0 or not ls[i - k].clean:
                    continue
                y, (s, e, _) = ls[i - k], spans[i - k]
                for t, mid in zip(x.words, spans[i][2]):
                    r = int(np.searchsorted(e, mid, "right"))
                    if 2 <= r < len(y.words) - 2:
                        for m in range(-M, M + 1):
                            if 0 <= r + m < len(y.words):
                                out.append((p, k, m, t, y.words[r + m]))
    return out, len(pages)


def table(lines, W=None):
    """counts[page, lag, rank], sums[measure, page, lag, rank]."""
    ps, n = pairs(lines, W)
    keys = sorted({(t, s) if t < s else (s, t) for *_, t, s in ps})
    index = {k: i for i, k in enumerate(keys)}
    d = edit([a for a, _ in keys], [b for _, b in keys])
    L = np.array([max(len(a), len(b)) for a, b in keys])
    v = np.array([d == 0, d == 1, 1 - d / L], float)
    q = np.array([index[(t, s) if t < s else (s, t)] for *_, t, s in ps])
    P = np.array([(p, LAGS.index(k), m + M) for p, k, m, *_ in ps])
    shape = (n, len(LAGS), 2 * M + 1)
    flat = np.ravel_multi_index(P.T, shape)
    cnt = np.bincount(flat, minlength=np.prod(shape)).reshape(shape).astype(float)
    sums = np.array([np.bincount(flat, v[a][q], np.prod(shape)).reshape(shape) for a in range(3)])
    return cnt, sums


def stats(cnt, sums, w=None):
    """rows: D, D1, wide, C near, C far; columns: exact, one edit, similarity."""
    if w is None:
        w = np.ones((1, len(cnt)))
    N = np.einsum("bp,pkm->bkm", w, cnt)
    S = np.einsum("bp,apkm->abkm", w, sums)
    near, far = slice(0, 3), slice(3, None)
    r = lambda k, ms: S[:, :, k][..., ms].sum((2, 3)) / N[:, k][..., ms].sum((1, 2))
    C = lambda k: r(k, [M]) - (r(k, [M - 2]) + r(k, [M + 2])) / 2
    wide = lambda k: r(k, [M - 1, M, M + 1]) - (r(k, [0]) + r(k, [2 * M])) / 2
    return np.array([C(near) - C(far), C(slice(0, 1)) - C(far), wide(near) - wide(far), C(near), C(far)])


def report(lines, W=None, B=1000, seed=1):
    cnt, sums = table(lines, W)
    est = stats(cnt, sums)[:, :, 0]
    w = np.random.default_rng(seed).multinomial(len(cnt), np.ones(len(cnt)) / len(cnt), B)
    lo, hi = np.nanpercentile(stats(cnt, sums, w), [2.5, 97.5], axis=2)
    names = ["D", "D1", "D_wide", "C_near", "C_far"]
    return {"targets": int(cnt[:, :, M].sum()), **{
        n: {m: [round(float(z), 5) for z in (est[i, a], lo[i, a], hi[i, a])]
            for a, m in enumerate(["exact", "one_edit", "similarity"])}
        for i, n in enumerate(names)}}


def masked(lines, frame):
    """Give a control the manuscript's own usable-line mask."""
    for x, y in zip(lines, frame):
        x.clean = y.clean
    return lines


def plant(lines, rate, seed, jitter=0.5):
    """Replace tokens by copies (70% with one edit) of the token above, give or take one."""
    R = random.Random(seed)
    letters = [z for x in lines for w in x.words for z in w]
    out, last = [], None
    for x in lines:
        ws = list(x.words)
        if last is not None and last.page == x.page:
            e = np.cumsum([len(w) + 1 for w in last.words])
            pos = 0
            for j, w in enumerate(ws):
                mid = pos + len(w) / 2
                pos += len(w) + 1
                if R.random() < rate:
                    r = int(np.searchsorted(e, mid, "right"))
                    if R.random() < jitter:
                        r += R.choice([-1, 1])
                    if 0 <= r < len(last.words):
                        v = last.words[r]
                        if R.random() < 0.7:
                            q = R.randrange(len(v))
                            v = R.choice([v[:q] + R.choice(letters) + v[q + 1:],
                                          v[:q] + v[q + 1:] or v, v[:q] + R.choice(letters) + v[q:]])
                        ws[j] = v
        last = c.Line(x.page, x.para, ws, x.start, x.end, x.meta, x.clean)
        out.append(last)
    return out


def timm_native():
    """The published self-citation text with its own line breaks, 29 lines a page."""
    rows = [x.split() for x in c._generated("timm").splitlines() if x.split()]
    return [c.Line(f"p{i // 29}", i // 29, w, i % 29 == 0, False) for i, w in enumerate(rows)]


def show(name, r):
    f = lambda z: f"{100 * z[0]:6.2f} [{100 * z[1]:5.2f},{100 * z[2]:5.2f}]"
    print(f"{name:22s} n={r['targets']:6d} " + " | ".join(
        f"{k} " + " ".join(f(r[k][m]) for m in ("exact", "one_edit", "similarity")) for k in ("D", "D1", "D_wide")), flush=True)


def main():
    res = {}
    for ed in ("ZL", "IT"):
        res[ed] = report(c.voynich(ed)); show(ed, res[ed])
    for tag, where in {"A": dict(L="A"), "B": dict(L="B"), "B_hand2_bio": dict(L="B", H="2", I="B"),
                       "B_hand3_stars": dict(L="B", H="3", I="S"), "A_hand1_herbal": dict(L="A", H="1", I="H")}.items():
        for ed in ("ZL", "IT"):
            res[f"{ed}_{tag}"] = report(c.voynich(ed, **where)); show(f"{ed}_{tag}", res[f"{ed}_{tag}"])
    frame = c.voynich()
    res["timm_native"] = report(timm_native()); show("timm_native", res["timm_native"])
    for g in c.generated_names():
        res[g] = report(masked(c.generated(g), frame)); show(g, res[g])
    if "quick" not in sys.argv:
        for g in c.natural_names():
            res[g] = report(masked(c.natural(g), frame), B=200); show(g, res[g])
        nat = np.array([[res[g][s][m][0] for s in ("D", "D1", "D_wide") for m in ("exact", "one_edit", "similarity")] for g in c.natural_names()])
        res["natural_summary"] = {"mean": nat.mean(0).round(5).tolist(), "sd": nat.std(0, ddof=1).round(5).tolist(),
                                  "order": "D,D1,D_wide x exact,one_edit,similarity"}
        print(res["natural_summary"])
    for rate in (0.02, 0.05, 0.1, 0.2, 0.28):
        runs = np.mean([[stats(*table(plant(frame, rate, s)))[i, :, 0] for i in range(3)] for s in range(2)], 0)
        res[f"planted_{rate}"] = runs.round(5).tolist()
        print("planted", rate, (100 * runs).round(2).tolist(), flush=True)
    c.save("r1_prod_vertical", res)


if __name__ == "__main__":
    main()
