"""Round 2, physical: where the ink steps up, and whether pen and vocabulary change together.

Written before the manuscript's values were seen.

Measurement. Optical density = log(local parchment / pixel), green channel. Ink
components are chained left to right into text lines. Each component is cut into
slices about one x-height wide, so joined and separate scripts are treated alike;
slices are the units. The step at a unit boundary is the mean density of the three
units after it minus that of the three before. A page's word gaps are the upper
class of a two-class split of log gap width. Steps are centred separately at
gaps and inside words, so a habitual dark first letter does not count. The 2%
largest upward steps, kept only at local maxima, are taken as pen refills; the 2% largest
downward steps, which no refill can cause, are the internal control.

Test A. L = log odds that an upward step sits at a word gap minus the same for
  downward steps. Predictions: whole words written in one go, whatever their
  source, L > 0. Glyph-by-glyph look-up while writing, L near 0.
  Rule: if the manuscript's L (held-out sheets of quire 20) lies inside the
  range of the nine plain German books, its re-inking is that of an ordinary
  fluent writer, which excludes letter-by-letter encipherment at the parchment only
  if planted refills at random boundaries are told apart from planted refills at
  word gaps AND the controls exclude 0. Otherwise the test is void.
Test B. f115r. Is the split after line 12 (Davis: hand 2, then hand 3) a large
  break in density, stroke width or letter height among all splits on quire 20
  pages? Rule: called a visible change only if it is beyond 95% of them.
Test C. Sheets. Are density, stroke width and letter height closer between the
  two leaves of a folded sheet than between leaves of different sheets of the
  same quire (leaves reshuffled within quire)? If yes a sheet was written at a sitting.
Test D. Do pages whose pen features differ also differ in vocabulary, among
  pairs on different sheets of one stratum, quires apart partialled out (sheets
  permuted)? r > 0 favours text habits that move with the sitting; r near 0
  does not favour anything. None of A-D can by itself show or exclude a message.
"""

import re
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from investigation.common import save, voynich
from investigation.r2_physical_fetch import IMG, pages

Image.MAX_IMAGE_PIXELS = None


def otsu(v, bins=128):
    h, e = np.histogram(v, bins)
    m = (e[1:] + e[:-1]) / 2
    w = np.cumsum(h)
    s = np.cumsum(h * m)
    with np.errstate(all="ignore"):
        b = (s[-1] * w / w[-1] - s) ** 2 / (w * (w[-1] - w))
    return m[np.nanargmax(b[:-1])]


def extract(path, width=2700):
    """Chains of units on one page: rows of (chain, comp, x, y, density, gap before, height, stroke)."""
    cache = path.with_suffix(".npz")
    if cache.exists():
        return np.load(cache)["u"]
    im = Image.open(path).convert("RGB")
    if im.size[0] < 2200 or im.size[0] > 3300:
        im = im.resize((width, int(im.size[1] * width / im.size[0])), Image.LANCZOS)
    a = np.asarray(im, float)
    g = a[..., 1]
    small = g[::12, ::12]
    bg = ndi.gaussian_filter(ndi.percentile_filter(small, 80, size=9), 3)
    bg = ndi.zoom(bg, 12, order=1)[: g.shape[0], : g.shape[1]]
    bg = np.pad(bg, [(0, g.shape[0] - bg.shape[0]), (0, g.shape[1] - bg.shape[1])], mode="edge")
    od = np.log(np.maximum(bg, 5) / np.maximum(g, 5))
    page = ndi.binary_erosion(ndi.zoom((ndi.percentile_filter(small, 50, size=15) > 95).astype(np.uint8), 12, order=0)[: g.shape[0], : g.shape[1]], iterations=25)
    page = np.pad(page, [(0, g.shape[0] - page.shape[0]), (0, g.shape[1] - page.shape[1])])
    # brown or black ink only: drop strongly coloured paint
    r, b = a[..., 0], a[..., 2]
    paint = ndi.uniform_filter(((g > r + 6) | (r > 1.7 * g)).astype(float), 5) > 0.5
    sm = ndi.gaussian_filter(od, 1)
    t = max(0.18, 0.75 * otsu(sm[page & (sm > 0.06)]))
    ink = (sm > t) & page & ~paint
    lab, n = ndi.label(ink, np.ones((3, 3)))
    obj = ndi.find_objects(lab)
    dist = ndi.distance_transform_edt(ink)
    box = []
    for i, s in enumerate(obj):
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        if 8 <= h <= 220 and 4 <= w <= 900:
            box.append((i + 1, s[1].start, s[1].stop, s[0].start, s[0].stop))
    if len(box) < 60:
        return np.zeros((0, 8))
    box = np.array(box)
    ht = box[:, 4] - box[:, 3]
    xh = np.median(ht[(ht > 12) & (ht < 90)])
    # centre line of ink inside each component, robust to ascenders: mode of row mass
    cy, dens, width_ = np.zeros(len(box)), [None] * len(box), np.zeros(len(box))
    keep = np.ones(len(box), bool)
    for k, (i, x0, x1, y0, y1) in enumerate(box):
        m = lab[y0:y1, x0:x1] == i
        if m.sum() < 0.12 * xh * xh or (y1 - y0) > 4.5 * xh:
            keep[k] = False
            continue
        rows = ndi.uniform_filter1d(m.sum(1).astype(float), max(3, int(xh * 0.8)), mode="constant")
        cy[k] = y0 + rows.argmax()
        d = dist[y0:y1, x0:x1][m]
        width_[k] = 2 * np.percentile(d, 85)
        nsl = max(1, int(round((x1 - x0) / xh)))
        cut = np.linspace(0, x1 - x0, nsl + 1)
        o = od[y0:y1, x0:x1]
        out = []
        for s in range(nsl):
            q = slice(int(cut[s]), max(int(cut[s]) + 1, int(cut[s + 1])))
            v = o[:, q][m[:, q]]
            if v.size >= 12:
                out.append((x0 + (cut[s] + cut[s + 1]) / 2, np.percentile(v, 75)))
        dens[k] = out
    box, cy, width_, ht = box[keep], cy[keep], width_[keep], ht[keep]
    dens = [d for d, z in zip(dens, keep) if z]
    order = np.argsort(box[:, 1])
    nxt, prev = -np.ones(len(box), int), -np.ones(len(box), int)
    best = np.full(len(box), 1e9)
    for i in order:
        c = np.where((np.abs(cy - cy[i]) < 0.6 * xh) & (box[:, 1] > (box[i, 1] + box[i, 2]) / 2) & (box[:, 1] - box[i, 2] < 3.0 * xh))[0]
        c = c[c != i]
        if len(c):
            score = np.maximum(box[c, 1] - box[i, 2], 0) + 1.5 * np.abs(cy[c] - cy[i])
            j = c[score.argmin()]
            if score.min() < best[j]:
                if prev[j] >= 0:
                    nxt[prev[j]] = -1
                nxt[i], prev[j], best[j] = j, i, score.min()
    rows, chain = [], 0
    for i in order:
        if prev[i] >= 0:
            continue
        seq, k = [], i
        while k >= 0:
            seq.append(k)
            k = nxt[k]
        if len(seq) < 5:
            continue
        end = None
        for c, k in enumerate(seq):
            for s, (x, o) in enumerate(dens[k]):
                gap = -1.0 if end is None else (0.0 if s else max((box[k, 1] - end) / xh, 0.01))
                rows.append((chain, c, x, cy[k], o, gap, ht[k] / 1.0, width_[k]))
                end = box[k, 2]
        chain += 1
    u = np.array(rows, float).reshape(-1, 8)
    np.savez_compressed(cache, u=u)
    return u


def steps(u):
    """(step, is word gap, eligible) at every inner boundary of every chain."""
    g = u[:, 5]
    cut = np.exp(otsu(np.log(g[(g > 0.02) & (g < 3)]), 48))
    S, W, C = [], [], []
    for c in np.unique(u[:, 0]):
        q = u[u[:, 0] == c]
        if len(q) < 12:
            continue
        o = q[:, 4]
        for b in range(3, len(q) - 2):
            S.append(o[b : b + 3].mean() - o[b - 3 : b].mean())
            W.append(q[b, 5] > cut)
            C.append(c)
    return np.array(S), np.array(W, bool), np.array(C), cut


def events(S, W, C, share=0.02):
    """2 x 2 counts: up/down by gap/inside, plus base rate and step sizes."""
    S = S.copy()
    for k in (True, False):
        S[W == k] -= np.median(S[W == k])
    loc = np.ones(len(S), bool)
    for s in (1, 2):
        same = C[s:] == C[:-s]
        bad = np.zeros(len(S), bool)
        bad[s:] |= same & (np.abs(S[:-s]) > np.abs(S[s:]))
        bad[:-s] |= same & (np.abs(S[s:]) > np.abs(S[:-s]))
        loc &= ~bad
    n = max(5, int(share * len(S)))
    up = np.where(loc & (S > 0))[0]
    dn = np.where(loc & (S < 0))[0]
    up = up[np.argsort(-S[up])][:n]
    dn = dn[np.argsort(S[dn])][:n]
    return np.array([W[up].sum(), (~W[up]).sum(), W[dn].sum(), (~W[dn]).sum(), W.sum(), (~W).sum()], float), S[up].mean(), -S[dn].mean()


def score(T):
    a = T + 0.5
    base = np.log(a[4] / a[5])
    up, dn = np.log(a[0] / a[1]) - base, np.log(a[2] / a[3]) - base
    return np.array([up - dn, up, dn])


def pooled(us, rng, share=0.02, boot=400):
    per = []
    for u in us:
        S, W, C, _ = steps(u)
        if len(S) > 200:
            per.append(events(S, W, C, share))
    T = np.array([p[0] for p in per])
    est = score(T.sum(0))
    bs = np.array([score(T[rng.integers(0, len(T), len(T))].sum(0)) for _ in range(boot)])
    return dict(pages=len(per), L=est[0], L_ci=list(np.percentile(bs[:, 0], [2.5, 97.5])), up=est[1], down=est[2],
                size_ratio=float(np.mean([p[1] for p in per]) / np.mean([p[2] for p in per])), boundaries=int(T[:, 4:].sum()), gapshare=float(T[:, 4].sum() / T[:, 4:].sum()), n_up=int(T[:, :2].sum()))


def plant(u, rng, where, amp, run=45):
    """Flatten a page's slow density trend by shuffling units within a chain, then add a refill sawtooth."""
    u = u.copy()
    _, _, _, cut = steps(u)
    left = rng.integers(1, run)
    for c in np.unique(u[:, 0]):
        ix = np.where(u[:, 0] == c)[0]
        u[ix, 4] = rng.permutation(u[ix, 4])
        level = []
        for i in ix:
            left -= 1
            if left <= 0 and (where == "any" or u[i, 5] > cut):
                left = int(rng.integers(run // 2, run * 3 // 2))
            level.append(max(left, 0) / run)
        u[ix, 4] += amp * np.array(level)
    return u


def lines_of(u):
    """One row per long chain: y at the left end, density, stroke, height, slope."""
    out = []
    for c in np.unique(u[:, 0]):
        q = u[u[:, 0] == c]
        if len(q) < 20:
            continue
        sl, y0 = np.polyfit(q[:, 2], q[:, 3], 1)
        out.append((y0 + sl * u[:, 2].min(), np.median(q[:, 4]), np.median(q[:, 7]), np.median(q[:, 6]), sl))
    return np.array(sorted(out))


def page_features(u):
    return np.array([np.median(u[:, 4]), np.median(u[:, 7]), np.median(u[:, 6])])


def path_of(ident):
    return IMG / f"y{ident}_full.jpg"


if __name__ == "__main__":
    rng = np.random.default_rng(20)
    todo = pages()
    res = {}
    if sys.argv[1:] == ["extract"]:
        import time
        t = time.time()
        names = [IMG / f for f in sorted(p.name for p in IMG.glob("ctl_*.jpg"))] + [path_of(i) for i in todo.values() if path_of(i).exists()]
        for p in names:
            if time.time() - t > 540:
                print("time", p.name)
                break
            try:
                extract(p)
            except Exception as e:
                print("FAILED", p.name, repr(e)[:120])
        print(len(list(IMG.glob("*.npz"))), "of", len(names))
        sys.exit()
    ctl = defaultdict(list)
    for p in sorted(IMG.glob("ctl_*.jpg")):
        u = extract(p)
        if len(u) > 250:
            ctl[p.stem.split("_")[1]].append(u)
    print("CONTROLS")
    res["controls"] = {}
    for k, us in ctl.items():
        res["controls"][k] = r = pooled(us, rng)
        print(k, {a: np.round(b, 2).tolist() if not isinstance(b, int) else b for a, b in r.items()})
    plain = [u for k, us in ctl.items() if k != "fontana" for u in us]
    res["controls_pooled"] = r = pooled(plain, rng)
    print("all plain", {a: np.round(b, 2).tolist() if not isinstance(b, int) else b for a, b in r.items()})
    print("PLANTED refills on plain control pages")
    for amp in (0.05, 0.1, 0.2):
        for where in ("gap", "any"):
            r = pooled([plant(u, rng, where, amp) for u in plain], rng)
            res[f"planted_{where}_{amp}"] = r
            print(amp, where, "L", round(r["L"], 2), np.round(r["L_ci"], 2), "ratio", round(r["size_ratio"], 2))
    save("r2_physical_ink_controls", res)
