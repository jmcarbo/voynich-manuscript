"""Second pass on r2_gib_profile, closing two gaps before anything is concluded.

GAP 1 (artefact). In the manuscript the first and last words of a line are special. Chance likeness in
r2_gib_profile was taken over ALL words, so two inner words of one line could look alike only because edge
words are odd. Here the first and last word of every line (and, for the manuscript, paragraph-first lines) are
removed before anything is computed, and chance is taken over inner words of the same two lengths.
 like1i, like23i  likeness 1 and 2-3 apart in a line;  like45i  4-5 apart
 likenext         likeness between inner words of a line and inner words of the NEXT line (same place +-1)
 lineunit         like23i - likenext: is the LINE a unit of form, beyond nearness?
 rep1i, near1i    immediate repeats, one-edit neighbours;  lenaci  length correlation;  junci  letter link
 startb           line-start letter information without paragraph-first lines (all words kept)
PREDICTION: if like23 was an artefact, like23i and lineunit fall inside the natural range. If the line is really a
unit of form they stay above both the natural and the volunteer range. Same rule and same halves as r2_gib_profile.

GAP 2 (single texts). A mean over volunteers hides individuals, and the person range assumes a normal spread. So:
share of SINGLE texts of volunteer size in which a property shows at z > 1.645 (counts: ratio >= 1 with at least one
case), for volunteers, natural texts and manuscript texts; and how many of the five order-free signature properties
(letter link, line start, line end, line-mates alike, repeats not avoided) one text shows together.
"""
import sys

import numpy as np
from collections import Counter

from investigation import r2_gib_corpora as C
from investigation.common import generated, natural_text, save, words
from investigation.r1_prod_vertical import edit, timm_native
from investigation.r1_review_meaning_wordpick import wordpick
from investigation.r2_gib_profile import boot, mi, persons, text_stats, value

KEYS = ["like1i", "like23i", "like45i", "likenext", "lineunit", "junci", "lenaci", "near1", "rep1"]


def inner_stats(lines, rng, B=40):
    lines = [l[1:-1] for l in lines]; ids = [k for k, l in enumerate(lines) if l]; ws = [w for l in lines for w in l]; N = len(ws)
    n = np.array([len(lines[k]) for k in ids]); line = np.repeat(ids, n); pos = np.concatenate([np.arange(k) for k in n])
    types, t = np.unique(ws, return_inverse=True); types = types.tolist(); V = len(types); cnt = np.bincount(t).astype(float); ln = np.array([min(len(w), 15) for w in types])
    i, j = np.triu_indices(V, 1); short = [w[:15] for w in types]; d = edit([short[a] for a in i], [short[b] for b in j]); s = 1 - d / np.maximum(ln[i], ln[j])
    S = np.zeros((V, V)); S[i, j] = S[j, i] = s; near = np.zeros((V, V)); near[i, j] = near[j, i] = d == 1
    cap = np.minimum(ln, 12); q = (np.minimum.outer(cap, cap) * 13 + np.maximum.outer(cap, cap)).ravel(); W = np.outer(cnt, cnt); np.fill_diagonal(W, 0)
    den = np.maximum(np.bincount(q, W.ravel(), 170), 1e-9); RS = 100 * (S - (np.bincount(q, (W * S).ravel(), 170) / den)[q].reshape(V, V)); EN = (np.bincount(q, (W * near).ravel(), 170) / den)[q].reshape(V, V)
    at = np.arange(N); same = (cnt * (cnt - 1)).sum() / (N * (N - 1)); out = {}
    def lag(ks):
        a = np.concatenate([at[:N - k] for k in ks]); b = np.concatenate([at[k:] for k in ks]); m = line[a] == line[b]; return t[a[m]], t[b[m]]
    def like(x, y):
        m = x != y; r = RS[x[m], y[m]]; return (r.mean(), r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 5 else (np.nan, np.nan)
    x1, y1 = lag([1]); out["like1i"] = like(x1, y1); out["like23i"] = like(*lag([2, 3])); out["like45i"] = like(*lag([4, 5]))
    look = {(a, b): k for k, (a, b) in enumerate(zip(line, pos))}; P = [(k, look[line[k] + 1, pos[k] + o]) for k in range(N) for o in (-1, 0, 1) if (line[k] + 1, pos[k] + o) in look]
    P = np.array(P).reshape(-1, 2); out["likenext"] = like(t[P[:, 0]], t[P[:, 1]]); a, b = out["like23i"], out["likenext"]; out["lineunit"] = (a[0] - b[0], np.hypot(a[1], b[1]))
    m = x1 != y1; out["near1"] = (near[x1[m], y1[m]].sum(), EN[x1[m], y1[m]].sum()); out["rep1"] = ((x1 == y1).sum(), len(x1) * same)
    z = np.array([len(w) for w in ws], float); z = (z - z.mean()) / z.std(); a, b = at[:-1][line[1:] == line[:-1]], at[1:][line[1:] == line[:-1]]; out["lenaci"] = ((z[a] * z[b]).mean() + 1 / (N - 1), 1 / np.sqrt(len(a)))
    ch = sorted(set("".join(types))); K = len(ch); ix = {c: k for k, c in enumerate(ch)}; fg, lg = np.array([ix[w[0]] for w in types]), np.array([ix[w[-1]] for w in types])
    def junc(u):
        x, y = u[a], u[b]; m = x != y; return mi(lg[x[m]], fg[y[m]], K, K)
    e = [junc(rng.permutation(t)) for _ in range(B)]; out["junci"] = (junc(t) - np.mean(e), np.std(e, ddof=1)); return out


def table(texts, seed=5):
    rng = np.random.default_rng(seed); r = [inner_stats(x, rng) for x in texts]; return {k: np.array([y[k] for y in r], float) for k in KEYS}


def nopara(ed, half):
    """Manuscript texts without paragraph-first lines."""
    from investigation.common import voynich
    return C.manuscript(ed, half, lines=[x for x in voynich(ed) if not x.start])


FIVE = dict(junc=lambda r: r["junc"][0] / r["junc"][1] > 1.645, start=lambda r: r["start"][0] / r["start"][1] > 1.645, end=lambda r: r["end"][0] / r["end"][1] > 1.645,
            mates=lambda r: r["like23"][0] / r["like23"][1] > 1.645, repeats=lambda r: r["rep1"][0] >= 1 and r["rep1"][0] >= r["rep1"][1], lenac=lambda r: r["lenac"][0] / r["lenac"][1] > 1.645)


def singles(texts, seed=9):
    rng = np.random.default_rng(seed); F = np.array([[f(r) for f in FIVE.values()] for r in (text_stats(x, rng) for x in texts)]); five = F[:, :5].sum(1)
    return dict(n=len(F), share=dict(zip(FIVE, F.mean(0).round(3).tolist())), together={int(k): int(v) for k, v in sorted(Counter(five.tolist()).items())}, mean_of_five=round(float(five.mean()), 2)), F


def main():
    flat = lambda d: [t for v in d.values() for t in v]; res = {}; vol = C.volunteers(); T = table(list(vol.values()))
    res["volunteers"] = {k: dict(value=value(k if k in ("near1", "rep1") else "like1", T[k]), ci=boot(k if k in ("near1", "rep1") else "like1", T[k]), person=persons(k if k in ("near1", "rep1") else "like1", T[k])) for k in KEYS}
    val = lambda k, x: value(k if k in ("near1", "rep1") else "like1", x); nat = {}
    for n in C.prose_names():
        tx = C.prose(n, 16)
        if len(tx) >= 4: m = table(tx); nat[n] = {k: val(k, m[k]) for k in KEYS}
    res["natural"] = nat; other = {f"{ed}_{tag}": flat(nopara(ed, h)) for ed in ("ZL", "IT") for h, tag in ((0, "tune"), (1, "held"))}
    other |= {f"ZL_{s}": v for s, v in nopara("ZL", None).items() if len(v) >= 6}
    other |= {n: C.verse(n) for n in ("it_dante", "fi_kalevala", "la_macer_herbal")}; E3, _ = wordpick(natural_text("la_pliny"), True)
    other |= {g: flat(C.manuscript(lines=generated(g)))[:60] for g in ("v12", "v13")} | {"timm": C.cut_lines([x.words for x in timm_native()]), "naibbe": C.pour(words(generated("naibbe_pliny"))), "edgecipher": flat(C.manuscript(lines=E3))[:60]}
    lo = C.loagaeth(); other["loagaeth_1a1b"] = C.pour([w for x in ("LEAF 1a", "LEAF 1b") for r in lo[x] for w in r])
    print(" " * 18 + " ".join(f"{k:>16s}" for k in KEYS)); fmt = lambda v: f"{v['value']:6.2f}[{v['ci'][0]:.1f},{v['ci'][1]:.1f}]".rjust(16)
    print("volunteers".ljust(18) + " ".join(fmt(res["volunteers"][k]) for k in KEYS)); print("  persons 90%".ljust(18) + " ".join("[{:.2f},{:.2f}]".format(*res["volunteers"][k]["person"][2]).rjust(16) for k in KEYS))
    print("natural 95%".ljust(18) + " ".join("[{:.2f},{:.2f},{:.2f}]".format(*np.nanpercentile([r[k] for r in nat.values()], [2.5, 50, 97.5])).rjust(16) for k in KEYS))
    for n, tx in other.items():
        m = table(tx); res[n] = {k: dict(value=val(k, m[k]), ci=boot(k if k in ("near1", "rep1") else "like1", m[k])) for k in KEYS} | {"texts": len(tx)}; print(n.ljust(18) + " ".join(fmt(res[n][k]) for k in KEYS), len(tx), flush=True)
    S = {}; S["volunteers"], F = singles(list(vol.values())); S["volunteer_list"] = {k: [a for a, b in zip(FIVE, r) if b] for k, r in zip(vol, F.tolist())}
    S["natural"], _ = singles([t for n in C.prose_names()[::2] for t in C.prose(n, 38)[1::9]]); S["verse"], _ = singles([t for n in ("it_dante", "fi_kalevala", "la_macer_herbal") for t in C.verse(n)[::2]])
    S["ZL_held"], _ = singles(other["ZL_held"]); S["IT_held"], _ = singles(other["IT_held"]); S["ZL_held_with_paragraph_starts"], _ = singles(flat(C.manuscript("ZL", 1)))
    for g in ("naibbe", "edgecipher", "timm", "v12"): S[g], _ = singles(other[g][:30])
    res["singles"] = S; [print(k, v) for k, v in S.items()]
    save("r2_gib_inner", res)


if __name__ == "__main__":
    sys.exit(main())
