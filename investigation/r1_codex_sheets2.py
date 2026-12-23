"""Extra controls for r1_codex_sheets (same space, same strata).

1 Readable texts poured (a) nested as now bound, (b) loose sheets in shelf order, (c) loose sheets whose
  order was then scrambled over the whole book. Under (a) 1v|2r is not special except in the middle
  sheet; under (b) and (c) 1v|2r and the two sides of a leaf exceed 1r|2v by a clear margin.
  A sheet used as one batch gives equal excess in all pair types, whatever the text.
2 Placebo for the reordering gain: under the loose-sheet reading, 2v of one sheet meets 1r of the next.
  1v with the next 2r, or 1r with the next 1r, never meet. If these placebo links gain as much from
  choosing the best order, the gain reflects uneven vocabulary between pages, not a recovered order.
"""
import json
import numpy as np
from collections import defaultdict
from itertools import permutations
import pathlib
src = pathlib.Path(__file__).with_name("r1_codex_sheets.py").read_text().rsplit("\nmain()", 1)[0]
exec(compile(src, "r1_codex_sheets", "exec"))

def gains(pages, S, q):
    k = [v for key, v in SH.items() if key[0] == q]; P = np.array(list(permutations(range(len(k))))); r = {}
    if any(f"f{i}{s}" not in pages for v in k for i in v for s in "rv"): return None
    E = {(j, i, s): S.emb(pages[f"f{v[i]}{s}"]) for j, v in enumerate(k) for i in (0, 1) for s in "rv"}
    for n, (x, y) in {"true_link_2v_1r": ((1, "v"), (0, "r")), "placebo_1v_2r": ((0, "v"), (1, "r")), "placebo_1r_1r": ((0, "r"), (0, "r")), "placebo_2v_2v": ((1, "v"), (1, "v"))}.items():
        M = np.array([[sim(E[(a, *x)], E[(b, *y)]) if a != b else 0 for b in range(len(k))] for a in range(len(k))]); s = M[P[:, :-1], P[:, 1:]].mean(1); r[n] = round(float(s.max() / s.mean() - 1), 3)
    return r

out = {}; size = {p: len(w) for p, w in pagewords(voynich()).items()}
for ed in ("ZL", "IT"):
    pg = pagewords(voynich(ed)); S = Space(pg); out[ed] = {q: gains(pg, S, q) for q in ("M", "T")}; print(ed, out[ed])
od = [p for p in singulion_order() if size.get(p)]; st = set(od); nested = [p for p in dict.fromkeys(META) if p in st]
rows = defaultdict(list); G = defaultdict(list)
for n in natural_names():
    ws = words(natural(n)); rng = np.random.default_rng(8)
    if len(ws) < sum(size[p] for p in od): continue
    keys = [SH[k] for k in SH]; keys = [keys[i] for i in rng.permutation(len(keys))]; scr = [p for a, b in keys for p in (f"f{a}r", f"f{a}v", f"f{b}r", f"f{b}v") if p in st]
    for lab, o in (("nested", nested), ("loose", od), ("loose_scrambled", scr)):
        r = profile(pour(ws, o, size), rng); r.pop("raw"); rows[lab].append([r[k] for k in ("confol", "inner_1v2r", "outer_1r2v", "diag_rr", "diag_vv", "inner_minus_outer")])
    d = pour(ws, od, size); S = Space(d)
    for q in ("M", "T"):
        g = gains(d, S, q)
        if g: G[q].append(list(g.values()))
out["natural"] = {k: dict(texts=len(v), mean=np.round(np.mean(v, 0), 3).tolist(), sd=np.round(np.std(v, 0), 3).tolist(), columns="confol inner_1v2r outer_1r2v diag_rr diag_vv inner_minus_outer") for k, v in rows.items()}
out["natural_gain_true_vs_placebo"] = {q: dict(mean=np.round(np.mean(v, 0), 3).tolist(), true_link_largest=int(sum(max(x) == x[0] for x in v)), texts=len(v)) for q, v in G.items()}
print(json.dumps(out["natural"], indent=1)); print(out["natural_gain_true_vs_placebo"]); save("r1_codex_sheets2", out)
