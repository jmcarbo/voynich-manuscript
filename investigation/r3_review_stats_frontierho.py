"""Review (statistics), frontier: do the 16x8 null-diluted ciphers that pass with fairly tuned strengths
(r3_review_stats_frontierfit) also pass the higher-order test of r3_frontier_ngram? Same statistic, calibrators and rule
(compatible if |z against ZL| <= 2 on both splits); read-only use of the stored calibrators.
Run: python -m investigation.r3_review_stats_frontierho"""
import json
import time

import numpy as np

from investigation import r2_edge_lib as E
from investigation import r3_frontier_lib as X
from investigation.common import natural_text, save, voynich
from investigation.r2_edge_ngram2 import per_split
from investigation.r3_frontier_sweep import SCR, setup

tic = time.time(); fr, fields, lex, tune, held = setup(); base = json.loads((SCR / "sweep_base.json").read_text()); ng = json.loads((SCR / "ngram.json").read_text())
R = json.load(open("investigation/results/r3_review_stats_frontierfit.json")); X0 = {b: np.array(v) for b, v in base["ctrl_xs"].items()}; t0 = E.Text(voynich("ZL")); out = {}
for lang, q in (("la_pliny", .7), ("it_dante", .7), ("la_pliny", .85), ("en_culpeper_herbal", .85), ("it_dante", .85)):
    k = f"{lang}|16x8|nulls{q}"; r = R[k]; Pl = X.Plain(fr, natural_text(lang)); a = json.loads((SCR / f"sweep_{lang}.json").read_text())["16x8:single"]["assign"]
    gF, gL = X.glyph_classes(fr, 16, "F", a, tune), X.glyph_classes(fr, 8, "L", a, tune); c, _ = Pl.classes(16, 8, q, False, False, 1)
    xf, _ = X.fit_strength(fr, fields, tune, np.random.default_rng(300), c, gF, gL); w = np.array([r["step_TSTEN"], r["step_F1L1"], r["step_F1L1"], r["step_TSTEN"], r["step_TSTEN"]])
    F, L = X.generate(fr, fields, {b: np.maximum(xf[b], .02) ** (1 - w) * X0[b] ** w for b in X0}, np.ones(len(t0.n), bool), np.random.default_rng(21), c, gF, gL)
    t = E.from_codes(t0, F, L); o = E.rule_null(t, np.random.default_rng(8), 5, False); v = {}
    for sp, ab in (("held", (0, 1)), ("swap", (1, 0))):
        s = per_split(t, o, *ab); m = ng["ZL"][sp]; v[sp] = dict(o45=float(s["o45"]), ZL=float(m["o45"]), z=round(float((s["o45"] - m["o45"]) / np.hypot(s["o45_sd"], ng["summary"][sp]["calib_sd"])), 2))
    v["compatible"] = all(abs(v[s]["z"]) <= 2 for s in ("held", "swap")); out[k] = v; print(k, v, f"{time.time()-tic:.0f}s", flush=True)
save("r3_review_stats_frontierho", out)
