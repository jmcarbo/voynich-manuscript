"""Review (statistics), frontier: is the writer's fit fair to ciphers with nulls?

r3_frontier_lib.fit_strength matches PLUG-IN information (no bias correction). Message tokens put rare glyphs into the tables, which
inflates the plug-in first-to-first value, so the fit cuts the writer's first-to-first habit: at 95% nulls (5% message) the fitted strength is
.43-.57 against .82-.98 for no message, and held-out F1 falls to 11-36 against 50. The test then fails the cipher for lacking F1.
Repair: strengths are chosen on the TUNING half with the study's own corrected statistics and bands: a 5 x 5 grid between the
author's fitted strengths and the no-message strengths (one step for F1 and L1, one for T, ST, EN; geometric), least misfit
over 2 seeds. Then 12 fresh writer seeds on the HELD-OUT half, the study's bands and judge untouched.
Rule fixed before the run: a readable fold (16x8; 80-87% of words in Latin, Italian, English) 'passes' at a rate if at least
half of the 12 held-out runs pass (the refitted no-message control passed 12 of 12).
Run: python -m investigation.r3_review_stats_frontierfit"""
import json
import sys
import time

import numpy as np

from investigation import r3_frontier_lib as X
from investigation.common import natural_text, save
from investigation.r3_frontier_sweep import KEYS, SCR, evaluate, judge, setup

t0 = time.time(); fr, fields, lex, tune, held = setup(); base = json.loads((SCR / "sweep_base.json").read_text()); ms, mt, bd = base["ms_held"], base["ms_tune"], base["bands"]
X0 = {b: np.array(v) for b, v in base["ctrl_xs"].items()}; out = {}
for lang in ("la_pliny", "en_culpeper_herbal", "it_dante"):
    Pl = X.Plain(fr, natural_text(lang)); a = json.loads((SCR / f"sweep_{lang}.json").read_text())["16x8:single"]["assign"]
    gF, gL = X.glyph_classes(fr, 16, "F", a, tune), X.glyph_classes(fr, 8, "L", a, tune)
    for q in (0.3, 0.5, 0.7, 0.85):
        c, r = Pl.classes(16, 8, q, False, False, 1); xf, _ = X.fit_strength(fr, fields, tune, np.random.default_rng(300), c, gF, gL); best = None
        for l1 in np.linspace(0, 1, 5):
            for l2 in np.linspace(0, 1, 5):
                w = np.array([l2, l1, l1, l2, l2]); xs = {b: np.maximum(xf[b], .02) ** (1 - w) * X0[b] ** w for b in X0}
                m = np.mean([judge(evaluate(fr, fields, lex, xs, tune, 500 + s, c, gF, gL)[0], mt, bd)["misfit"] for s in range(2 if q > .4 else 1)])
                if best is None or m < best[0]:
                    best = (m, l1, l2, xs)
        P, F, M, f1 = 0, {}, [], []
        for s in range(12):
            e = evaluate(fr, fields, lex, best[3], held, 2000 + s, c, gF, gL)[0]; j = judge(e, ms, bd); P += j["pass"]; M.append(j["misfit"]); f1.append(e["F1"])
            for k in j["fails"]:
                F[k] = F.get(k, 0) + 1
        out[f"{lang}|16x8|nulls{q}"] = dict(rate_bits=round(r, 2), pass_of_12=int(P), misfit_median=round(float(np.median(M)), 2), fails=F, F1=round(float(np.mean(f1)), 1), step_F1L1=float(best[1]), step_TSTEN=float(best[2]), tune_misfit=round(float(best[0]), 2))
        print(lang, q, out[f"{lang}|16x8|nulls{q}"], f"{time.time()-t0:.0f}s", flush=True)
save("r3_review_stats_frontierfit", out)
