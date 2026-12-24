"""Review (statistics), frontier: '16x8 never passes, at any null rate' rests on ONE writer seed and one strength fit per point, and
several misses are 4-24% outside a band. Same constructions, same bands and judge, but 3 strength fits x 4 writer seeds.
For scale: how often does the no-message control, refitted and re-written the same way, pass its own bands (which were built
from 6 seeds of ONE fit)? Rule fixed before the run: 'never passes' stands if under 10% of the 12 runs pass; if a
readable point passes at least half as often as the control, the exclusion at that point is refuted.
Run: python -m investigation.r3_review_stats_frontierseeds"""
import json
import time

import numpy as np

from investigation import r3_frontier_lib as X
from investigation.common import natural_text
from investigation.r3_frontier_sweep import KEYS, SCR, evaluate, judge, setup

t0 = time.time(); fr, fields, lex, tune, held = setup(); base = json.loads((SCR / "sweep_base.json").read_text()); ms, bd = base["ms_held"], base["bands"]


def runs(name, cls=None, gF=None, gL=None):
    P, F, M, f1 = 0, {}, [], []
    for a in range(3):
        xs, _ = X.fit_strength(fr, fields, tune, np.random.default_rng(300 + a), *((cls, gF, gL) if cls is not None else ()))
        for b in range(4):
            s = evaluate(fr, fields, lex, xs, held, 1000 + 10 * a + b, cls, gF, gL)[0]; j = judge(s, ms, bd); P += j["pass"]; M.append(j["misfit"]); f1.append(s["F1"])
            for k in j["fails"]:
                F[k] = F.get(k, 0) + 1
    print(f"{name:28s} pass {P}/12 misfit median {np.median(M):.2f} range {min(M):.2f}-{max(M):.2f} fails {F} F1 mean {np.mean(f1):.0f} sd {np.std(f1):.0f} [{time.time()-t0:.0f}s]", flush=True)


runs("control, no message")
for lang in ("la_pliny", "it_dante", "en_culpeper_herbal"):
    Pl = X.Plain(fr, natural_text(lang)); sw = json.loads((SCR / f"sweep_{lang}.json").read_text()); a = sw["16x8:single"]["assign"]
    gF, gL = X.glyph_classes(fr, 16, "F", a, tune), X.glyph_classes(fr, 8, "L", a, tune)
    for q in (0.7, 0.85):
        c, r = Pl.classes(16, 8, q, False, False, 1); runs(f"{lang[:8]} 16x8 nulls {q} {r:.2f} bits", c, gF, gL)
