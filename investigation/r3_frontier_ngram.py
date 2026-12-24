"""Higher-order edge structure (r2_edge_ngram3's statistic, unchanged) for the frontier candidates, with 12
calibrators of known zero instead of 4.

Statistic: o45 = beyond(4) + beyond(5): n-gram gain at orders 4-5 of the edge stream (F, L, F, L...) beyond 5 draws
of a narrow boundary-rule null of the same text; trained on one half of the sheets, scored on the other (held, and
swapped). Calibrators: ZL's own lines re-ordered by the fitted boundary rule (r2_edge_ngram3.calibrator), seeds
101-112. Texts: ZL, IT, the no-message habit field of r3_frontier_lib (full frame), and the cipher constructions
named on the command line (full-frame codes saved by r3_frontier_sweep).
DECISION, fixed before the run: a text is HO-compatible with the manuscript if |o45 - o45_ZL| <= 2 sqrt(sd^2 +
sd_cal^2) on BOTH held and swap (two-sided), sd its own null sd, sd_cal the calibrators' spread; it is 'disfavoured
by higher orders' if o45 - o45_ZL exceeds that on both. The manuscript shows higher-order structure if its o45
exceeds the calibrator mean by 2 sd_cal on both splits.
Run: python -m investigation.r3_frontier_ngram lang:key ...   (key as in sweep, e.g. la_pliny:4x2_single)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from investigation import r2_edge_lib as E
from investigation import r3_frontier_lib as X
from investigation.common import save, voynich
from investigation.r2_edge_ngram2 import per_split
from investigation.r2_edge_ngram3 import calibrator
from investigation.common import SCRATCH

SCR = SCRATCH / "r3_frontier"

if __name__ == "__main__":
    t0 = E.Text(voynich("ZL"))
    out = SCR / "ngram.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    names = ["ZL", "IT"] + [f"calib:{s}" for s in range(101, 113)] + ["control"] + sys.argv[1:]
    tic = time.time()
    for name in names:
        if name in res:
            continue
        if name == "ZL":
            t = t0
        elif name == "IT":
            t = E.Text(voynich("IT"))
        elif name.startswith("calib:"):
            t = calibrator(t0, int(name[6:]))
        elif name == "control":
            from investigation.r3_frontier_sweep import setup
            fr, fields, _, _, _ = setup()
            xs = json.loads((SCR / "sweep_base.json").read_text())["ctrl_xs"]
            F, L = X.generate(fr, fields, xs, np.ones(len(t0.n), bool), np.random.default_rng(21))
            t = E.from_codes(t0, F, L)
        else:
            lang, key = name.split(":")
            z = np.load(SCR / f"codes_{lang}.npz")[key].astype(int)
            t = E.from_codes(t0, z[0], z[1])
        orders = E.rule_null(t, np.random.default_rng(8), 5, False)
        res[name] = {"held": per_split(t, orders, 0, 1), "swap": per_split(t, orders, 1, 0)}
        out.write_text(json.dumps(res, indent=1))
        print(f"{name:28s} held o45 {res[name]['held']['o45']}({res[name]['held']['o45_sd']}) swap o45 {res[name]['swap']['o45']}({res[name]['swap']['o45_sd']}) [{time.time() - tic:.0f}s]", flush=True)
    cal = [k for k in res if k.startswith("calib:")]
    summ = {}
    for sp in ("held", "swap"):
        c = np.array([res[k][sp]["o45"] for k in cal])
        summ[sp] = {"calib_mean": round(float(c.mean()), 1), "calib_sd": round(float(c.std(ddof=1)), 1), "n_calib": len(c)}
    for k in res:
        if k.startswith("calib:"):
            continue
        v = {}
        for sp in ("held", "swap"):
            s, m, sc = res[k][sp], res["ZL"][sp], summ[sp]["calib_sd"]
            v[sp] = {"o45": s["o45"], "minus_ZL": round(s["o45"] - m["o45"], 1),
                     "z_vs_ZL": round((s["o45"] - m["o45"]) / np.hypot(s["o45_sd"], sc), 2),
                     "z_vs_calib": round((s["o45"] - summ[sp]["calib_mean"]) / sc, 2)}
        v["compatible"] = bool(all(abs(v[sp]["z_vs_ZL"]) <= 2 for sp in ("held", "swap")))
        v["disfavoured"] = bool(all(v[sp]["z_vs_ZL"] > 2 for sp in ("held", "swap")))
        summ[k] = v
        print(k, v, flush=True)
    res["summary"] = summ
    out.write_text(json.dumps(res, indent=1))
    save("r3_frontier_ngram", res)
