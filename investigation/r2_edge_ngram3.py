"""Higher-order edge structure along the cipher frontier, with the boundary-rule null CALIBRATED on texts of
known zero (follow-up to r2_edge_ngram2, whose single calibrator ZLnull scored +25 at orders 4+5).

Calibrators: 4 versions of the manuscript's own lines, re-ordered by the narrow boundary rule fitted to ZL,
each from a separate chain mixed 3000 extra sweeps (true structure beyond the rule: 0). Their spread gives the
null distribution of the statistic for a text of the manuscript's make-up; their mean is the bias.
Statistic: o45 = beyond(4) + beyond(5) under the NARROW rule, 5 null draws per text, mbit per token,
held-out half (train tuning half) and swapped halves; also beyond(3) (the F1/L1 effect, not new).
Ciphers: single-key, reading-order frontier points of r2_edge_fitted (beta as fitted there), 5 languages.
DECISION, fixed before the run: a construction is 'disfavoured by higher orders' if its o45 minus the
manuscript's o45 exceeds 2 x sqrt(sd_cipher^2 + sd_calib^2) on BOTH held and swap, where sd_calib is the
spread of the 4 calibrators. The manuscript 'shows higher-order structure' if its o45 exceeds the
calibrator mean by 2 sd_calib on both splits. Tests counted: 1 per construction, 1 for the manuscript (and IT).
Run: python -m investigation.r2_edge_ngram3
"""
import json
import sys
from pathlib import Path

import numpy as np

from investigation import r2_edge_lib as E
from investigation.common import save, voynich
from investigation.r2_edge_frontier import taste
from investigation.r2_edge_ngram import build
from investigation.r2_edge_ngram2 import per_split

FIT = json.loads((Path(__file__).parent / "results" / "r2_edge_fitted.json").read_text())


def calibrator(t, seed):
    rng = np.random.default_rng(seed)
    order = t.order()
    for b in E.BLOCK:
        rule = E.Rule(t, t.block == b, rng)
        rule.run(3000)
        order[rule.rows] = rule.sample()[rule.rows]
    return E.from_codes(t, t.take("F", order), t.take("L", order))


def frontier_names():
    out = []
    for lang in ("la_pliny", "it_dante", "de_herbarium", "en_culpeper_herbal", "fi_kalevala"):
        for x in FIT[lang]["single"]["grid"]:
            if x["q"] == 0 and (x["kF"], x["kL"]) in ((8, 4), (4, 4), (4, 2)) and x["match"]:
                out.append(f"cipher:{lang}:{x['kF']}:{x['kL']}:{x['beta']}:0:0:0")
    return out


if __name__ == "__main__":
    t0 = E.Text(voynich("ZL"))
    G = taste(t0, E.sheet_half(t0) == 0)
    names = sys.argv[1:] or ["ZL", "IT"] + [f"calib:{s}" for s in (101, 102, 103, 104)] + frontier_names()
    res = {}
    for name in names:
        t = calibrator(t0, int(name[6:])) if name.startswith("calib:") else build(name, t0, G)
        orders = E.rule_null(t, np.random.default_rng(8), 5, False)
        res[name] = {"held": per_split(t, orders, 0, 1), "swap": per_split(t, orders, 1, 0)}
        r = res[name]
        print(f"{name:36s} held {r['held']['beyond_o2_o5']} o45 {r['held']['o45']}({r['held']['o45_sd']}) | swap {r['swap']['beyond_o2_o5']} o45 {r['swap']['o45']}({r['swap']['o45_sd']})", flush=True)
    cal = [k for k in res if k.startswith("calib:")]
    summary = {}
    for split in ("held", "swap"):
        c = np.array([res[k][split]["o45"] for k in cal])
        summary[split] = {"calib_mean": round(float(c.mean()), 1), "calib_sd": round(float(c.std(ddof=1)), 1)}
    for k in res:
        if k.startswith("cipher:") or k in ("ZL", "IT"):
            v = {}
            for split in ("held", "swap"):
                s, ms = res[k][split], res["ZL"][split]
                sc = summary[split]["calib_sd"]
                v[split] = {"minus_ZL": round(s["o45"] - ms["o45"], 1), "z_vs_ZL": round((s["o45"] - ms["o45"]) / np.hypot(s["o45_sd"], sc), 2),
                            "z_vs_calib": round((s["o45"] - summary[split]["calib_mean"]) / sc, 2)}
            v["disfavoured"] = bool(all(v[x]["z_vs_ZL"] > 2 for x in ("held", "swap")))
            summary[k] = v
            print(k, v, flush=True)
    res["summary"] = summary
    save("r2_edge_ngram3", res)
