"""Joined contest, part 5: collect every part into results/r3_contest.json (scores from the scratch folder of r3_contest_lib).

Applies the rules written in r3_contest_run before the run: gate, compatible per direction, excluded = not compatible in both
directions of ZL. 'firm' adds: some p < .01 in each direction (100-200 bootstraps), so the verdict does not hang on p near .05.
Outcome against the predictions: 1 held (no message passes both ways). 2 held (Eh, Dh, F4h at 1.0 compatible). 3 see verdicts.
5 held for Eh; Dh as predicted higher. r3_contest_separate: prediction failed, design faulty (two no-message settings also
separate perfectly). r3_contest_sharp: with both sides tuned, E and F4 are still seen at 3-6 text-sds, so 'no statistic can
see it' is false for them; the manuscript itself is more than 30 text-sds from every cell, no message included.
Run: python -m investigation.r3_contest_report
"""
import json

from investigation import r3_contest_lib as X
from investigation.common import save

load = lambda n: json.loads((X.OUT / n).read_text()) if (X.OUT / n).exists() else None

if __name__ == "__main__":
    res = {"cells": {}, "verdict": {}}
    for t in ("ZL0", "ZL1", "IT0", "IT1", "NAIBBE0", "TIMM0"):
        m = load(f"ms_{t}.json")
        if m:
            res["cells"][t] = {n: {k: r[k] for k in ("D_fit", "p_fit", "D_test", "p_test", "n_boot", "theta")} | {"z_test_over_2.5": {a: b for a, b in r["z_test"].items() if abs(b) >= 2.5}, "rule2_ms_gen": [r["shq"]["sh>q"]["ms"], r["shq"]["sh>q"]["gen"]]} for n, r in m["cells"].items()}
            res.setdefault("observed", {})[t] = {k: m[k] for k in ("obs_fit", "obs_test", "raw_shq_reading_order")}
    ok = lambda r: r["p_fit"] >= .05 and r["p_test"] >= .05
    for ed in ("ZL", "IT"):
        a, b = res["cells"].get(ed + "0", {}), res["cells"].get(ed + "1", {})
        for n in a:
            if n in b:
                v = "compatible" if ok(a[n]) and ok(b[n]) else "undecided" if ok(a[n]) or ok(b[n]) else "excluded"
                firm = all(min(x[n]["p_fit"], x[n]["p_test"]) < .01 for x in (a, b)); res["verdict"].setdefault(ed, {})[n] = v + (" (firm)" if v == "excluded" and firm else "")
                print(ed, f"{n:8s}", res["verdict"][ed][n], [(x[n]["D_fit"], x[n]["p_fit"], x[n]["D_test"], x[n]["p_test"]) for x in (a, b)])
    res["recovery"] = {t: load(f"rec_{t}.json") for t in ("ZL0", "ZL1")}
    logs = lambda f: [x.split(" ", 2 if "sep" in f else 3) for x in (X.OUT / f).read_text().splitlines() if x.strip()]
    res["sharp_both_sides_tuned_10_habits"] = {x[2]: json.loads(x[3]) for x in logs("sharp_ab_10.log")}
    res["sharp_both_sides_tuned_9_habits_no_tau"] = {x[2]: json.loads(x[3]) for x in logs("sharp_ab_9.log")}
    res["sharp_manuscript"] = load("sharp_ms_ZL0.json"); res["neighbour_body_length"] = load("middle.json")
    sep = [x for x in (X.OUT / "sep0.log").read_text().splitlines() if x.startswith("ZL0") and "combined" in x]; res["separate_fixed_points"] = [x.replace("ZL0 ", "")[:150] for x in sep]
    save("r3_contest", res); import os
    print("size", os.path.getsize("investigation/results/r3_contest.json"))
