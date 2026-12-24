"""Round 3 attack: compact summary of r3_attack_{a,b,c}.json under the pre-set rule of r3_attack_run.

For every frame, size and class: power (share of positive controls above tau; share READ, i.e. >= 60% of
letters or, for the fold, both class accuracies >= 0.9), and the manuscript's margin to the null range:
margin = max over attack cells of (score - tau); null_gap = max over cells of (score - max null score).
"""
import json
from pathlib import Path

import numpy as np

from investigation.common import save
from investigation.r3_attack_run import MS, NULLS

R = Path(__file__).parent / "results"


def main():
    out = {}
    for part in ("b", "c", "a"):
        f = R / f"r3_attack_{part}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        for key, v in d.items():
            sc, tau = v["scores"], v["tau"]
            nulls = [k for k in sc if k in NULLS]
            row = dict(loo_false_alarms=v["loo_false_alarms"], n_nulls=len(nulls))
            for m in MS + ["naibbe"]:
                if m in sc:
                    row[m] = dict(margin=round(max(sc[m][c] - tau[c] for c in tau), 4),
                                  null_gap=round(max(sc[m][c] - max(sc[k][c] for k in nulls) for c in tau), 4),
                                  best=max(((c, sc[m][c]) for c in tau), key=lambda z: z[1] - tau[z[0]]), verdict=v["verdict"][m])
            nullrange = {c: [round(min(sc[k][c] for k in nulls), 4), round(max(sc[k][c] for k in nulls), 4)] for c in tau}
            row["null_range"] = nullrange if part != "b" else {c: nullrange[c] for c in tau if c.endswith("|la")}
            pos = {}
            for k in sc:
                if not k.startswith("pos"):
                    continue
                _, des, lang, rate, err = k.split("|")
                if part == "b":
                    acc = max(v["decode_acc"].get(f"{k}|{p}", 0) for p in ("AZ", "AZG", "AZL")); read = acc >= 0.6
                elif part == "c":
                    a = v["class_acc"][k]; acc = [a["first"], a["last"]]; read = min(acc) >= 0.9
                else:
                    acc = v["info"][k]["decode_acc"]; read = acc >= 0.6
                pos[f"{des}|{lang}|{rate}|{err}"] = dict(detected=v["verdict"][k] == "detected/lead", read=bool(read), acc=acc,
                                                       margin=round(max(sc[k][c] - tau[c] for c in sc[k] if c in tau), 4))
            row["positives"] = pos
            out[f"{part}|{key}"] = row
            dets = {}
            for k, p in pos.items():
                dets.setdefault(k.split("|")[0] + "|" + k.split("|")[3], []).append((p["detected"], p["read"]))
            print(part, key, "FA", row["loo_false_alarms"], "| ZL", row.get("ms_ZL", {}).get("margin"), "IT", row.get("ms_IT", {}).get("margin"),
                  "| power", {k: f"{sum(a for a, _ in x)}/{len(x)} read {sum(b for _, b in x)}" for k, x in dets.items()})
    save("r3_attack_summary", out)


if __name__ == "__main__":
    main()
