"""Applies the decision rule of r3_breaks_cross to the saved control values, prints the power, then the manuscript.
Run: python -m investigation.r3_breaks_verdict power     (controls only; written and run before `look`)
     python -m investigation.r3_breaks_verdict final     (adds the manuscript and saves the result)
"""
import json
import sys

import numpy as np

from investigation.common import save
from investigation.r3_breaks_cross import SCR

STATS = {"LLR rest": ("rest", 0), "LLR pair": ("pair", 0), "LLR page": ("page", 0), "lamR": ("lam", 1), "lamG": ("lam", 0)}
STRAIGHT = {"gap": ["a", "b", "n-a", "n-b"], "break": ["a", "n-a"], "para": ["a", "n-a"]}
STOPPED = {"gap": ["c", "n-c"], "break": ["b", "c", "n-b", "n-c"], "para": ["b", "c", "n-b", "n-c"]}
q = lambda x, p: float(np.quantile(x, p))


def verdict(v, s, r):
    if v > q(r, .975) and q(s, .025) <= v <= q(s, .975): return "CROSSES"
    if v < q(s, .025) and q(r, .025) <= v <= q(r, .975): return "STOPS"
    return "UNDECIDED" if q(s, .025) <= v <= q(s, .975) or q(r, .025) <= v <= q(r, .975) else "NEITHER"


def main(mode):
    P = json.loads((SCR / "power.json").read_text()); out = {}
    L = json.loads((SCR / "look.json").read_text()) if mode == "final" else {}
    for kind in ("break", "gap", "para"):
        for name, (e, j) in STATS.items():
            get = lambda k: np.array([x[f"{kind} {e}"][j] for x in P[k]])
            s, r = np.concatenate([get(k) for k in STRAIGHT[kind]]), np.concatenate([get(k) for k in STOPPED[kind]])
            pw = lambda k, w: round(float(np.mean([verdict(v, s, r) == w for v in get(k)])), 2)
            d = {"straight 2.5/50/97.5%": [round(q(s, p), 2) for p in (.025, .5, .975)], "restart 2.5/50/97.5%": [round(q(r, p), 2) for p in (.025, .5, .975)],
                 "right verdict": {**{k: pw(k, "CROSSES") for k in STRAIGHT[kind]}, **{k: pw(k, "STOPS") for k in STOPPED[kind]}},
                 "wrong verdict": {**{k: pw(k, "STOPS") for k in STRAIGHT[kind]}, **{k: pw(k, "CROSSES") for k in STOPPED[kind]}}}
            if kind != "gap":
                m = get("a2"); d["masked straight"] = {"2.5/50/97.5%": [round(q(m, p), 2) for p in (.025, .5, .975)], "called STOPS": pw("a2", "STOPS"), "called CROSSES": pw("a2", "CROSSES")}
            for ed, z in L.items():
                v = z[f"{kind} {e}"][j]
                d[ed] = {"value": v, "verdict": verdict(v, s, r), "share of straight controls as low": round(float(np.mean(s <= v)), 3), "share of restart controls as high": round(float(np.mean(r >= v)), 3), "full": z[f"{kind} {e}"]}
                if kind != "gap": d[ed]["share of masked controls as low"] = round(float(np.mean(m <= v)), 3)
            out[f"{kind} {name}"] = d; print(kind, name, *[f"\n     {a}: {b}" for a, b in d.items()], flush=True)
    if mode == "final":
        out["within lines"] = {ed: {k: v for k, v in z.items() if k.startswith("within")} for ed, z in L.items()}
        save("r3_breaks_cross", out)


if __name__ == "__main__":
    main(sys.argv[1])
