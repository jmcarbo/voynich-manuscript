"""Which controls could the edge tests have detected? Covariates of power, joined to results.

Dependence beyond the two edge signs can only be seen if tokens repeat (the learnt
directions need recurring types) and if tokens have material outside their first two
and last two signs. For every corpus measured within hands this table gives
  repeat   share of tokens whose type occurs 20 or more times
  inner    share of tokens with five or more signs (EVA benches joined)
  edge2    within-hand dependence at edge 2 (r1_crypt_within_hand), and where
           available the excess over line shuffles (r1_crypt_calibrate)
Message-carrying controls are marked. Prints the table sorted by edge2.
Usage: python -m investigation.r1_crypt_power
"""

import json
from collections import Counter
from pathlib import Path

from investigation import r1_crypt_lib as lib
from investigation.common import save, words
from investigation.r1_crypt_dependence import load

R = Path(__file__).parent / "results"
NO_MESSAGE = ("ZL", "IT", "ZLjoined", "timm", "v12", "v13", "gibberish")

if __name__ == "__main__":
    hand = json.loads((R / "r1_crypt_within_hand.json").read_text())
    cal = json.loads((R / "r1_crypt_calibrate.json").read_text())
    table = {}
    for name, r in hand.items():
        ws = words(load(name))
        n = Counter(ws)
        table[name] = {
            "message": "unknown" if name.startswith(("ZL", "IT")) else not name.startswith(NO_MESSAGE),
            "repeat": sum(c for c in n.values() if c >= 20) / len(ws),
            "inner": sum(len(lib.glyphs(w)) >= 5 for w in ws) / len(ws),
            "edge1": r["mean"]["edge1"], "edge2": r["mean"]["edge2"],
            "edge2_excess_line": [cal[name]["mean_line"][2], cal[name]["sd_line"][2]] if name in cal else None,
            "edge1_excess_line": [cal[name]["mean_line"][1], cal[name]["sd_line"][1]] if name in cal else None,
        }
    save("r1_crypt_power", table)
    for k, v in sorted(table.items(), key=lambda kv: kv[1]["edge2"][0]):
        ex = v["edge2_excess_line"]
        print(f"{k:28s} message={str(v['message']):7s} repeat {v['repeat']:.2f} inner {v['inner']:.2f} "
              f"edge1 {v['edge1'][0]:5.2f} edge2 {v['edge2'][0]:5.2f}({v['edge2'][1]:.2f})"
              + (f"  excess e1 {v['edge1_excess_line'][0]:5.2f} e2 {ex[0]:5.2f}({ex[1]:.2f})" if ex else ""))
