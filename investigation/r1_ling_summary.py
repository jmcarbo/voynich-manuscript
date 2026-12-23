"""Which measures separate texts with and without a message, and where does the manuscript fall?

Reads results of r1_ling_tokens and r1_ling_order. Per frame and measure:
 AUC_nf   P(natural > message-free), one block per language; free = Timm's program (5 runs),
          grille (2), v12, v13. AUC_all: natural + Naibbe (message) against message-free.
 rank     manuscript's rank among the natural controls (1 = lowest of n+1).
0.5 = no separation; 0 or 1 = complete separation. v12/v13 were fitted to the manuscript.
"""
import json
from pathlib import Path

import numpy as np

from investigation.common import save

R = Path(__file__).parent / "results"
TOK = ["rep1", "rep1_top15", "near1", "rep2", "rep3", "bi_line", "bi_page", "MI_page", "MI_junc", "MI_page_lag2", "MI_page_lag5", "tri_line", "R_top", "R_mid", "fc", "R_edit1", "spec", "asym", "form_ctx", "nb_tok", "types"]
ORD = ["coll_J1", "rep_J1", "coll_J2", "rep_J2", "dgain1", "dgain2"]


def auc(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None]
    return float((a > b).mean() + 0.5 * (a == b).mean())


if __name__ == "__main__":
    out = {}
    for frame in ("S", "H", "B", "BB"):
        for src, keys in (("tokens", TOK), ("order", ORD)):
            f = R / f"r1_ling_{src}_{frame}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            print(f"\n== {frame} {src}\n{'measure':14}{'ZL':>8}{'IT':>8} |{'natural min':>12}{'med':>7}{'max':>7} |{'free min':>9}{'med':>7}{'max':>7} |{'naibbe':>8}{'-':>1}{'':>7} | AUC_nf AUC_all rank ZL")
            for k in keys:
                g = {q: [r[k] for n, r in d.items() if r["kind"] == q and k in r and (q != "natural" or n.endswith("#0"))] for q in ("natural", "free", "cipher")}
                n, fr, c = (np.array(g[q]) for q in ("natural", "free", "cipher"))
                z, i = d["ZL"][k], d["IT"][k]
                out[f"{frame}:{k}"] = o = {"ZL": z, "IT": i, "natural": [n.min(), float(np.median(n)), n.max()], "free": [fr.min(), float(np.median(fr)), fr.max()], "naibbe": [c.min(), c.max()], "auc_nf": auc(n, fr), "auc_all": auc(np.r_[n, c], fr), "rank": int((n < z).sum()) + 1, "n_nat": len(n)}
                print(f"{k:14}{z:8.2f}{i:8.2f} |{n.min():12.2f}{np.median(n):7.2f}{n.max():7.2f} |{fr.min():9.2f}{np.median(fr):7.2f}{fr.max():7.2f} |{c.min():8.2f} {c.max():7.2f} |{o['auc_nf']:7.2f}{o['auc_all']:7.2f}  {o['rank']}/{len(n) + 1}")
    save("r1_ling_summary", json.loads(json.dumps(out, default=float)))
