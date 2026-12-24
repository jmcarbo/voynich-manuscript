"""Round 3 review (lens: cryptologist arguing for a message). Does the attack lane's exclusion of 'the differential
glyph-sum cipher' (attack-1) and of feature-keyed homophonic ciphers (attack-2) cover the contest's surviving cell E
(glyph sums mod 100, homophonic differences, one letter per word), the best message hypothesis left standing?

Method: write E texts and no-message texts with the contest generator at the thetas fitted to ZL Currier B (fit half 0),
same seeds, then
 (1) run attack (a) unchanged (staged beam, moduli 21-26) and compare J with the stored null range and tau;
 (2) compute J at E's TRUE key (n = 100): H(class) - H(class difference) - how much a perfect key search could see;
 (3) run attack (b) on the (first, last) cells (Latin model) and compare with the stored tau;
 (4) a candidate objective a future attack could use: plug-in mutual information of successive class differences,
     I(d_i; d_i+1), minus its within-text shuffle mean, at the TRUE key, for E texts and for no-message texts scored
     with the same key. If E stands far above, an attack on this class is possible in principle (key search aside).
Prediction (before running): (1) and (3) null-like, (2) about 0, (4) clearly positive for E only.
Run: python -m investigation.r3_review_msg_ecover
"""
import json
import time

import numpy as np

import investigation.r3_attack_lib as A
from investigation import r3_contest_lib as X
from investigation.common import save
from investigation.r1_prod_edges import segments


def H(x, n):
    p = np.bincount(x, minlength=n) / len(x); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mi(a, b, n):
    T = np.zeros((n, n)); np.add.at(T, (a, b), 1); T /= T.sum(); e = T.sum(1, keepdims=True) * T.sum(0, keepdims=True); m = T > 0
    return float((T[m] * np.log2(T[m] / e[m])).sum())


def mi_excess(d, n, rng, k=20):
    o = mi(d[:-1], d[1:], n); s = []
    for _ in range(k):
        p = rng.permutation(d); s.append(mi(p[:-1], p[1:], n))
    return o - float(np.mean(s)), float(np.std(s))


def main():
    t0 = time.time()
    C = X.Corpus(segments("ZL"), "B", fit=0)
    R = json.load(open("investigation/results/r3_contest.json"))["cells"]["ZL0"]
    thE, th0 = np.array(R["Eh@1.0"]["theta"]), np.array(R["none"]["theta"])
    stA = json.load(open("investigation/results/r3_attack_a.json"))["B|18900"]
    stB = json.load(open("investigation/results/r3_attack_b.json"))["B|18900"]
    nulls = [k for k in stA["scores"] if k.startswith(("gen_none", "v1", "shuf", "timm"))]
    out = dict(tau_a=stA["tau"]["J"], null_a=[min(stA["scores"][k]["J"] for k in nulls), max(stA["scores"][k]["J"] for k in nulls)],
               tau_b_AZ_la=stB["tau"]["AZ|la"], rows=[])
    print("corpus", C.N, round(time.time() - t0, 1), flush=True)
    rng = np.random.default_rng(5)
    for i, src in enumerate(["la_vulgate_nt", "it_dante"]):
        seed = 1234 + i
        made = C.make(thE, X.CELL["Eh@1.0"], seed, source=src, full=True)
        w, car, sym, S, ext, diff = made
        acc = X.decode(C, made)
        cls = ext[C.f["hand"] * len(C.types) + w]
        d = (cls[1:] - cls[:-1]) % 100
        Jtrue = H(cls, 100) - H(d, 100)
        lett = C.hom[d]
        Jlet = H(cls, 100) - H(lett, 100)
        w0 = C.make(th0, X.CELL["none"], seed)
        c0 = ext[C.f["hand"] * len(C.types) + w0]; d0 = (c0[1:] - c0[:-1]) % 100
        row = dict(source=src, reader_acc=round(acc, 4), N=int(len(w)), J_true_key_n100=round(Jtrue, 4), J_true_key_none_text=round(H(c0, 100) - H(d0, 100), 4),
                   J_if_reader_maps_to_letters=round(Jlet, 3))
        for tag, ww in (("E", w), ("none", w0)):
            tok = [C.types[x] for x in ww]
            best = max((A.dsum_beam(tok, n)["J"], n) for n in (21, 22, 23, 24, 25, 26))
            sb, _ = A.solve(A.cells(tok, "AZ"), A.lm("la"), seed=11)
            row[f"attack_a_J_{tag}"] = [round(best[0], 4), best[1]]
            row[f"attack_b_AZ_la_{tag}"] = round(sb, 4)
            print(src, tag, "a", row[f"attack_a_J_{tag}"], "b", row[f"attack_b_AZ_la_{tag}"], round(time.time() - t0, 1), flush=True)
        mE = mi_excess(d, 100, rng); m0 = mi_excess(d0, 100, rng)
        row["MI_succ_diff_excess_E"] = [round(mE[0], 4), round(mE[1], 4)]
        row["MI_succ_diff_excess_none_same_key"] = [round(m0[0], 4), round(m0[1], 4)]
        out["rows"].append(row)
        print(row, flush=True)
    out["sec"] = round(time.time() - t0, 1)
    save("r3_review_msg_ecover", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
