"""Joined contest, part 3, the decisive question: can ANY statistic tell a habit-preserving dense message from no message?

Texts: 200 no-message texts at the no-message parameters fitted to the manuscript (u0), and 200 for each carrier, in two
settings. OVERLAY: carrier at u0, the writer simply adds the cipher to his habits. TUNED: carrier at its own parameters
fitted to the manuscript (so both sides imitate the same object). Fresh plaintexts throughout (Dante, Cruydeboeck, Vulgate).
Statistics: the contest's 15 on the whole text, plus 12 that were never part of the contest: Rule 2 (sh then q), its
reverse, types used once, share of the commonest word, share of the ten commonest, word entropy, compressed size (lzma) of
the text and of the word stream, exact repeats 4-10 words apart, word-length autocorrelation at lag 1, information between
two glyphs before and two glyphs after a word space, and between the middles of neighbouring words.
Each statistic: AUC folded to >= .5. Combined: 10-fold cross-validated linear discriminant on all 27.
DECISION RULE (before the run): a carrier is SEEN if the combined AUC >= .80 in both settings; HIDDEN if the combined AUC
<= .65 in at least one setting, because the writer may choose that setting; else PARTLY SEEN.
KEY-KNOWING CHECK: with the true key every D or E text decodes to its plaintext, so the information is there; the question is
only whether these statistics feel it.
PLACEMENT: where the manuscript falls on the combined discriminant, as a likelihood ratio (normal fit) of carrier to none.
PREDICTIONS: Eh@1.0 hidden (combined <= .65) in the tuned setting; Dh@1.0 seen through J; F4h@1.0 partly seen; Wh, Nh, Ph, DNh seen.
Tests counted: 27 statistics x carriers x 2 settings, for description; the rule uses only the combined AUC.
Run: ED=ZL FIT=0 python -m investigation.r3_contest_separate
"""
import json
import lzma
import sys
from collections import Counter

import numpy as np

from investigation import r3_contest_lib as X
from investigation import r3_contest_run as R

N = 200
EXTRA = "shq qsh hapax top1 top10 Hword zip_text zip_words rep4_10 lenac two_two midmid".split()
ALL = X.NAMES + EXTRA


def extra(C, w):
    """The 12 statistics outside the contest (integer codes throughout; every pair is word, next word in reading order)."""
    f = C.f; n = len(w); cnt = np.bincount(w); c = np.sort(cnt[cnt > 0])[::-1]; p = c / n; A, Z, M = C.a["A"], C.a["Z"], C.a["M"]
    if not hasattr(C, "_len"):
        i = np.arange(n - 1); C._i = i[(f["seg"][i] == f["seg"][i + 1]) & (f["clean"][i] == 1)]; C._len = np.array([len(x) for x in C.types], float)
        g = [X.LB.U.findall(x) for x in C.types]; C._a2 = np.unique(["".join(x[:2]) for x in g], return_inverse=True)[1]; C._z2 = np.unique(["".join(x[-2:]) for x in g], return_inverse=True)[1]
        C._ix = {x: int(np.where(C.uA == x)[0][0]) for x in ("sh", "q") if (C.uA == x).any()}
    i = C._i; k = f["str"][i] * 64 + Z[w[i]]; a, b = A[w[i]], A[w[i + 1]]; nk = np.bincount(k, minlength=256) + 1e-9

    def lift(x, y):
        ex = np.bincount(k, weights=a == x, minlength=256) * np.bincount(k, weights=b == y, minlength=256) / nk; return np.log((np.sum((a == x) & (b == y)) + 1) / (ex.sum() + 1))
    sh, q = C._ix.get("sh", -1), C._ix.get("q", -1); L = C._len[w]; L0 = L - L.mean(); rep = np.mean([np.mean((w[:-d] == w[d:])[f["page"][:-d] == f["page"][d:]]) for d in range(4, 11)])
    top = np.argsort(-np.bincount(M[w]))[:60]; m = np.full(len(C.uM), 60); m[top] = np.arange(60); rng = np.random.default_rng(1); a2, b2, u, v = C._z2[w[i]], C._a2[w[i + 1]], m[M[w[i]]], m[M[w[i + 1]]]
    return [lift(sh, q), lift(q, sh), np.log((c == 1).sum()), p[0], p[:10].sum(), -(p * np.log2(p)).sum(), len(lzma.compress(" ".join([C.types[j] for j in w]).encode(), preset=1)),
            len(lzma.compress(w.astype(np.uint16).tobytes(), preset=1)), np.log(rep + 1e-4), (L0[i] * L0[i + 1]).mean() / L0.var(), X.info(a2, b2) - X.info(a2, rng.permutation(b2)), X.info(u, v) - X.info(u, rng.permutation(v))]


def batch(C, u, cell, base):
    out = []
    for i in range(N):
        w = C.make(X.theta(u), cell, base + 7919 * i, X.UNSEEN[i % 3]); out.append(np.r_[C.stats(w, -1, base + i), extra(C, w)])
    return np.array(out)


def lda(a, b, new=None):
    """10-fold cross-validated scores; also the score of a new text under the full fit."""
    x = np.r_[a, b]; y = np.r_[np.zeros(len(a)), np.ones(len(b))]; k = np.r_[np.arange(len(a)), np.arange(len(b))] % 10; s = np.zeros(len(x))

    def w(x, y):
        mu, sd = x.mean(0), x.std(0) + 1e-9; z = (x - mu) / sd; S = np.cov(np.r_[z[y == 0] - z[y == 0].mean(0), z[y == 1] - z[y == 1].mean(0)].T) + .05 * np.eye(x.shape[1])
        v = np.linalg.solve(S, z[y == 1].mean(0) - z[y == 0].mean(0)); c = (z[y == 1].mean(0) + z[y == 0].mean(0)) / 2; return lambda t: ((t - mu) / sd - c) @ v
    for j in range(10):
        s[k == j] = w(x[k != j], y[k != j])(x[k == j])
    return s[y == 0], s[y == 1], None if new is None else float(w(x, y)(new[None])[0])


if __name__ == "__main__":
    C = R.corpus(); M = json.loads((X.OUT / f"ms_{R.tag}.json").read_text())["cells"]; lo = lambda n: (np.array(M[n]["theta"]) - X.LOW) / (X.HIGH - X.LOW)
    names = sys.argv[1:] or ["Eh@1.0", "Dh@1.0", "F4h@1.0", "F8h@1.0", "Lh@1.0", "Mh@1.0", "Gh@1.0", "Nh@1.0", "DNh@1.0", "Wh@1.0", "Ph@1.0"]
    o = np.r_[C.stats(C.ids, -1, 1), extra(C, C.ids)]; base = batch(C, lo("none"), X.CELL["none"], 10**6); again = batch(C, lo("none"), X.CELL["none"], 2 * 10**6)
    zo = (o - base.mean(0)) / base.std(0); res = {"ms_z_against_none": dict(zip(ALL, zo.round(1).tolist()))}; print(R.tag, "manuscript z against none", res["ms_z_against_none"], flush=True)
    for n in ["none(again)"] + names:
        for setting in (["same"] if n == "none(again)" else ["overlay", "tuned"]):
            t = again if setting == "same" else batch(C, lo("none") if setting == "overlay" else lo(n), X.CELL[n], 3 * 10**6)
            one = np.array([max(a := R.auc(base[:, j], t[:, j]), 1 - a) for j in range(len(ALL))]); s0, s1, sm = lda(base, t, o); c0, c1, _ = lda(base[:, :15], t[:, :15]); k = np.argsort(-one)[:4]
            ll = lambda x, s: -np.log(s.std()) - .5 * ((x - s.mean()) / s.std()) ** 2
            res[f"{n}|{setting}"] = dict(combined=round(R.auc(s0, s1), 3), contest15=round(R.auc(c0, c1), 3), best={ALL[j]: round(float(one[j]), 2) for j in k}, n_stats_over_75=int((one > .75).sum()),
                                         ms_log2_LR=round(float((ll(sm, s1) - ll(sm, s0)) / np.log(2)), 1), ms_score_percentile_none=round(float(np.mean(s0 <= sm)), 2), ms_score_percentile_carrier=round(float(np.mean(s1 <= sm)), 2))
            print(R.tag, n, setting, res[f"{n}|{setting}"], flush=True)
    (X.OUT / f"sep_{R.tag}.json").write_text(json.dumps(res))
