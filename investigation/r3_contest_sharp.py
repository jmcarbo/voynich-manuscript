"""Joined contest, part 4: the decisive question asked properly, with both sides free to choose their habits.

Why: r3_contest_separate compared two FIXED parameter points and found every carrier perfectly separable (AUC 1.0), against
my prediction. That design cannot answer the question, because any two different settings of the habits separate too, with
or without a message. And the held-out contest is blunt: its surrogate error is several times the sampling error of one text.
So: does a no-message writer exist whose texts look like the message writer's (A), and does a message writer exist whose
texts look like the no-message writer's (B)?
Method: the target is the mean of 200 texts of one kind on 27 statistics (the contest's 15 on the whole text, plus 12 never
used in it). The other kind's 10 habits are tuned to it by rounds of 300, 300 and 700 texts in shrinking boxes (half-width .25,
.10, .04 of the prior box), each with a local quadratic surrogate, then 200 fresh texts are drawn at the best point.
Scores: cross-validated AUC of a linear discriminant between the two sets of 200 (all 27, and the contest's 15 alone);
delta = distance between the two means in units of one text's scatter; the statistics that stay furthest apart.
CONTROL: a no-message target at other habits, matched by a no-message writer the same way: what 'same process' looks like.
(First version: 300 texts in the last round. Its control, the only cell run, still had AUC .77, delta 1.2, so the tuning was
too coarse; the last round was enlarged before any carrier was seen.)
SECOND CHANGE, after seeing control (AUC .55, delta 0.4) and E with 9 habits (A delta 8.0, B 7.3, AUC 1.0): the gap was all in
word frequencies (entropy, share of the ten commonest words). A message flattens them, and the family gives no writer a
say in how strongly he prefers his common words: it copies the manuscript's own frequencies as the habit, which is right
only if there is no message. So every cell, no message included, now has a 10th habit tau (word-book weights to the power
tau, .7 to 1.7). Prediction for this version: E falls to delta < 2; D and L stay apart through J.
DECISION RULE, before the run (valid only if the control has AUC <= .65):
  HIDDEN if AUC(27) <= .65 in A or B; SEEN if AUC(27) >= .80 in both; else PARTLY SEEN. Same for the 15 alone.
PREDICTIONS: control <= .65. E (difference cipher with homophones) partly seen; D, L, G, M seen through repeated pairs (J);
F4 partly seen.
Mode ms: the same tuning with the MANUSCRIPT's 27 whole-text numbers as target, for each cell; delta^2 has about 27 - 10 = 17
degrees of freedom if the cell is true (95% point 27.6). In-sample, so it can only reject. It says whether any cell,
no message included, describes the manuscript at full sharpness.
Run: ED=ZL FIT=0 python -m investigation.r3_contest_sharp ab Eh@1.0 ... | ms none Eh@1.0 ...
"""
import json
import sys

import numpy as np
from scipy.optimize import minimize

from investigation import r3_contest_lib as X
from investigation import r3_contest_run as R
from investigation.r3_contest_separate import ALL, extra, lda


def texts(C, U, cell, seed, unseen):
    rng = np.random.default_rng(seed); out = []
    for i, u in enumerate(U):
        w = C.make(X.theta(u), cell, int(rng.integers(1 << 40)), X.UNSEEN[i % 3] if unseen else None); out.append(np.r_[C.stats(w, -1, i + 1), extra(C, w)])
    return np.array(out)


def quad(U):
    i, j = np.triu_indices(U.shape[1]); return np.concatenate([np.ones((len(U), 1)), U, U[:, i] * U[:, j]], 1)


def tune(C, cell, target, u0, seed, rounds=((.25, 300), (.10, 300), (.04, 700))):
    rng = np.random.default_rng(seed); c = np.clip(np.asarray(u0), 0, 1)
    for w, n in rounds:
        lo, hi = np.clip(c - w, 0, 1), np.clip(c + w, 0, 1); V = rng.random((n, len(c))); T = texts(C, lo + V * (hi - lo), cell, int(rng.integers(1 << 30)), False)
        F = quad(V); I = 1e-2 * np.eye(F.shape[1]); W = np.linalg.solve(F.T @ F + I, F.T @ T); r = (T - F @ W) * np.sqrt(n / (n - F.shape[1])); P = np.linalg.inv(np.cov(r.T) + 1e-12 * np.eye(len(target)))
        f = lambda v: float((lambda d: d @ P @ d)(target - (quad(v[None]) @ W)[0])); G = rng.random((3000, len(c))); D = target - quad(G) @ W; k = np.argsort(np.einsum("ij,jk,ik->i", D, P, D))[:4]
        b = min((minimize(f, G[j], bounds=[(0, 1)] * len(c), method="L-BFGS-B") for j in k), key=lambda m: m.fun); c = lo + b.x * (hi - lo)
    return c


def compare(a, b):
    """a, b: 200 x 27. AUC on 27 and on 15, distance of means in units of one text's scatter, worst statistics."""
    out = {}
    for k, m in (("27", slice(None)), ("15", slice(0, 15))):
        s0, s1, _ = lda(a[:, m], b[:, m]); S = (np.cov(a[:, m].T) + np.cov(b[:, m].T)) / 2; d = a[:, m].mean(0) - b[:, m].mean(0); p = len(d); q = d @ np.linalg.solve(S, d) - p * (1 / len(a) + 1 / len(b))
        out["AUC" + k] = round(R.auc(s0, s1), 2); out["delta" + k] = round(float(np.sqrt(max(q, 0))), 1)
    z = (b.mean(0) - a.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2); i = np.argsort(-np.abs(z))[:5]; out["worst"] = {ALL[j]: round(float(z[j]), 1) for j in i}
    return out


if __name__ == "__main__":
    C = R.corpus(); M = json.loads((X.OUT / f"ms_{R.tag}.json").read_text())["cells"]; lo = lambda n: np.r_[(np.array(M[n]["theta"]) - X.LOW) / (X.HIGH - X.LOW), .3]; none = X.CELL["none"]; mode = sys.argv[1]
    fo = X.OUT / f"sharp_{mode}_{R.tag}.json"; res = json.loads(fo.read_text()) if fo.exists() else {}
    base = texts(C, [lo("none")] * 200, none, 5, True) if mode == "ab" else None
    for n in sys.argv[2:]:
        if mode == "ab":
            if n == "control":  # no-message target at the other split's habits, tuned from the first split's
                M1 = json.loads((X.OUT / "ms_ZL1.json").read_text())["cells"]["none"]["theta"]; v = np.r_[(np.array(M1) - X.LOW) / (X.HIGH - X.LOW), .3]; t = texts(C, [v] * 200, none, 6, True); cell = none
            else:
                cell = X.CELL[n]; t = texts(C, [lo(n)] * 200, cell, 7, True)
            r = {"start": compare(t, base)}; u = tune(C, none, t.mean(0), lo("none"), 11); r["A no-message writer imitates it"] = {**compare(t, texts(C, [u] * 200, none, 12, False)), "theta": X.theta(u).round(2).tolist()}
            if n != "control":
                u = tune(C, cell, base.mean(0), lo(n), 13); r["B it imitates no message"] = {**compare(base, texts(C, [u] * 200, cell, 14, True)), "theta": X.theta(u).round(2).tolist()}
        else:
            o = np.r_[C.stats(C.ids, -1, 1), extra(C, C.ids)]; u = tune(C, X.CELL[n], o, lo(n), 21); t = texts(C, [u] * 200, X.CELL[n], 22, False); r = {"theta": X.theta(u).round(2).tolist()}
            for k, m in (("27", slice(None)), ("15", slice(0, 15))):
                d = o[m] - t[:, m].mean(0); r["delta2_" + k] = round(float(d @ np.linalg.solve(np.cov(t[:, m].T), d)), 1)
            z = (o - t.mean(0)) / t.std(0); r["z"] = {ALL[j]: round(float(z[j]), 1) for j in np.argsort(-np.abs(z)) if abs(z[j]) >= 2.5}
        res[n] = r; fo.write_text(json.dumps(res)); print(R.tag, mode, n, json.dumps(r), flush=True)
