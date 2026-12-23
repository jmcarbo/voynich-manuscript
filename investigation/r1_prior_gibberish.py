"""Spot check of Gaskell & Bowern (2022): a random forest put the manuscript nearer volunteer
gibberish than meaningful text. Does that classifier follow MESSAGE or SURFACE?

Train on their 75 meaningful texts against their volunteers, using means over 200-word
excerpts of features that ignore line layout (their volunteers' own short lines differ from
the 60-character wrap of the meaningful texts, a possible shortcut). Then score texts whose
status is known: Naibbe (message), Timm, v12, v13 (none).
  If the forest tracks message: Naibbe -> meaningful, Timm -> gibberish.
  If it tracks surface: Naibbe goes with the manuscript.
Reported: forest vote for gibberish, leave-one-document-out for the training texts.
"""

import re
import sys
import zlib

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from investigation.common import RAW, generated, gibberish, natural, save, tokens, voynich, words
from investigation.r1_prior_topics import STRATA

NAMES = ["compression", "h2", "rep_char", "rep_word", "types", "len_mean", "len_sd", "len_ac",
         "adj_edit", "bias_mean", "bias_sd", "charpos", "alphabet", "top_word"]


def lev(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def features(ws):
    s = " ".join(ws)
    chars, inv = np.unique(list(s), return_inverse=True)
    m = np.zeros((len(chars),) * 2)
    np.add.at(m, (inv[:-1], inv[1:]), 1)
    ent = lambda x: -np.sum(x[x > 0] / x.sum() * np.log2(x[x > 0] / x.sum()))
    ln = np.array([len(w) for w in ws], float)
    z = ln - ln.mean()
    _, wi = np.unique(ws, return_inverse=True)
    pos = np.zeros((wi.max() + 1, 5))
    np.add.at(pos, (wi, np.arange(len(ws)) * 5 // len(ws)), 1)
    cv = (pos.std(1) / pos.mean(1))[wi]
    cp = np.zeros((len(chars), 5))
    for w in ws:
        for i, c in enumerate(w):
            cp[np.searchsorted(chars, c), i * 5 // len(w)] += 1
    keep = cp.sum(1) > 0
    n = cp[keep].sum(1)
    gap = [lev(a, b) / max(len(a), len(b)) for a, b in zip(ws, ws[1:])]
    j = np.random.default_rng(0).permutation(len(ws))
    base = [lev(ws[a], ws[b]) / max(len(ws[a]), len(ws[b])) for a, b in zip(j, j[1:])]
    return [len(zlib.compress(s.encode())) / len(s.encode()), ent(m.ravel()) - ent(m.sum(1)),
            np.mean([a == b for w in ws for a, b in zip(w, w[1:])] or [0]),
            np.mean([a == b for a, b in zip(ws, ws[1:])]), len(set(ws)) / len(ws), ln.mean(), ln.std(),
            (z[:-1] * z[1:]).mean() / z.var(), np.mean(gap) / np.mean(base), cv.mean(), cv.std(),
            np.average(cp[keep].std(1) / cp[keep].mean(1), weights=n), len(chars), np.bincount(wi).max() / len(ws)]


def doc(ws, k=12, size=200, seed=0):
    rng = np.random.default_rng(seed)
    if len(ws) <= size:
        return np.array(features(ws))
    return np.mean([features(ws[i:i + size]) for i in rng.integers(0, len(ws) - size, k)], 0)


def main():
    files = sorted((RAW / "meaningful/texts").glob("*.txt"))
    x, y, names = [], [], []
    for p in files:
        ws = tokens(p.read_text("utf-8", "replace"))
        if len(ws) >= 200:
            x.append(doc(ws)), y.append(0), names.append(p.stem)
    for n, t in gibberish().items():
        ws = [w for r in t for w in r]
        if len(ws) >= 150:
            x.append(doc(ws)), y.append(1), names.append("G " + n)
    x, y = np.array(x), np.array(y)
    rf = RandomForestClassifier(400, class_weight="balanced", random_state=0, n_jobs=1, min_samples_leaf=2)
    vote = cross_val_predict(rf, x, y, cv=LeaveOneOut(), method="predict_proba")[:, 1]
    print("texts", (y == 0).sum(), "gibberish", (y == 1).sum(), "leave-one-out AUC %.3f" % roc_auc_score(y, vote))
    print("votes, meaningful quantiles", np.quantile(vote[y == 0], [.05, .5, .95]).round(2), "gibberish", np.quantile(vote[y == 1], [.05, .5, .95]).round(2))
    print("most gibberish-like real texts", sorted(((round(float(v), 2), n) for v, n, c in zip(vote, names, y) if c == 0), reverse=True)[:8])
    rf.fit(x, y)
    print("importance", sorted(zip(rf.feature_importances_.round(3).tolist(), NAMES), reverse=True))
    test = {f"V_{e}": words(voynich(e)) for e in ("ZL", "IT")} | {f"V_{k}": words(voynich(**w)) for k, w in STRATA.items()}
    test |= {n: words(generated(n)) for n in ("naibbe_pliny", "timm", "v12", "v13")}
    test |= {n: words(natural(n)) for n in ("la_pliny", "la_abbrev_pliny", "la_macer_herbal")}
    out = dict(auc=float(roc_auc_score(y, vote)), importance=dict(zip(NAMES, rf.feature_importances_.tolist())),
               meaningful=vote[y == 0].tolist(), gibberish=vote[y == 1].tolist())
    for n, ws in test.items():
        f = np.array([doc(ws, seed=s) for s in range(3)])
        v = rf.predict_proba(f)[:, 1]
        out[n] = dict(votes=v.tolist(), features=dict(zip(NAMES, f.mean(0).tolist())))
        print(f"{n:16s} vote for gibberish {v.mean():.2f}", dict(zip(NAMES, f.mean(0).round(2).tolist())))
    save("r1_prior_gibberish", out)


if __name__ == "__main__":
    sys.exit(main())
