"""Reviewer, last checks. 1 zodiac: step or steady drift? 2 ling-5: is the form/context correlation stable over
halves of the pages, and above every generator? 3 seman-1: how much would transcription noise blur exact pairs?"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from investigation.common import generated, natural_text, save, tokens, voynich, words, wrap
from investigation import r1_ling_corpora as X
from investigation.r1_ling_tokens import FRAMES, corpora, lev
from investigation.r1_seman_cohesion import ORDER, residual, rings
from investigation.r1_seman_pagejump import pages
from investigation.r1_seman_rarepairs import R
from scipy.stats import rankdata

out = {}; rng = np.random.default_rng(6)
for ed in ("ZL", "IT"):
    z = defaultdict(list)
    for p, r in rings(ed): z[p] += r
    for n, f in {"al/ar": lambda w: "al" in w or "ar" in w, "ee/ed/eo": lambda w: "ee" in w or "ed" in w or "eo" in w}.items():
        y = np.array([np.mean([f(w) for w in z[p]]) for p in ORDER]); m = np.array([len(z[p]) for p in ORDER]); x = np.arange(12.); ssq = lambda e: (m * e ** 2).sum(); tot = ssq(y - np.average(y, weights=m)); b = np.polyfit(x, y, 1, w=np.sqrt(m)); lin = 1 - ssq(y - np.polyval(b, x)) / tot
        st = {k: 1 - (ssq((y - np.average(y[:k], weights=m[:k]))[:k].tolist() + [0] * (12 - k)) if False else ((m[:k] * (y[:k] - np.average(y[:k], weights=m[:k])) ** 2).sum() + (m[k:] * (y[k:] - np.average(y[k:], weights=m[k:])) ** 2).sum())) / tot for k in range(2, 11)}; k = max(st, key=st.get)
        out[f"zodiac {ed} {n}"] = r = dict(R2_linear=round(float(lin), 2), best_step_R2=round(float(st[k]), 2), step_before=ORDER[k], slope_first_part=round(float(np.polyfit(x[:k], y[:k], 1)[0]), 3), slope_second=round(float(np.polyfit(x[k:], y[k:], 1)[0]), 3)); print(ed, n, r)
    G = [z[p] for p in ORDER]; ws = [w for g in G for w in g]; S = residual(ws); g = np.repeat(np.arange(12), [len(q) for q in G]); C = np.array([[S[np.ix_(g == a, g == b)].mean() for b in range(12)] for a in range(12)]); iu = np.triu_indices(12, 1); D = iu[1] - iu[0]; side = (iu[0] < 7) == (iu[1] < 7)
    out[f"zodiac {ed} gradient"] = r = dict(all=round(float(np.corrcoef(C[iu], D)[0, 1]), 2), within_first7_or_last5=round(float(np.corrcoef(C[iu][side], D[side])[0, 1]), 2), across=round(float(np.corrcoef(C[iu][~side], D[~side])[0, 1]), 2), mean_same_side=round(float(C[iu][side].mean()), 3), mean_across=round(float(C[iu][~side].mean()), 3)); print(r)


def formctx(L, eva):
    n = Counter(w for x in L for w in x.words); W = [w for w, _ in n.most_common(100)]; ix = {w: i for i, w in enumerate(W)}; C = np.zeros((101, 202)); g = lambda w: ix.get(w, 100)
    for x in L:
        if x.clean:
            for a, b in zip(x.words, x.words[1:]): C[g(a), g(b)] += 1; C[g(b), 101 + g(a)] += 1
    Q = np.log(np.maximum(C * C.sum() / np.maximum(np.outer(C.sum(1), C.sum(0)), 1e-9), 1))[:100]; Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9); iu = np.triu_indices(100, 1); F = [X.glyphs(w) if eva else w for w in W]
    return float(np.corrcoef(rankdata([1 - lev(F[i], F[j]) / max(len(F[i]), len(F[j])) for i, j in zip(*iu)]), rankdata((Q @ Q.T)[iu]))[0, 1])


for fr in ("S", "H", "B"):
    d = json.loads((Path(__file__).parent / f"results/r1_ling_tokens_{fr}.json").read_text()); top = sorted(((round(v["form_ctx"], 2), k) for k, v in d.items() if k not in ("ZL", "IT") and "form_ctx" in v), reverse=True)[:4]; r = {"highest controls": top}
    for ed in ("ZL", "IT"):
        L = voynich(ed, **FRAMES[fr]); P = sorted({x.page for x in L}); h = []
        for _ in range(12):
            q = set(rng.permutation(P)[:len(P) // 2]); h.append([formctx([x for x in L if (x.page in q) == b], True) for b in (True, False)])
        r[ed] = dict(full=round(formctx(L, True), 2), halves=np.round(np.mean(h), 2).item(), halves_sd=round(float(np.std(h)), 3))
    for gname in ("v12", "v13"): L = [x for x in generated(gname) if all(x.meta.get(a) == c for a, c in FRAMES[fr].items())]; r[gname] = round(formctx(L, True), 2)
    out[f"form-context {fr}"] = r; print(fr, r)

A, B = ({(x.page, x.para): x for x in ()}, 0); a = defaultdict(list); b = defaultdict(list)
for x in voynich("ZL", L="A", H="1", I="H"): a[x.page].append(x.words)
for x in voynich("IT", L="A", H="1", I="H"): b[x.page].append(x.words)
s = t = 0
for p in a:
    if len(a[p]) == len(b.get(p, [])):
        for u, v in zip(a[p], b[p]):
            if len(u) == len(v): t += len(u); s += sum(q != w for q, w in zip(u, v))
za, zb = Counter(w for p in a.values() for u in p for w in u), Counter(w for p in b.values() for u in p for w in u); tw = [w for w, c in za.items() if c == 2]
noise = s / t; r = {"token disagreement ZL v IT, Herbal A": round(noise, 3), "tokens compared": t, "twice-words of ZL also twice in IT": round(float(np.mean([zb[w] == 2 for w in tw])), 2)}
fr = voynich("ZL", L="A", H="1", I="H")
for n in ("la_macer_herbal", "it_dante", "it_artusi_recipes", "en_culpeper_herbal", "de_herbarium"):
    ws = tokens(natural_text(n))[:12000]; al = list("".join(ws)); v = []
    for p in (0, noise, 2 * noise):
        q = []
        for _ in range(6):
            y = [w[:(k := rng.integers(len(w)))] + al[rng.integers(len(al))] + w[k + 1:] if rng.random() < p else w for w in ws]; q.append(float(R(pages(wrap(y, fr)), 2)["R2"] or 0))
        v.append(round(float(np.mean(q)), 2))
    r[n + " R2 at noise 0, x1, x2"] = v
out["transcription noise"] = r; print(r); save("r1_review_stats_last", out)
