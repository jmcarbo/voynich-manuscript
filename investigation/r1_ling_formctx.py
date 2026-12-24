"""Why do look-alike words keep the same company? And how sure is the repeat excess?

form_ctx: Spearman correlation over pairs of the 100 commonest words between spelling similarity
and neighbour similarity (PPMI cosine). Languages: near 0, since spelling is arbitrary with respect to
syntax. We split it:
 total     as measured                      noise   the same after shuffling words inside page+position
 edge      after exchanging words with equal first two + last two glyphs inside page+position
           (all word-specific company destroyed, junction rules kept): what junction rules alone give
 partial   correlation left after regressing out shared first glyph, last glyph, first two, last two,
           length difference and both log frequencies.
PREDICTIONS. Junction-rule generators and a scribe matching edges (S,T,G, or C/N with sandhi-like
spelling): total high, edge as high as total, partial near 0. A constructed language whose spelling encodes
word class (K): total high, edge LOWER than total, partial > 0. Plain N, homophonic C: total near 0.

rep1 CI: identical neighbours over the page-bag expectation, bootstrap over pages; all frames; also
the longest-range view: ratio with the commonest 15 words removed.
"""
import numpy as np
from scipy.stats import rankdata

from investigation.common import save
from investigation.r1_ling_order import prepare
from investigation.r1_ling_tokens import EVA, FRAMES, block_perm, codes, corpora, lev


def fc_setup(types, t):
    V = len(types); cnt = np.bincount(t, minlength=V)
    W = np.argsort(-cnt, kind="stable")[:100]
    iu = np.triu_indices(100, 1); w = [types[k] for k in W]
    form = np.array([1 - lev(w[i], w[j]) / max(len(w[i]), len(w[j])) for i, j in zip(*iu)])
    cov = np.array([[w[i][0] == w[j][0], w[i][-1] == w[j][-1], w[i][:2] == w[j][:2], w[i][-2:] == w[j][-2:],
                     abs(len(w[i]) - len(w[j])), np.log(cnt[W[i]]), np.log(cnt[W[j]])] for i, j in zip(*iu)], float)
    return W, iu, form, cov


def context(t, V, W, iu, i):
    at = np.full(V, 100); at[W] = np.arange(100)
    C = np.zeros((101, 202)); np.add.at(C, (at[t[i]], at[t[i + 1]]), 1); np.add.at(C, (at[t[i + 1]], 101 + at[t[i]]), 1)
    Q = np.log(np.maximum(C * C.sum() / np.maximum(np.outer(C.sum(1), C.sum(0)), 1e-9), 1))[:100]
    Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
    return (Q @ Q.T)[iu]


def rho(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def resid(y, X):
    X = np.c_[np.ones(len(y)), X]
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


if __name__ == "__main__":
    rng = np.random.default_rng(12)
    res = {}
    for frame in ("S", "H", "B"):
        print(f"== {frame}\n{'name':24}{'total':>8}{'noise':>8}{'edge':>8}{'partial':>8} | {'rep n':>6}{'exp':>7}{'ratio':>7}{'lo':>6}{'hi':>6} {'rare ratio':>10}")
        for name, kind, lines in corpora(frame):
            if name.endswith(("#1", "#2")):
                continue
            types, t, line, page, clean, pos = prepare(lines, name.startswith(EVA))
            V = len(types)
            i = np.arange(len(t) - 1); i = i[(line[i] == line[i + 1]) & clean[i]]
            W, iu, form, cov = fc_setup(types, t)
            ctx = context(t, V, W, iu, i)
            ids = lambda f: np.unique([f(w) for w in types], return_inverse=True)[1][t]
            g0 = codes(page, pos); g2 = codes(page, pos, ids(lambda w: w[:2]), ids(lambda w: w[-2:]))
            mean = lambda g: float(np.mean([rho(form, context(t[block_perm(g, rng)], V, W, iu, i)) for _ in range(10)]))
            r = {"kind": kind, "total": rho(form, ctx), "noise": mean(g0), "edge": mean(g2),
                 "partial": float(np.corrcoef(resid(rankdata(form), cov), resid(rankdata(ctx), cov))[0, 1])}
            P = page.max() + 1
            cnt = np.bincount(t, minlength=V); rare = np.argsort(-cnt, kind="stable")[15:]
            M = np.zeros((V, P)); np.add.at(M, (t, page), 1); n = M.sum(0)
            pairs = np.bincount(page[i], minlength=P)
            same = t[i] == t[i + 1]
            for tag, sel, ok in (("", np.arange(V), same), ("rare_", rare, same & np.isin(t[i], rare))):
                ex = pairs * (M[sel] * (M[sel] - 1)).sum(0) / np.maximum(n * (n - 1), 1)
                ob = np.bincount(page[i], ok, P)
                bs = np.array([ob[q].sum() / max(ex[q].sum(), 1e-9) for q in rng.integers(0, P, (1000, P))])
                r.update({tag + "obs": float(ob.sum()), tag + "exp": float(ex.sum()), tag + "ratio": float(ob.sum() / ex.sum()), tag + "ci": np.percentile(bs, [2.5, 97.5]).round(3).tolist()})
            res[f"{frame}:{name}"] = r
            print(f"{name:24}{r['total']:8.3f}{r['noise']:8.3f}{r['edge']:8.3f}{r['partial']:8.3f} | {r['obs']:6.0f}{r['exp']:7.1f}{r['ratio']:7.2f}{r['ci'][0]:6.2f}{r['ci'][1]:6.2f} {r['rare_ratio']:8.2f} {r['rare_ci']}", flush=True)
    save("r1_ling_formctx", res)
