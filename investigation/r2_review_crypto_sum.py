"""Review, cryptologist lens, part 6: the same differential cipher with a class any scribe can COMPUTE.

Key = one number (0..n-1) for each glyph unit (ch, sh, ckh, ... count as one). class(word) = sum of its
glyph numbers mod n, n = number of plaintext letters. letter_i = class(w_i) - class(w_{i-1}) mod n.
No codebook: invented words have a class too. The key table is chosen once by the writer to make the
classes about equally used (best of 300 random tables, judged on the fit half's word frequencies only).
Then: fixed-theta check at the no-message fit, and the contest's equal-effort fit + 60-text bootstrap.
Run: [CONTEST_FIT=1] python -m investigation.r2_review_crypto_sum
"""
import json, time
from pathlib import Path
import numpy as np
import investigation.r2_contest_lib as CL
import investigation.r2_contest_run as CR
from investigation.r2_review_crypto_diff import DESIGNS, build_lib, make, stats
from investigation.r2_review_crypto_fit import MY, boot

_tab = {}


def glyph_sum(C, m, q, rng):
    n = len(q)
    if n not in _tab:  # one key table per alphabet size, fixed by the writer from the fit-half frequencies
        g = [CL.U.findall(w) for w in C.types]; units = sorted({u for x in g for u in x}); ui = {u: i for i, u in enumerate(units)}
        G = np.zeros((len(g), len(units)), np.int32)
        for i, x in enumerate(g):
            for u in x:
                G[i, ui[u]] += 1
        mass = C.pe.mean(0); r = np.random.default_rng(99); best = (None, 9)
        for _ in range(300):
            v = r.integers(0, n, len(units)); c = (G @ v) % n; cm = np.bincount(c, weights=mass, minlength=n) * n
            sc = float(np.abs(np.log(cm + 1e-3)).max())
            if sc < best[1]:
                best = (c.astype(np.int32), sc)
        _tab[n] = best[0]; print('key table: worst class use ratio', round(float(np.exp(best[1])), 2), flush=True)
    c = _tab[n].copy(); c[m <= 0] = -1
    return c


DESIGNS['dsum'] = (glyph_sum, True, True)

if __name__ == '__main__':
    build_lib(); C = CR.corpus('B'); o = np.r_[C.stats(C.ids, 0, 1), C.stats(C.ids, 1, 2)]
    res = {}
    S0 = CR.Sur('B', 0); P, sd = S0.P[1], S0.sd[15:]
    ms = json.load(open(Path(__file__).parent / 'results' / 'r2_contest.json'))['B']['manuscript']
    th = np.array([ms['cells']['none']['theta'][p] for p in CL.PARAMS])
    X, A = [], []
    for src in ('la_pliny', 'de_herbarium'):
        for s in range(11, 14):
            w, a = make('dsum', C, th, src, s); X.append(stats(C, w, s)); A.append(a)
    mu = np.array(X)[:, 15:].mean(0); r = o[15:] - mu
    res['fixed_theta_none'] = dict(D=round(float(r @ P @ r), 1), decode_acc=round(float(np.mean(A)), 3), z=dict(zip(CL.NAMES, (r / sd).round(1).tolist())))
    print(res, flush=True)
    CR.CACHE = MY; f = MY / 'B_dsum.npz'
    if not f.exists():
        rng = np.random.default_rng(4242); U = rng.random((CR.DRAWS, 7)); X = []
        for uu in U:
            s = int(rng.integers(1 << 30)); src = CL.SOURCES[rng.integers(len(CL.SOURCES))]
            X.append(stats(C, make('dsum', C, CR.theta(uu), src, s)[0], s))
        np.savez(f, u=U, x=np.array(X))
    S = CR.Sur('B', 'dsum'); u, dfit, dtest = S.score(o); B = boot(C, S, u, 'dsum', o, n=60, seed=909)
    mu = CR.feats(u) @ S.W
    res['fit'] = dict(D_fit=round(dfit, 1), D_test=round(dtest, 1), p_fit=round(float(np.mean(B[:, 0] >= dfit)), 3), p_test=round(float(np.mean(B[:, 1] >= dtest)), 3),
                      boot_q50_q95=np.percentile(B[:, 1], [50, 95]).round(1).tolist(), theta=dict(zip(CL.PARAMS, CR.theta(u).round(3).tolist())),
                      z_test=dict(zip(CL.NAMES, ((o[15:] - mu[0, 15:]) / S.sd[15:]).round(1).tolist())))
    print(res['fit'], flush=True)
    (Path(__file__).parent / 'results' / f'r2_review_crypto_sum{CR.FIT}.json').write_text(json.dumps(res, indent=1))
