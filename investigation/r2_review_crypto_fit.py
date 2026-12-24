"""Review, cryptologist lens, part 3: equal-effort contest for the differential nomenclator (rate 1.0).

Exactly the contest's procedure (r2_contest_run): 240 prior draws of the same 7 parameters, the same
quadratic-cubic surrogate, fit on the fit half, score on the held-out half, 20-text parametric bootstrap
at the fitted theta, p = share of bootstrap D_test >= observed. Plaintext per draw: one of the contest's
six SOURCES at random (as in their bootstrap). The no-message cell is re-scored from the contest's own
cached table with the same bootstrap seeds, for a like-for-like comparison.
CONTEST_FIT=1 swaps the halves (new word book and tables from the other sheets), as in r2_contest_swapB.
Run: python -m investigation.r2_review_crypto_fit dword dstrat
"""
import json, sys, time
from pathlib import Path
import numpy as np
import investigation.r2_contest_lib as CL
import investigation.r2_contest_run as CR
from investigation.r2_review_crypto_classes import SP
from investigation.r2_review_crypto_diff import build_lib, make, stats

OUT = Path(__file__).parent / 'results' / f'r2_review_crypto_fit{CR.FIT}.json'
MY = SP / f'fit{CR.FIT}'; MY.mkdir(exist_ok=True)


def boot(C, S, u, design, o, n=20, seed=55):
    rng = np.random.default_rng(seed); B = []
    for b in range(n):
        sd = int(rng.integers(1 << 30)); src = CL.SOURCES[rng.integers(len(CL.SOURCES))]
        if design == 'none':
            x = C.simulate(CR.theta(u), None, 0.0, sd)
        else:
            x = stats(C, make(design, C, CR.theta(u), src, sd)[0], sd)
        B.append(S.score(x)[1:])
    return np.array(B)


if __name__ == '__main__':
    build_lib(); C = CR.corpus('B')
    o = np.r_[C.stats(C.ids, 0, 1), C.stats(C.ids, 1, 2)]
    res = {}
    S = CR.Sur('B', 0); u, dfit, dtest = S.score(o); B = boot(C, S, u, 'none', o)
    res['none'] = dict(D_fit=round(dfit, 1), D_test=round(dtest, 1), p_fit=float(np.mean(B[:, 0] >= dfit)), p_test=float(np.mean(B[:, 1] >= dtest)),
                       boot_median=round(float(np.median(B[:, 1])), 1), theta=CR.theta(u).round(3).tolist())
    print('none', res['none'], flush=True)
    CR.CACHE = MY
    for design in sys.argv[1:]:
        f = MY / f'B_{design}.npz'; t0 = time.time()
        if not f.exists():
            rng = np.random.default_rng(4242); U = rng.random((CR.DRAWS, 7)); X = []
            for uu in U:
                sd = int(rng.integers(1 << 30)); src = CL.SOURCES[rng.integers(len(CL.SOURCES))]
                X.append(stats(C, make(design, C, CR.theta(uu), src, sd)[0], sd))
            np.savez(f, u=U, x=np.array(X))
        S = CR.Sur('B', design); u, dfit, dtest = S.score(o); B = boot(C, S, u, design, o)
        mu = CR.feats(u) @ S.W
        res[design + '@1.0'] = dict(D_fit=round(dfit, 1), D_test=round(dtest, 1), p_fit=float(np.mean(B[:, 0] >= dfit)), p_test=float(np.mean(B[:, 1] >= dtest)),
                                    boot_median=round(float(np.median(B[:, 1])), 1), theta=dict(zip(CL.PARAMS, CR.theta(u).round(3).tolist())),
                                    surrogate_R2_median=round(float(np.median(S.r2)), 2),
                                    z_test=dict(zip(CL.NAMES, ((o[15:] - mu[0, 15:]) / S.sd[15:]).round(1).tolist())), sec=round(time.time() - t0))
        print(design, res[design + '@1.0'], flush=True)
    OUT.write_text(json.dumps(res, indent=1))
