"""Review, cryptologist lens, part 5: would the contest's own recovery procedure notice a differential
nomenclator that carries one letter in EVERY token?

Pseudo-manuscripts as in r2_contest_run.recover (frame B): theta from the middle 60% of the prior, plaintexts
from the three UNSEEN texts. Truth = dword at rate 1.0 (12 texts) and, as control, no message (12 texts) at
the same thetas and seeds. Each is scored by all 41 contest surrogates (the contest's cached tables, fit half 0,
score half 1). Reported: share whose globally best cell has rate >= 0.5 (the contest calls that 'message
found'), and the per-family estimate for L-h and L-s (rate with least D_test among none and that family).
"""
import json
from pathlib import Path
import numpy as np
import investigation.r2_contest_lib as CL
import investigation.r2_contest_run as CR
from investigation.r2_review_crypto_diff import build_lib, make, stats

if __name__ == '__main__':
    build_lib(); C = CR.corpus('B'); S = CR.surrogates('B')
    rng = np.random.default_rng(31337); rows = []
    for t in range(12):
        u = 0.2 + 0.6 * rng.random(7); sd = int(rng.integers(1 << 30)); src = CL.UNSEEN[t % 3]
        for truth in ('none', 'dword'):
            x = C.simulate(CR.theta(u), None, 0.0, sd) if truth == 'none' else stats(C, make('dword', C, CR.theta(u), src, sd)[0], sd)
            Dt = np.array([s.score(x)[2] for s in S])
            best = CR.CELLS[int(np.argmin(Dt))]
            rows.append(dict(truth=truth, best=('none' if best[0] is None else ''.join(best[0])) + f'@{best[1]}', best_rate=best[1],
                             est_Lh=CR.estimate(Dt, ('L', 'h')), est_Ls=CR.estimate(Dt, ('L', 's')), est_Mh=CR.estimate(Dt, ('M', 'h')),
                             D_none=round(float(Dt[0]), 1), D_min=round(float(Dt.min()), 1)))
            print(t, rows[-1], flush=True)
    out = {}
    for truth in ('none', 'dword'):
        r = [x for x in rows if x['truth'] == truth]
        out[truth] = dict(n=len(r), share_best_rate_ge_0_5=round(float(np.mean([x['best_rate'] >= 0.5 for x in r])), 2),
                          share_Lh_est_ge_0_5=round(float(np.mean([x['est_Lh'] >= 0.5 for x in r])), 2),
                          share_Ls_est_ge_0_5=round(float(np.mean([x['est_Ls'] >= 0.5 for x in r])), 2),
                          share_Mh_est_ge_0_5=round(float(np.mean([x['est_Mh'] >= 0.5 for x in r])), 2),
                          median_D_none=float(np.median([x['D_none'] for x in r])))
    print(out)
    (Path(__file__).parent / 'results' / 'r2_review_crypto_recover.json').write_text(json.dumps(dict(summary=out, rows=rows), indent=1))
