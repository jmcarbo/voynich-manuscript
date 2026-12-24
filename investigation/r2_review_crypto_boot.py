"""Review: firm up the 1/20-resolution p-values of the contest for no message and the differential nomenclator.
Same surrogates and fitted thetas as r2_review_crypto_fit (cached tables), 60 fresh bootstrap texts, new seed.
Run: [CONTEST_FIT=1] python -m investigation.r2_review_crypto_boot
"""
import json
from pathlib import Path
import numpy as np
import investigation.r2_contest_run as CR
from investigation.r2_review_crypto_diff import build_lib
from investigation.r2_review_crypto_fit import MY, boot

if __name__ == '__main__':
    build_lib(); C = CR.corpus('B'); o = np.r_[C.stats(C.ids, 0, 1), C.stats(C.ids, 1, 2)]
    res = {}
    for cell in ('none', 'dword', 'dstrat'):
        if cell != 'none':
            CR.CACHE = MY
        S = CR.Sur('B', 0 if cell == 'none' else cell); u, dfit, dtest = S.score(o)
        B = boot(C, S, u, cell, o, n=60, seed=909)
        res[cell] = dict(D_test=round(dtest, 1), p_test=round(float(np.mean(B[:, 1] >= dtest)), 3), p_fit=round(float(np.mean(B[:, 0] >= dfit)), 3),
                         boot_q50_q95=np.percentile(B[:, 1], [50, 95]).round(1).tolist())
        print(CR.FIT, cell, res[cell], flush=True)
    (Path(__file__).parent / 'results' / f'r2_review_crypto_boot{CR.FIT}.json').write_text(json.dumps(res, indent=1))
