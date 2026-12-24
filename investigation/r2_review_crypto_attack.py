"""Review, cryptologist lens, part 7: attack my own construction on the manuscript.

If Currier B were the glyph-sum differential cipher (r2_review_crypto_sum), some table of glyph numbers mod n
would turn the token stream into class differences with a language's skewed letter frequencies. Ciphertext-only
attack: hill-climb the glyph numbers (coordinate ascent, 8 restarts) to minimise the unigram entropy of
d_i = class(w_i) - class(w_{i-1}) mod n over neighbouring tokens in one line segment.
Positive control: a dsum text generated at the no-message fit with the true key (Latin, n letters).
Negative control: a no-message text from the same generator and theta (repeats and near-repeats give d
some structure even without a message). Manuscript: Currier B, ZL, all sheets.
"""
import json
from pathlib import Path
import numpy as np
import investigation.r2_contest_lib as CL
import investigation.r2_contest_run as CR
from investigation.r2_review_crypto_diff import build_lib, make
import investigation.r2_review_crypto_sum as RS


def H(d, n):
    p = np.bincount(d, minlength=n) / len(d); p = p[p > 0]; return float(-(p * np.log2(p)).sum())


def attack(G, w, seg, n, rng, restarts=6):
    """minimise H(d) subject to equal class use (H(class) >= log2 n - 0.05, as the cipher requires);
    without the constraint all-zero numbers give d = 0 trivially"""
    i = np.where(seg[1:] == seg[:-1])[0]; a, b = w[i + 1], w[i]
    Ga, Gb = G[a].astype(np.int64), G[b].astype(np.int64); D = Ga - Gb; best = (9, None); lim = np.log2(n) - 0.05
    def obj(v):
        return H((D @ v) % n, n) + 10 * max(0.0, lim - H((Ga @ v) % n, n))
    for r in range(restarts):
        v = rng.integers(0, n, G.shape[1]); cur = obj(v)
        for sweep in range(8):
            imp = False
            for u in rng.permutation(G.shape[1]):
                hs = []
                for x in range(n):
                    v2 = v.copy(); v2[u] = x; hs.append(obj(v2))
                x = int(np.argmin(hs))
                if hs[x] < cur - 1e-9:
                    v[u] = x; cur = hs[x]; imp = True
            if not imp:
                break
        best = min(best, (cur, v.tolist()), key=lambda z: z[0])
    return best[0]


if __name__ == '__main__':
    build_lib(); C = CR.corpus('B'); rng = np.random.default_rng(1)
    g = [CL.U.findall(w) for w in C.types]; units = sorted({u for x in g for u in x}); ui = {u: k for k, u in enumerate(units)}
    G = np.zeros((len(g), len(units)), np.int32)
    for k, x in enumerate(g):
        for u in x:
            G[k, ui[u]] += 1
    ms = json.load(open(Path(__file__).parent / 'results' / 'r2_contest.json'))['B']['manuscript']
    th = np.array([ms['cells']['none']['theta'][p] for p in CL.PARAMS])
    sym, n = CL.symbols('la_pliny', 'L'); seg = C.f['seg']
    pos = make('dsum', C, th, 'la_pliny', 21)[0]
    neg = C.generate(th, None, 0.0, 21)[0]
    q = np.bincount(sym, minlength=n) / len(sym); res = dict(n=n, uniform_bits=round(float(np.log2(n)), 3), plaintext_unigram_bits=round(H(sym, n), 3))
    for name, w in (('positive_dsum', pos), ('negative_nomsg', neg), ('manuscript_B', C.ids)):
        res[name] = round(attack(G, np.asarray(w), seg, n, rng), 3); print(name, res[name], flush=True)
    print(res)
    (Path(__file__).parent / 'results' / 'r2_review_crypto_attack.json').write_text(json.dumps(res, indent=1))
