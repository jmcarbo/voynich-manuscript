"""Review, cryptologist lens: does the Currier B exclusion of dense messages survive a better class design?

The contest's whole-word classes (carrier L) are built greedily by mass, so each class has its own mix of
first and last glyphs. Inside a class the writer's line-start, line-end and edge habits are renormalised
class by class and partly lost. A cryptographer would build the nomenclator so that every letter's list
holds words of every edge shape in the same proportions ("stratified" classes: inside every (first glyph,
last glyph) cell the words are dealt out to letters in proportion to letter frequency). Decoding is the
same table look-up: each word belongs to exactly one letter. Writing: for the next letter, pick from its list
a word that suits the place, exactly as the no-message writer does.

Same C generator, same 7 parameters, same statistics. Only the class table differs (injected). No refit:
every carrier is run at the NO-MESSAGE cell's fitted theta (unfavourable to the message cells) and at the
fitted theta of Lh@1.0. Distance = Mahalanobis of the manuscript's held-out stats from the mean of the
simulations, with the no-message surrogate's held-out precision matrix (as in r2_contest_run).
"""
import ctypes, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import investigation.r2_contest_lib as CL
import investigation.r2_contest_run as CR
from investigation.common import SCRATCH

SP = SCRATCH / "review_crypto"
OUT = Path(__file__).parent / 'results' / 'r2_review_crypto_classes.json'


def build_lib():
    src = CL.SRC
    old = "}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);"
    assert old in src and "static f32 *G=0;" in src
    src = src.replace(old, "}else if(EXT){for(int w=0;w<V;w++)c[w]=EXT[(size_t)k*V+w];}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);")
    src = src.replace("static f32 *G=0;", "static f32 *G=0;\nstatic i32*EXT=0; void set_ext(i32*e){EXT=e;}")
    c, so = SP / 'crypto.c', SP / 'crypto.so'
    c.write_text(src)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-w", "-o", str(so), str(c), "-lm"], check=True)
    L = ctypes.CDLL(str(so)); CL._lib = L
    return L


def hand_mass(C, nu):
    p0 = (1 - nu) * C.pe + nu * C.pt
    hands = sorted({h for h, *_ in CL.FRAMES['B']})
    return [p0[[g for g, s in enumerate(CL.FRAMES['B']) if s[0] == h]].mean(0) for h in hands]


def stratified(C, m, q, rng, jit=0.3):
    """inside each (A,Z) cell deal words to letters so that each letter gets share q of the cell's mass"""
    V = len(m); c = -np.ones(V, np.int32); A, Z = C.a['A'], C.a['Z']
    cell = A.astype(np.int64) * 64 + Z
    for k in np.unique(cell[m > 0]):
        w = np.where((cell == k) & (m > 0))[0]
        w = w[np.argsort(-(m[w] * np.exp(jit * rng.standard_normal(len(w)))))]
        d = q * m[w].sum()
        for x in w:
            s = int(np.argmax(d + 1e-12 * rng.random(len(q)))); c[x] = s; d[s] -= m[x]
    return c


def middle_hash(C, m, q, rng):
    """class = keyed table on the word's middle; edges free (copy with an edge changed keeps the letter)"""
    M = C.a['M']; nm = M.max() + 1; mm = np.bincount(M, weights=m, minlength=nm)
    order = np.argsort(-(mm * np.exp(0.3 * rng.standard_normal(nm)))); d = q.copy() * mm.sum(); h = np.zeros(nm, np.int32)
    # deal middles round-robin weighted: heavy middles split across letters is impossible, so deal by deficit
    for x in order:
        s = int(np.argmax(d + 1e-12 * rng.random(len(q)))); h[x] = s; d[s] -= mm[x]
    c = h[M].astype(np.int32); c[m <= 0] = -1
    return c


def run(design, C, theta, source, seeds, rate=1.0):
    L = CL._lib
    sym, S = CL.symbols(source, 'L'); q = np.bincount(sym, minlength=S).astype(float); q /= q.sum()
    X = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        if design in ('strat', 'midhash'):
            ms = hand_mass(C, theta[6])
            f = stratified if design == 'strat' else middle_hash
            ext = np.ascontiguousarray(np.concatenate([f(C, m, q, rng) for m in ms]), np.int32)
            L.set_ext(ctypes.c_void_p(ext.ctypes.data))
        else:
            L.set_ext(ctypes.c_void_p(0))
        cell = None if design == 'none' else ('L', 'h')
        X.append(C.simulate(theta, cell, rate if cell else 0.0, sd, source=source))
        L.set_ext(ctypes.c_void_p(0))
    return np.array(X)


if __name__ == '__main__':
    t0 = time.time(); build_lib()
    C = CR.corpus('B'); print('corpus', round(time.time() - t0, 1), 'V', len(C.types), flush=True)
    ms = json.load(open(Path(__file__).parent / 'results' / 'r2_contest.json'))['B']['manuscript']
    o = np.array([ms['obs_test'][k] for k in CL.NAMES])
    S0 = CR.Sur('B', 0); P, sd = S0.P[1], S0.sd[15:]
    th = {k: np.array([ms['cells'][k]['theta'][p] for p in CL.PARAMS]) for k in ('none', 'Lh@1.0')}
    nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    res = {}
    for tk, theta in th.items():
        for design in ('none', 'L', 'strat', 'midhash'):
            for source in ('la_pliny', 'de_herbarium'):
                t1 = time.time()
                X = run(design, C, theta, source, range(11, 11 + nseed))
                mu = X[:, 15:].mean(0); r = o - mu
                D = float(r @ P @ r); z = (r / sd).round(1)
                # spread of single draws, for scale: D of each draw against the mean of the others
                key = f'theta={tk}|{design}|{source}'
                res[key] = dict(D_test=round(D, 1), z=dict(zip(CL.NAMES, z.tolist())), mean=dict(zip(CL.NAMES, mu.round(3).tolist())), sec=round(time.time() - t1, 1))
                print(key, res[key]['D_test'], {k: v for k, v in res[key]['z'].items() if abs(v) >= 1.5}, res[key]['sec'], flush=True)
                if design == 'none':
                    break
    OUT.write_text(json.dumps(res, indent=1))
