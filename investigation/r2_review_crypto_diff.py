"""Review, cryptologist lens, part 2: a DIFFERENTIAL nomenclator keeps the copying habit.

Why the contest's letter cells fail in Currier B at fixed theta: 'rep' (identical neighbours) and R2 fall,
because a letter-per-word cipher forbids repeating the previous word unless the letter repeats.
Hand-workable fix known since Trithemius/Alberti-style progressive keys: the letter is the DIFFERENCE of
classes, letter_i = class(w_i) - class(w_{i-1}) mod n. One letter (shift 0) is then written by repeating the
previous word or any word of its class, so copying and near-copying stay available to the writer.
Classes have equal mass, so the word distribution is unchanged (stationary walk over classes).
  dword: class = keyed table over whole words (equal mass)
  dmid : class = keyed table over word MIDDLES (equal mass); first and last glyph free, so a copy with an
         edge glyph changed keeps the class.
Decoding: table look-up of two neighbouring words; accuracy is measured on the generated text.
Same generator, parameters and statistics as r2_contest_lib; class table injected.
"""
import ctypes, json, sys, time
from pathlib import Path
import numpy as np
import investigation.r2_contest_lib as CL
import investigation.r2_contest_run as CR
from investigation.r2_review_crypto_classes import SP, hand_mass, middle_hash, stratified
import subprocess

OUT = Path(__file__).parent / 'results' / 'r2_review_crypto_diff.json'


def build_lib():
    src = CL.SRC
    src = src.replace("}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);", "}else if(EXT){for(int w=0;w<V;w++)c[w]=EXT[(size_t)k*V+w];}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);")
    src = src.replace("static f32 *G=0;", "static f32 *G=0;\nstatic i32*EXT=0;static int DIFF=0; void set_ext(i32*e,int d){EXT=e;DIFF=d;}")
    old = "if(msg){s=sym[js++%nsym];"
    assert old in src
    src = src.replace(old, old + "if(DIFF&&i>0){int pc_=cls[(size_t)k*V+out[i-1]];if(pc_>=0)s=(s+pc_)%nc;}")
    c, so = SP / 'crypto_diff.c', SP / 'crypto_diff.so'
    c.write_text(src)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-w", "-o", str(so), str(c), "-lm"], check=True)
    L = ctypes.CDLL(str(so)); CL._lib = L
    return L


def equal_word(C, m, n, rng):
    return stratified_free(C, m, np.full(n, 1.0 / n), rng)


def stratified_free(C, m, q, rng):  # deal whole words by deficit, heaviest first (no edge stratification)
    V = len(m); c = -np.ones(V, np.int32); w = np.where(m > 0)[0]
    w = w[np.argsort(-(m[w] * np.exp(0.3 * rng.standard_normal(len(w)))))]; d = q * m[w].sum()
    for x in w:
        s = int(np.argmax(d + 1e-12 * rng.random(len(q)))); c[x] = s; d[s] -= m[x]
    return c


DESIGNS = {  # name: (class builder, uniform classes?, differential?)
    'L': (None, False, False), 'midhash': (middle_hash, False, False),
    'dword': (stratified_free, True, True), 'dmid': (middle_hash, True, True), 'dstrat': (stratified, True, True)}


def make(design, C, theta, source, seed, rate=1.0, shift0=None):
    L = CL._lib; f, uni, diff = DESIGNS[design]
    sym, S = CL.symbols(source, 'L')
    q = np.full(S, 1.0 / S) if uni else np.bincount(sym, minlength=S) / len(sym)
    ext = None
    if f is not None:
        rng = np.random.default_rng(seed)
        ext = np.ascontiguousarray(np.concatenate([f(C, m, q, rng) for m in hand_mass(C, theta[6])]), np.int32)
        L.set_ext(ctypes.c_void_p(ext.ctypes.data), int(diff))
    else:
        L.set_ext(ctypes.c_void_p(0), 0)
    w, car = C.generate(theta, ('L', 'h'), rate, seed, source=source)
    L.set_ext(ctypes.c_void_p(0), 0)
    acc = None
    if ext is not None:  # decode: reproduce the plaintext slice, then read the class table
        rng = np.random.default_rng(seed); need = int(C.N * rate) + 200
        k0 = rng.integers(0, max(1, len(sym) - need)); pt = sym[k0:k0 + need]
        hand = C.f['hand']; V = len(C.types)
        cls = ext[hand * V + w]
        prev = np.r_[-1, cls[:-1]]
        dec = (cls - np.where(prev >= 0, prev, 0)) % S if diff else cls
        mi = np.where(car == 1)[0]
        acc = float(np.mean(dec[mi] == pt[:len(mi)]))
    return w, acc


def stats(C, w, seed):
    return np.r_[C.stats(w, 0, seed + 1), C.stats(w, 1, seed + 2)]


if __name__ == '__main__':
    build_lib(); C = CR.corpus('B')
    ms = json.load(open(Path(__file__).parent / 'results' / 'r2_contest.json'))['B']['manuscript']
    o = np.array([ms['obs_test'][k] for k in CL.NAMES])
    S0 = CR.Sur('B', 0); P, sd = S0.P[1], S0.sd[15:]
    th = {k: np.array([ms['cells'][k]['theta'][p] for p in CL.PARAMS]) for k in ('none', 'Lh@1.0')}
    nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    res = {}
    for tk, theta in th.items():
        for design in ('L', 'dword', 'dmid', 'dstrat'):
            for source in ('la_pliny', 'de_herbarium'):
                X, A = [], []
                for sd_ in range(11, 11 + nseed):
                    w, a = make(design, C, theta, source, sd_); X.append(stats(C, w, sd_)); A.append(a)
                X = np.array(X); mu = X[:, 15:].mean(0); r = o - mu
                key = f'theta={tk}|{design}|{source}'
                res[key] = dict(D_test=round(float(r @ P @ r), 1), z=dict(zip(CL.NAMES, (r / sd).round(1).tolist())),
                                decode_acc=None if A[0] is None else round(float(np.mean(A)), 3))
                print(key, res[key]['D_test'], 'acc', res[key]['decode_acc'], {k: v for k, v in res[key]['z'].items() if abs(v) >= 1.5}, flush=True)
    OUT.write_text(json.dumps(res, indent=1))
