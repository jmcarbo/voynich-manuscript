"""Review, cryptologist lens, part 4: copies are nulls, fresh words carry a differential letter.

Writer: exactly the no-message writer's copy step first (reuse or alter a recent word, unconstrained).
A token produced by copying is a null. Every other token carries the next plaintext letter through the
differential nomenclator (class(w_i) - class(w_{i-1}) mod n, equal-mass classes). Decoder rule, fixed here:
a token identical to, or one edit from, any of the previous K=12 tokens of its line segment run is a null;
every other token is read as a letter. The writer obeys the decoder: a fresh message pick that the reader
would take for a copy is redrawn (up to 30 tries). Rate actually carried is reported.
Same generator, parameters and statistics as r2_contest_lib.
Run: python -m investigation.r2_review_crypto_nulls fixed | fit
"""
import ctypes, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import investigation.r2_contest_lib as CL
import investigation.r2_contest_run as CR
from investigation.r2_review_crypto_classes import SP
from investigation.r2_review_crypto_diff import DESIGNS, hand_mass

OUT = Path(__file__).parent / 'results' / f'r2_review_crypto_nulls{CR.FIT}.json'
K = 12


def build_lib():
    src = CL.SRC
    src = src.replace("}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);", "}else if(EXT){for(int w=0;w<V;w++)c[w]=EXT[(size_t)k*V+w];}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);")
    src = src.replace("static f32 *G=0;", "static f32 *G=0;\nstatic i32*EXT=0;static int DIFF=0,NC=0; void set_ext(i32*e,int d,int nc){EXT=e;DIFF=d;NC=nc;}")
    a = "int msg=carrier&&U()<r;"; assert a in src; src = src.replace(a, "int msg=carrier&&!NC&&U()<r;")
    b = "if(w<0&&msg&&carrier==3){"; assert b in src
    # after the copy step: if nothing was copied, this token carries a letter
    ins = ("if(NC&&carrier&&w<0&&U()<r){msg=1;s=sym[js++%nsym];if(DIFF&&i>0){int pc_=cls[(size_t)k*V+out[i-1]];if(pc_>=0)s=(s+pc_)%nc;}"
           "if(mp[k][s+1]==mp[k][s]){int w2=mem[k][R(mp[k][nc])];s=cls[(size_t)k*V+w2];}if(s<0)msg=0;"
           "if(msg){int a_=mp[k][s],b_=mp[k][s+1];double c_=0;for(int j=a_;j<b_;j++){int v=mem[k][j];c_+=p[v]*fa[L->A[v]]*fz[L->Z[v]];}"
           "for(int tr=0;tr<30&&c_>0;tr++){double t=U()*c_;int v=-1;for(int j=a_;j<b_;j++){v=mem[k][j];t-=p[v]*fa[L->A[v]]*fz[L->Z[v]];if(t<=0)break;}"
           "int bad=0;for(int d=1;d<=KK&&i-d>=0&&F->seg[i-d]==F->seg[i];d++){int u_=out[i-d];if(u_==v||near_(L,u_,v)){bad=1;break;}}"
           "w=v;if(!bad)break;}}}").replace("KK", str(K))
    src = src.replace(b, ins + b)
    # near_ is defined after generate in the source: forward-declare it
    src = src.replace("typedef struct{f32 d;i32 s;} HE;", "typedef struct{f32 d;i32 s;} HE;\nstatic inline int near_(const Lex*L,int a,int b);")
    c, so = SP / 'crypto_nulls.c', SP / 'crypto_nulls.so'
    c.write_text(src)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-w", "-o", str(so), str(c), "-lm"], check=True)
    L = ctypes.CDLL(str(so)); CL._lib = L
    return L


def make(C, theta, source, seed, design='dstrat'):
    L = CL._lib; f, uni, diff = DESIGNS[design]
    sym, S = CL.symbols(source, 'L'); q = np.full(S, 1.0 / S)
    rng = np.random.default_rng(seed)
    ext = np.ascontiguousarray(np.concatenate([f(C, m, q, rng) for m in hand_mass(C, theta[6])]), np.int32)
    L.set_ext(ctypes.c_void_p(ext.ctypes.data), 1, 1)
    w, car = C.generate(theta, ('L', 'h'), 1.0, seed, source=source)
    L.set_ext(ctypes.c_void_p(0), 0, 0)
    # decode with the fixed reader's rule
    rng = np.random.default_rng(seed); need = int(C.N) + 200
    k0 = rng.integers(0, max(1, len(sym) - need)); pt = sym[k0:k0 + need]
    V = len(C.types); nbp, nb = C.a['nbp'], C.a['nb']; seg = C.f['seg']; hand = C.f['hand']
    near = lambda a, b: a == b or (b in nb[nbp[a]:nbp[a + 1]])
    dec, prevc = [], None
    for i in range(len(w)):
        null = any(i - d >= 0 and seg[i - d] == seg[i] and near(w[i - d], w[i]) for d in range(1, K + 1))
        c = ext[hand[i] * V + w[i]]
        if not null:
            dec.append(int((c - (ext[hand[i] * V + w[i - 1]] if i > 0 else 0)) % S))
    truth = pt[:int(car.sum())]
    n = min(len(dec), len(truth))
    # align: letters are read in order; count position-wise agreement and length mismatch
    acc = float(np.mean(np.array(dec[:n]) == truth[:n]))
    return w, dict(rate=round(float(car.mean()), 3), read_as_letters=len(dec), carried=int(car.sum()), acc_aligned=round(acc, 3))


def stats(C, w, seed):
    return np.r_[C.stats(w, 0, seed + 1), C.stats(w, 1, seed + 2)]


if __name__ == '__main__':
    build_lib(); C = CR.corpus('B')
    o = np.r_[C.stats(C.ids, 0, 1), C.stats(C.ids, 1, 2)]
    S0 = CR.Sur('B', 0); P, sd = S0.P[1], S0.sd[15:]
    ms = json.load(open(Path(__file__).parent / 'results' / 'r2_contest.json'))['B']['manuscript']
    res = {}
    if sys.argv[1] == 'fixed':
        th = np.array([ms['cells']['none']['theta'][p] for p in CL.PARAMS])
        for source in ('la_pliny', 'de_herbarium'):
            X, I = [], []
            for sd_ in range(11, 15):
                w, info = make(C, th, source, sd_); X.append(stats(C, w, sd_)); I.append(info)
            mu = np.array(X)[:, 15:].mean(0); r = o[15:] - mu
            res[source] = dict(D_test=round(float(r @ P @ r), 1), z=dict(zip(CL.NAMES, (r / sd).round(1).tolist())), info=I)
            print(source, res[source]['D_test'], I[0], {k: v for k, v in res[source]['z'].items() if abs(v) >= 1.5}, flush=True)
    else:
        from investigation.r2_review_crypto_fit import MY
        CR.CACHE = MY; f = MY / 'B_nulls.npz'
        if not f.exists():
            rng = np.random.default_rng(4242); U = rng.random((CR.DRAWS, 7)); X = []
            for uu in U:
                sd_ = int(rng.integers(1 << 30)); src = CL.SOURCES[rng.integers(len(CL.SOURCES))]
                X.append(stats(C, make(C, CR.theta(uu), src, sd_)[0], sd_))
            np.savez(f, u=U, x=np.array(X))
        S = CR.Sur('B', 'nulls'); u, dfit, dtest = S.score(o)
        rng = np.random.default_rng(55); B, I = [], []
        for b in range(20):
            sd_ = int(rng.integers(1 << 30)); src = CL.SOURCES[rng.integers(len(CL.SOURCES))]
            w, info = make(C, CR.theta(u), src, sd_); I.append(info); B.append(S.score(stats(C, w, sd_))[1:])
        B = np.array(B); mu = CR.feats(u) @ S.W
        res['nulls'] = dict(D_fit=round(dfit, 1), D_test=round(dtest, 1), p_fit=float(np.mean(B[:, 0] >= dfit)), p_test=float(np.mean(B[:, 1] >= dtest)),
                            boot_median=round(float(np.median(B[:, 1])), 1), theta=dict(zip(CL.PARAMS, CR.theta(u).round(3).tolist())),
                            z_test=dict(zip(CL.NAMES, ((o[15:] - mu[0, 15:]) / S.sd[15:]).round(1).tolist())),
                            rate_mean=round(float(np.mean([x['rate'] for x in I])), 3), acc_mean=round(float(np.mean([x['acc_aligned'] for x in I])), 3))
        print(res, flush=True)
    OUT.with_name(OUT.stem + '_' + sys.argv[1] + '.json').write_text(json.dumps(res, indent=1))
