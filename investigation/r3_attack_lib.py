"""Round 3, decoding attack with known power: shared machinery.

1. Letter language models (Latin, Italian, German) trained on one text per language; the
   positive-control plaintexts come from OTHER texts (Vulgate NT, Dante, Luther NT).
2. A homophonic solver in C: cells (any ciphertext symbol) -> letters, heat-bath annealing
   scored by a smoothed letter trigram model. Used for (b) feature-class ciphers, (c) the folded
   edge stream (6-symbol folded alphabet) and the final letter step of (a).
3. A staged beam search for the differential glyph-sum cipher (a). The key is a number per glyph unit
   and a modulus n. The objective needs no language model: J = H(class) - H(class difference). For a
   differential cipher the class walk is uniform (H(class) about log2 n) and the difference is the
   plaintext letter (skewed). A partial key is scored only on the word types and neighbour
   differences whose glyph units are all assigned already, so partial keys can be judged. Round 2's
   whole-key hill-climb could not do this and failed on its own control.
4. Positive controls written by the contest generator (r2_contest_lib), with its fitted no-message
   habits (theta), and a class table injected: the writer keeps every freedom the class leaves.
"""
import ctypes
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

import investigation.r2_contest_lib as CL
from investigation.common import natural_text
from investigation.common import SCRATCH

SP = SCRATCH / "r3_attack"
SP.mkdir(parents=True, exist_ok=True)
UNIT = re.compile(r"c[tkpf]h|[cs]h|.")
GALLOWS = {"k", "t", "p", "f", "ckh", "cth", "cph", "cfh"}
LANGS = {  # language: (LM training texts, plaintext for positive controls)
    "la": (["la_pliny"], "la_vulgate_nt"),
    "it": (["it_pittura", "it_artusi_recipes"], "it_dante"),
    "de": (["de_herbarium"], "de_luther_nt"),
}


def letters(name):
    t = unicodedata.normalize("NFD", natural_text(name).lower())
    return "".join(c for c in t if "a" <= c <= "z")


def units(w):
    return UNIT.findall(w)


# ---------------------------------------------------------------- language models
def fold(freq, k, keys):
    """frequency-balanced fold (as r2_review_crypto_fold): heaviest letter to the lightest class"""
    cls, mass = {}, np.zeros(k)
    for c in sorted(keys, key=lambda c: -freq[c]):
        j = int(np.argmin(mass)); cls[c] = j; mass[j] += freq[c]
    return cls


def trigram_tables(seq, n, a=5.0):
    seq = np.asarray(seq, np.int64)
    c3 = np.zeros((n, n, n)); np.add.at(c3, (seq[:-2], seq[1:-1], seq[2:]), 1)
    c2 = np.zeros((n, n)); np.add.at(c2, (seq[:-1], seq[1:]), 1)
    c1 = np.bincount(seq, minlength=n).astype(float)
    p1 = (c1 + 0.5) / (c1.sum() + 0.5 * n)
    p2 = (c2 + a * p1[None, :]) / (c2.sum(1, keepdims=True) + a)
    p3 = (c3 + a * p2[None, :, :]) / (c3.sum(2, keepdims=True) + a)
    f = lambda x: np.ascontiguousarray(np.log2(x), np.float32)
    return f(p1), f(p2), f(p3)


_lm = {}


def lm(lang, folded=False):
    key = (lang, folded)
    if key not in _lm:
        train = "".join(letters(x) for x in LANGS[lang][0])
        cnt = Counter(train)
        alpha = sorted(c for c in cnt if cnt[c] >= 0.0005 * len(train))
        ix = {c: i for i, c in enumerate(alpha)}
        s = [ix[c] for c in train if c in ix]
        if not folded:
            l1, l2, l3 = trigram_tables(s, len(alpha))
            _lm[key] = dict(n=len(alpha), alpha=alpha, ix=ix, l1=l1, l2=l2, l3=l3)
        else:  # alternate letters: odd -> one of 4 classes, even -> one of 2 classes (symbols 4, 5)
            f4, f2 = fold(cnt, 4, alpha), fold(cnt, 2, alpha)
            fs = [f4[alpha[x]] if i % 2 == 0 else 4 + f2[alpha[x]] for i, x in enumerate(s[: len(s) // 2 * 2])]
            l1, l2, l3 = trigram_tables(fs, 6)
            _lm[key] = dict(n=6, alpha=alpha, ix=ix, f4=f4, f2=f2, l1=l1, l2=l2, l3=l3)
    return _lm[key]


def plaintext(lang):
    m = lm(lang)
    return np.array([m["ix"][c] for c in letters(LANGS[lang][1]) if c in m["ix"]], np.int32)


def lm_score(seq, m):
    """bits per symbol of a known symbol sequence under model m (oracle reference)"""
    s = np.asarray(seq, np.int64)
    t = m["l1"][s[0]] + m["l2"][s[0], s[1]] + m["l3"][s[:-2], s[1:-1], s[2:]].sum()
    return float(t / len(s))


# ---------------------------------------------------------------- homophonic annealer (C)
CSRC = r"""
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
static uint64_t s0,s1;
static inline uint64_t nx(void){uint64_t a=s0,b=s1,r=a+b;b^=a;s0=((a<<55)|(a>>9))^b^(b<<14);s1=(b<<36)|(b>>28);return r;}
static inline double U(void){return (nx()>>11)*0x1.0p-53;}
static const float *L1,*L2,*L3;static int n_;
static inline double XL(double x){return x>0?x*log2(x):0;}
static inline double win(const int*p,int j){if(j==0)return L1[p[0]];if(j==1)return L2[p[0]*n_+p[1]];return L3[(p[j-2]*n_+p[j-1])*n_+p[j]];}
double anneal(int N,const int*c,int K,int n,const int*lo,const int*hi,const float*l1,const float*l2,const float*l3,
  const int*pp,const int*pos,const int*wp,const int*wi,int sweeps,int restarts,double T0,double T1,unsigned long long seed,int*gbest){
  L1=l1;L2=l2;L3=l3;n_=n;s0=seed*0x9E3779B97F4A7C15ULL+12345;s1=(seed+7)*0xD1B54A32D192ED03ULL+1;for(int i=0;i<20;i++)nx();
  int*g=malloc(4*K);int*p=malloc(4*N);double*d=malloc(8*(n+1));double best=-1e300;double*nl=malloc(8*n);
  for(int r=0;r<restarts;r++){
    for(int a=0;a<K;a++)g[a]=lo[a]+(int)(U()*(hi[a]-lo[a]+1));
    for(int i=0;i<N;i++)p[i]=g[c[i]];
    for(int x=0;x<n;x++)nl[x]=0;for(int a=0;a<K;a++)nl[g[a]]+=pp[a+1]-pp[a];
    for(int sw=0;sw<sweeps;sw++){
      double T=sweeps>1?T0*pow(T1/T0,(double)sw/(sweeps-1)):T1;int greedy=sw>=sweeps-3;
      for(int a=0;a<K;a++){if(hi[a]==lo[a]||pp[a]==pp[a+1])continue;double mx=-1e300;double na=pp[a+1]-pp[a];nl[g[a]]-=na;
        for(int y=lo[a];y<=hi[a];y++){for(int k=pp[a];k<pp[a+1];k++)p[pos[k]]=y;double t=0;for(int k=wp[a];k<wp[a+1];k++)t+=win(p,wi[k]);
          t+=XL(nl[y])-XL(nl[y]+na);d[y]=t;if(t>mx)mx=t;}
        int ch=lo[a];
        if(greedy){for(int y=lo[a];y<=hi[a];y++)if(d[y]>d[ch])ch=y;}
        else{double z=0;for(int y=lo[a];y<=hi[a];y++){d[y]=exp((d[y]-mx)/T);z+=d[y];}double u=U()*z;ch=hi[a];for(int y=lo[a];y<=hi[a];y++){u-=d[y];if(u<=0){ch=y;break;}}}
        g[a]=ch;nl[ch]+=na;for(int k=pp[a];k<pp[a+1];k++)p[pos[k]]=ch;}}
    double tot=0;for(int j=0;j<N;j++)tot+=win(p,j);tot+=XL((double)N);for(int x=0;x<n;x++)tot-=XL(nl[x]);
    if(tot>best){best=tot;memcpy(gbest,g,4*K);}}
  free(g);free(p);free(d);free(nl);return best;}
"""
_alib = None


def alib():
    global _alib
    if _alib is None:
        c, so = SP / "anneal.c", SP / "anneal.so"
        if not so.exists() or not c.exists() or c.read_text() != CSRC:
            c.write_text(CSRC)
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(c), "-lm"], check=True)
        _alib = ctypes.CDLL(str(so)); _alib.anneal.restype = ctypes.c_double
    return _alib


def solve(cells, m, lo=None, hi=None, sweeps=120, restarts=3, seed=0, T0=3.0, T1=0.05):
    """Maximum-likelihood homophonic score per symbol: trigram log2 P(decoded) + log2 P(cells | decoded letters)
    with homophone shares at their ML values; up to a constant this is mean log2 P3 + H(decoded letters).
    (Plain LM likelihood is maximised by degenerate maps, e.g. every cell -> 'i'.)"""
    c = np.ascontiguousarray(cells, np.int32); N = len(c); K = int(c.max()) + 1; n = m["n"]
    lo = np.zeros(K, np.int32) if lo is None else np.ascontiguousarray(lo, np.int32)
    hi = np.full(K, n - 1, np.int32) if hi is None else np.ascontiguousarray(hi, np.int32)
    pos = np.argsort(c, kind="stable").astype(np.int32)
    pp = np.r_[0, np.cumsum(np.bincount(c, minlength=K))].astype(np.int32)
    j = np.arange(N, dtype=np.int64)
    key = np.unique(np.concatenate([c.astype(np.int64) * N + j, c[:-1].astype(np.int64) * N + j[:-1] + 1, c[:-2].astype(np.int64) * N + j[:-2] + 2]))
    wc, wi = (key // N).astype(np.int32), np.ascontiguousarray(key % N, np.int32)
    wp = np.r_[0, np.cumsum(np.bincount(wc, minlength=K))].astype(np.int32)
    g = np.zeros(K, np.int32); P = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    tot = alib().anneal(N, P(c), K, n, P(lo), P(hi), P(m["l1"]), P(m["l2"]), P(m["l3"]), P(pp), P(pos), P(wp), P(wi),
                        sweeps, restarts, ctypes.c_double(T0), ctypes.c_double(T1), ctypes.c_ulonglong(seed), P(g))
    return tot / N, g


# ---------------------------------------------------------------- ciphertext alphabets
def lenbin(k):
    return 0 if k <= 3 else 1 if k == 4 else 2 if k == 5 else 3


def feature(w, part):
    g = units(w); A, Z = g[0], g[-1]
    if part == "AZ":
        return (A, Z)
    if part == "AZG":
        return (A, Z, any(u in GALLOWS for u in g))
    if part == "AZL":
        return (A, Z, lenbin(len(g)))
    if part == "ZL":
        return (Z, lenbin(len(g)))
    raise KeyError(part)


def cells(tokens, part):
    f = [feature(w, part) for w in tokens]
    keys = {k: i for i, k in enumerate(sorted(set(f), key=str))}
    return np.array([keys[k] for k in f], np.int32)


def edge_stream(tokens):
    """(c): A(w1) Z(w1) A(w2) Z(w2) ...; first-glyph cells may take folded classes 0-3, last-glyph cells 4-5"""
    A = sorted({units(w)[0] for w in tokens}); Z = sorted({units(w)[-1] for w in tokens})
    ia, iz = {u: i for i, u in enumerate(A)}, {u: len(A) + i for i, u in enumerate(Z)}
    s = np.empty(2 * len(tokens), np.int32)
    s[0::2] = [ia[units(w)[0]] for w in tokens]; s[1::2] = [iz[units(w)[-1]] for w in tokens]
    K = len(A) + len(Z)
    lo = np.r_[np.zeros(len(A)), np.full(len(Z), 4)].astype(np.int32); hi = np.r_[np.full(len(A), 3), np.full(len(Z), 5)].astype(np.int32)
    return s, lo, hi, K


# ---------------------------------------------------------------- (a) differential glyph-sum: staged beam
def H(h):
    p = h / np.maximum(h.sum(-1, keepdims=True), 1e-12)
    return -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(-1)


def unit_matrix(tokens, min_count=5):
    g = [units(w) for w in tokens]; cnt = Counter(u for x in g for u in x)
    U = sorted(u for u, k in cnt.items() if k >= min_count); ui = {u: i for i, u in enumerate(U)}
    X = np.zeros((len(g), len(U)), np.int16); ok = np.ones(len(g), bool)
    for i, x in enumerate(g):
        for u in x:
            if u in ui:
                X[i, ui[u]] += 1
            else:
                ok[i] = False
    return X, ok, U


def dsum_beam(tokens, n, B=1000, B0=4000):
    X, ok, U = unit_matrix(tokens)
    Xt, ct = np.unique(X[ok], axis=0, return_counts=True)
    pv = ok[1:] & ok[:-1]; D = (X[1:].astype(np.int32) - X[:-1])[pv]
    Dt, cd = np.unique(D, axis=0, return_counts=True)
    sT, sD = Xt != 0, Dt != 0; nu = len(U)
    order, S = [], np.zeros(nu, bool)
    for _ in range(nu):  # greedy unit order: most newly supported mass first
        best = None
        for u in np.where(~S)[0]:
            S2 = S.copy(); S2[u] = True
            gain = ct[(sT & ~S2).sum(1) == 0].sum() + cd[(sD & ~S2).sum(1) == 0].sum()
            if best is None or gain > best[0]:
                best = (gain, u)
        order.append(best[1]); S[best[1]] = True
    rank = np.empty(nu, int); rank[order] = np.arange(nu)
    stT = np.where(sT, rank[None, :], -1).max(1); stD = np.where(sD, rank[None, :], -1).max(1)
    V = np.zeros((1, 0), np.int64); hc = np.zeros((1, n)); hd = np.zeros((1, n)); hd[0, 0] = cd[stD < 0].sum()
    reps = [0] + [d for d in range(1, n) if n % d == 0]
    for k, u in enumerate(order):
        xs = np.array(reps if k == 0 else range(n)); nb = len(V); cols = order[:k]
        nT, nD = np.where(stT == k)[0], np.where(stD == k)[0]
        bT = (Xt[nT][:, cols].astype(np.int64) @ V.T) % n if k else np.zeros((len(nT), nb), np.int64)
        bD = (Dt[nD][:, cols].astype(np.int64) @ V.T) % n if k else np.zeros((len(nD), nb), np.int64)
        aT, aD = Xt[nT, u].astype(np.int64), Dt[nD, u].astype(np.int64)
        off = n * np.arange(nb)[None, :]
        J = np.empty((nb, len(xs))); HC, HD = [], []
        for j, x in enumerate(xs):
            h1 = hc + np.bincount(((bT + aT[:, None] * x) % n + off).ravel(), np.repeat(ct[nT], nb), nb * n).reshape(nb, n)
            h2 = hd + np.bincount(((bD + aD[:, None] * x) % n + off).ravel(), np.repeat(cd[nD], nb), nb * n).reshape(nb, n)
            J[:, j] = H(h1) - H(h2); HC.append(h1); HD.append(h2)
        keep = B0 if k < 3 else B
        flat = np.argsort(-J.ravel(), kind="stable")[:keep]; bi, xi = np.divmod(flat, len(xs))
        V = np.c_[V[bi], xs[xi]]; hc = np.stack(HC)[xi, bi]; hd = np.stack(HD)[xi, bi]
    v = np.zeros(nu, np.int64); v[order] = V[0]
    return dict(J=float(H(hc[0]) - H(hd[0])), Hc=float(H(hc[0])), Hd=float(H(hd[0])), key=dict(zip(U, v.tolist())), n=n, units=U, X=X, ok=ok, v=v)


def dstream(res):
    """class differences d_i = class(w_i) - class(w_{i-1}) for valid neighbour pairs; index i of the later token"""
    X, ok, v, n = res["X"], res["ok"], res["v"], res["n"]
    c = (X.astype(np.int64) @ v) % n
    i = np.where(ok[1:] & ok[:-1])[0] + 1
    return (c[i] - c[i - 1]) % n, i


def J_of(tokens, key, n):
    X, ok, U = unit_matrix(tokens, 1)
    v = np.array([key.get(u, 0) for u in U], np.int64); c = (X.astype(np.int64) @ v) % n
    i = np.where(ok[1:] & ok[:-1])[0] + 1
    return float(H(np.bincount(c[ok], minlength=n)[None])[0] - H(np.bincount((c[i] - c[i - 1]) % n, minlength=n)[None])[0])


# ---------------------------------------------------------------- positive controls from the contest generator
_glib = None


def glib():
    global _glib
    if _glib is None:
        src = CL.SRC
        old = "}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);"; assert old in src
        src = src.replace(old, "}else if(EXT){for(int w=0;w<V;w++)c[w]=EXT[(size_t)k*V+w];}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);")
        src = src.replace("static f32 *G=0;", "static f32 *G=0;\nstatic i32*EXT=0;static int DIFF=0; void set_ext(i32*e,int d){EXT=e;DIFF=d;}")
        old = "if(msg){s=sym[js++%nsym];"; assert old in src
        src = src.replace(old, old + "if(DIFF&&i>0){int pc_=cls[(size_t)k*V+out[i-1]];if(pc_>=0)s=(s+pc_)%nc;}")
        c, so = SP / "gen.c", SP / "gen.so"
        c.write_text(src)
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-w", "-o", str(so), str(c), "-lm"], check=True)
        _glib = ctypes.CDLL(str(so))
    CL._lib = _glib
    return _glib


def deal(mass, q, rng, jit=0.3):
    """assign cells (by mass, heaviest first, jittered) to symbols with the largest remaining deficit"""
    out = -np.ones(len(mass), np.int64); d = q * mass.sum()
    for x in np.argsort(-(mass * np.exp(jit * rng.standard_normal(len(mass))))):
        if mass[x] <= 0:
            continue
        s = int(np.argmax(d + 1e-12 * rng.random(len(q)))); out[x] = s; d[s] -= mass[x]
    return out


def table(C, theta, design, q, rng, q4=None, q2=None):
    """class of every word type in the generator's word book; -1 for words never used"""
    m = ((1 - theta[6]) * C.pe + theta[6] * C.pt).mean(0).astype(float)
    T = C.types
    if design == "dsum":  # glyph numbers mod n, best of 300 random tables for equal class use (as r2)
        g = [units(w) for w in T]; us = sorted({u for x in g for u in x}); ui = {u: i for i, u in enumerate(us)}
        G = np.zeros((len(g), len(us)), np.int64)
        for i, x in enumerate(g):
            for u in x:
                G[i, ui[u]] += 1
        n = len(q); best = (None, 9e9, None)
        for _ in range(300):
            v = rng.integers(0, n, len(us)); c = (G @ v) % n; cm = np.bincount(c, weights=m, minlength=n) * n / m.sum()
            sc = float(np.abs(np.log(cm + 1e-3)).max())
            if sc < best[1]:
                best = (c, sc, dict(zip(us, v.tolist())))
        c, key = best[0], best[2]
    elif design == "fold":  # first glyph -> 4 classes, last glyph -> 2 classes, each balanced to the folded letters
        A = np.array([units(w)[0] for w in T]); Z = np.array([units(w)[-1] for w in T])
        ua, ia = np.unique(A, return_inverse=True); uz, iz = np.unique(Z, return_inverse=True)
        ga = deal(np.bincount(ia, weights=m), q4, rng, 0.2); gz = deal(np.bincount(iz, weights=m), q2, rng, 0.2)
        c = np.maximum(ga[ia], 0) * 2 + np.maximum(gz[iz], 0); key = dict(A=dict(zip(ua.tolist(), ga.tolist())), Z=dict(zip(uz.tolist(), gz.tolist())))
    else:  # b-designs: a feature cell -> one letter
        f = [feature(w, design) for w in T]; ks = sorted(set(f), key=str); ki = {k: i for i, k in enumerate(ks)}
        fi = np.array([ki[k] for k in f]); g = deal(np.bincount(fi, weights=m, minlength=len(ks)), q, rng)
        c = g[fi]; key = None
    c = np.where(m > 0, c, -1).astype(np.int32)
    return c, key


def positive(C, theta, design, lang, rate, seed):
    """Generate one ciphertext in the frame of C. Returns tokens, per-token truth (-1 = not carried), key."""
    L = glib(); rng = np.random.default_rng(seed + 1000)
    pt = plaintext(lang); n = lm(lang)["n"]
    if design == "fold":
        al = lm(lang)["alpha"]; cnt = Counter(al[x] for x in pt)
        f4, f2 = fold(cnt, 4, al), fold(cnt, 2, al)
        a, b = pt[0:len(pt) // 2 * 2:2], pt[1:len(pt) // 2 * 2:2]
        sym = np.array([f4[al[x]] * 2 + f2[al[y]] for x, y in zip(a, b)], np.int32); S = 8
        q4 = np.bincount([f4[al[x]] for x in a], minlength=4) / len(a); q2 = np.bincount([f2[al[y]] for y in b], minlength=2) / len(b)
        tab, key = table(C, theta, design, None, rng, q4, q2); pair = np.c_[a, b]
    else:
        sym, S = pt, n; q = np.bincount(pt, minlength=n) / len(pt)
        if design == "dsum":
            q = np.full(n, 1.0 / n)  # differential: class walk is uniform
        tab, key = table(C, theta, design, q, rng)
    name = f"r3_{design}_{lang}"; CL._sym[(name, "L")] = (np.ascontiguousarray(sym, np.int32), S)
    ext = np.ascontiguousarray(np.tile(tab, C.L.NH), np.int32)
    L.set_ext(ctypes.c_void_p(ext.ctypes.data), int(design == "dsum"))
    w, car = C.generate(theta, ("L", "h"), rate, seed, source=name)
    L.set_ext(ctypes.c_void_p(0), 0)
    r = np.random.default_rng(seed); need = int(C.N * rate) + 200
    k = r.integers(0, max(1, len(sym) - need)); seg = sym[k:k + need]
    truth = -np.ones(len(w), np.int64); mi = np.where(car == 1)[0]; truth[mi] = seg[:len(mi)]
    out = dict(tokens=[C.types[x] for x in w], truth=truth.tolist(), design=design, lang=lang, rate=rate, seed=seed)
    if design == "fold":
        pr = -np.ones((len(w), 2), np.int64); pr[mi] = pair[k:k + need][:len(mi)]
        out["pair"] = pr.tolist(); out["truth_cls"] = [int(tab[x]) for x in w]
    if design == "dsum":
        out["key"] = key
    else:
        out["cls"] = [int(tab[x]) for x in w]
    # self-check: the intended reader decodes with the key
    c = tab[w]
    if design == "dsum":
        dec = (c[1:] - c[:-1]) % S; ok = truth[1:] >= 0; out["reader_acc"] = float(np.mean(dec[ok] == truth[1:][ok]))
    elif design == "fold":
        ok = truth >= 0; out["reader_acc"] = float(np.mean(c[ok] == truth[ok]))
    else:
        ok = truth >= 0; out["reader_acc"] = float(np.mean(c[ok] == truth[ok]))
    return out


def corrupt(tokens, truth, e, seed):
    """replace a share e of tokens by random tokens of the same text (transcription or scribal error)"""
    rng = np.random.default_rng(seed); t = list(tokens); tr = list(truth)
    for i in np.where(rng.random(len(t)) < e)[0]:
        t[i] = tokens[rng.integers(len(tokens))]; tr[i] = -1
    return t, tr
