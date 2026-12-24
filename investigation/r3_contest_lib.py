"""Joined contest, part 1: one family of writing procedures, with every message carrier writing by the same habits.

Built on r2_contest_lib (layout, word book, fit-half tables, 15 statistics). Three repairs, all asked for by reviewers.
(1) TWO MORE PARAMETERS IN EVERY CELL (9 in all): gam = strength (0-2) of a second word-edge table learned on the fit half,
    first glyph -> next first glyph and last -> next last, beyond the touching rule (Rule 2, sh- then q-); lam = exponent
    (0.5-3) on the line-start / line-end / gap tables.
(2) A PATIENT WRITER. A message fixes only the class of the next word. The writer then does exactly what the no-message
    writer does (copy, altered copy, or a fresh word weighted by drift, touching rule, Rule 2, line edges), again and again
    until the word falls in the class. So P(word | history, class) equals the no-message law restricted to the class, and
    no habit is lost beyond what the class itself forbids. (After 200 failures: a fresh word from inside the class.)
(3) MESSAGE CARRIERS (all decodable by table; h = one key per hand, s = a key per folded sheet)
    L letter -> class of whole words | N letter pair -> class of whole words | W word -> class of whole words (code book)
    M letter -> class of word middles | P letter pair -> one first glyph + one last glyph (no homophones)
    F4, F8  folded homophonic edge cipher: letter pair -> one of 4 (8) classes of first glyphs and one of 2 (4) classes of
            last glyphs. F4n, F8n: glyphs dealt to classes by weight only. F4, F8: the scribe also balances the classes so
            that each holds glyphs suited to every place (least information between class and context among 400 deals).
    D  differential glyph sum: every glyph has a number, class = sum mod n (n letters), letter = class(word) - class(word
       before) mod n. DN the same with two number tables, so a letter pair per word. G plain glyph sum, no difference.
    E  D with homophones: sums mod 100, and each letter owns as many of the 100 differences as its frequency asks for, so
       the writer may take any word whose difference belongs to the letter. Added after a generator-only check (no manuscript
       value of any message cell had been computed) showed that in D common letters favour the same word pairs again and
       again, which the repeated-pair statistic J sees.
Rate = share of words that carry; the others are unmarked nulls written by habit.
"""
import ctypes
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from investigation import r2_contest_lib as LB
from investigation.common import SCRATCH

OUT = SCRATCH / "r3_contest"
OUT.mkdir(exist_ok=True)
NAMES = LB.NAMES
PARAMS = LB.PARAMS + ["gam", "lam"]
LOW, HIGH = np.r_[LB.LOW, 0, .5], np.r_[LB.HIGH, 2, 3]
SOURCES, UNSEEN = LB.SOURCES, LB.UNSEEN
L10, H10 = np.r_[LOW, .7], np.r_[HIGH, 1.7]  # 10th, used only by r3_contest_sharp: tau, word-book weights to the power tau
theta = lambda u: L10[:len(u)] + np.asarray(u) * (H10 - L10)[:len(u)]

src = LB.SRC


def sub(a, b):
    global src
    assert src.count(a) == 1, (src.count(a), a[:80])
    src = src.replace(a, b)


sub("#define NT (1<<20)", """#define NT (1<<20)
static const f32*E2=0,*E3=0;static double GA=0,LA=1;static const i32*EXT=0;static int DIFF=0;static double TRIES=0,GAVEUP=0;static const i32*HOM=0;static int HN=0,HD=0;void seth(const i32*h,int n,int d){HOM=h;HN=n;HD=d;}
void setx(const f32*a,const f32*b,double g,double l,const i32*e,int d){E2=a;E3=b;GA=g;LA=l;EXT=e;DIFF=d;TRIES=GAVEUP=0;}
double tries(int k){return k?GAVEUP:TRIES;}""")
sub("}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);", "}else if(EXT){memcpy(c,EXT+(size_t)k*V,4*(size_t)V);}else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);")
sub("/* words ordered by first glyph for free picks */\n  i32*oa=malloc(4*V),*as=calloc(NA+1,4);for(int w=0;w<V;w++)as[L->A[w]+1]++;for(int a=0;a<NA;a++)as[a+1]+=as[a];{i32*f=calloc(NA,4);for(int w=0;w<V;w++)oa[as[L->A[w]]+f[L->A[w]]++]=w;free(f);}",
    "/* words ordered by (first, last) glyph for exact free picks */\n  int NQ=NA*NZ;i32*oa=malloc(4*V),*as=calloc(NQ+1,4);\n#define AZ_(w) (L->A[w]*NZ+L->Z[w])\n  for(int w=0;w<V;w++)as[AZ_(w)+1]++;for(int a=0;a<NQ;a++)as[a+1]+=as[a];{i32*f=calloc(NQ,4);for(int w=0;w<V;w++)oa[as[AZ_(w)]+f[AZ_(w)]++]=w;free(f);}\n  i32*cd=malloc(4*(V+1));double*cw=malloc(8*(V+1)),*cm=malloc(8*(NQ+1));")
sub("for(int a=0;a<NA;a++)fa[a]=expf(beta*e[a]);}", "const f32*e2=E2+(g*NA+L->A[out[i-1]])*NA;for(int a=0;a<NA;a++)fa[a]=expf(beta*e[a]+GA*e2[a]);}")
sub("for(int a=0;a<NA;a++)fa[a]=e[a];}", "for(int a=0;a<NA;a++)fa[a]=st?powf(e[a],LA):e[a];}")
sub("for(int z=0;z<NZ;z++){fz[z]=e[z];if(fz[z]>mz)mz=fz[z];}}", "const f32*e3=(st==0&&i>0)?E3+(g*NZ+L->Z[out[i-1]])*NZ:0;for(int z=0;z<NZ;z++){fz[z]=(en?powf(e[z],LA):e[z])*(e3?expf(GA*e3[z]):1);if(fz[z]>mz)mz=fz[z];}}")
sub("if(mp[k][s+1]==mp[k][s]){/* empty", "if(!HN&&mp[k][s+1]==mp[k][s]){/* empty")
sub("if(msg){s=sym[js++%nsym];", """if(msg){s=sym[js++%nsym];
      if(DIFF&&i>0){int pc=cls[(size_t)k*V+out[i-1]];if(pc>=0)s=DIFF<nc?((s/DIFF+pc/DIFF)%DIFF)*DIFF+(s%DIFF+pc%DIFF)%DIFF:(s+pc)%nc;}""")
# the whole choice step, rewritten: one law for none and for messages
a = src.index("    int w=-1;double u=U();\n    if(u<ce+ca)")
b = src.index("    out[i]=w;carried[i]=msg;}")
src = src[:a] + """    int w=-1;i32*cl_=cls?cls+(size_t)k*V:0;
    double ct=0;for(int q_=0;q_<NQ;q_++){if(as[q_+1]>as[q_]){double x=cum[as[q_+1]]-cum[as[q_]];if(x>0)ct+=x*fa[q_/NZ]*fz[q_%NZ];}cm[q_]=ct;}
    double cs_=0;int nc_=0;int pc_=HN&&HD&&i>0?cl_[out[i-1]]:0;if(msg)for(int rr=0;rr<(HN?HN:1);rr++){int q_=s;if(HN){if(HOM[rr]!=s)continue;q_=(rr+pc_)%HN;}for(int j=mp[k][q_];j<mp[k][q_+1];j++){int v=mem[k][j];cs_+=p[v]*fa[L->A[v]]*fz[L->Z[v]];cd[nc_]=v;cw[nc_++]=cs_;}}
#define FITS(v) (HN?HOM[(cl_[v]-pc_+HN)%HN]==s:cl_[v]==s)
    double pf=msg?cs_/ct:1;int tr=0;
    for(;tr<200&&w<0;tr++){int fresh=1;double u=U();
      if(u<ce+ca){int lag=1+(int)(log(U()+1e-300)/log(1-rho));
        if(i-lag>=s0){int src=out[i-lag];
          if(u<ce){double f=fa[L->A[src]]*fz[L->Z[src]];if(U()<f){fresh=0;if(!msg||FITS(src))w=src;}}
          else{double c=0;int a=L->nbp[src],b=L->nbp[src+1];for(int j=a;j<b;j++){int v=L->nb[j];c+=p[v]*fa[L->A[v]]*fz[L->Z[v]];}
            if(c>0){fresh=0;double t=U()*c;int v=-1;for(int j=a;j<b;j++){v=L->nb[j];t-=p[v]*fa[L->A[v]]*fz[L->Z[v]];if(t<=0)break;}if(!msg||FITS(v))w=v;}}}}
      if(!fresh)continue;
      if(!msg){double t=U()*ct;int lo=0,hi=NQ-1;while(lo<hi){int md=(lo+hi)/2;if(cm[md]>t)hi=md;else lo=md+1;}
        double y=cum[as[lo]]+U()*(cum[as[lo+1]]-cum[as[lo]]);int x=as[lo],z=as[lo+1]-1;while(x<z){int md=(x+z+1)/2;if(cum[md]<=y)x=md;else z=md-1;}w=oa[x];}
      else if(U()<pf)break;}
    if(msg){TRIES+=tr+1;if(w<0){if(tr>=200)GAVEUP++;
      if(cs_>0){double t=U()*cs_;int lo=0,hi=nc_-1;while(lo<hi){int md=(lo+hi)/2;if(cw[md]>t)hi=md;else lo=md+1;}w=cd[lo];}
      else w=cd[R(nc_)];}}
    if(w<0)w=oa[0];
""" + src[b:]
sub("free(p0);free(oa);free(as);", "free(p0);free(oa);free(as);free(cw);free(cm);free(cd);")

c, so = OUT / "r3b.c", OUT / "r3b.so"
if not so.exists() or not c.exists() or c.read_text() != src:
    c.write_text(src)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-w", "-o", str(so), str(c), "-lm"], check=True)
lib = ctypes.CDLL(str(so))
lib.tries.restype = ctypes.c_double
LB._lib = lib
P = lambda x: ctypes.c_void_p(x.ctypes.data) if x is not None else ctypes.c_void_p(0)

CELLS = [(None, "h", 0.0)] + [(k, s, r) for k, s, r in [
    ("L", "h", .5), ("L", "h", 1.), ("L", "s", .5), ("L", "s", 1.), ("N", "h", .5), ("N", "h", 1.), ("N", "s", 1.),
    ("W", "h", .5), ("W", "h", 1.), ("W", "s", 1.), ("M", "h", .5), ("M", "h", 1.), ("M", "s", 1.), ("P", "h", 1.),
    ("F4", "h", .5), ("F4", "h", 1.), ("F8", "h", .5), ("F8", "h", 1.), ("F4n", "h", 1.), ("F8n", "h", 1.),
    ("G", "h", 1.), ("D", "h", .5), ("D", "h", 1.), ("DN", "h", .5), ("DN", "h", 1.), ("E", "h", .5), ("E", "h", 1.)]]
name = lambda c: "none" if c[0] is None else f"{c[0]}{c[1]}@{c[2]}"
CELL = {name(x): x for x in CELLS}


@lru_cache(None)
def _alphabet(source):
    import unicodedata
    return sorted({ch for ch in unicodedata.normalize("NFD", LB.natural_text(source).lower()) if "a" <= ch <= "z"})


def deal(mass, k, rng, jit):
    """Heaviest first, each to the emptiest class."""
    o = np.argsort(-mass * np.exp(jit * rng.standard_normal(len(mass)))); cl, m = np.zeros(len(mass), np.int32), np.zeros(k)
    for g in o:
        j = int(np.argmin(m)); cl[g] = j; m[j] += mass[g]
    return cl


def match(q, mass, rng, jit=0.2):
    """Letters (weights q) onto classes (weights mass), folding where needed."""
    left = mass / mass.sum(); out = np.zeros(len(q), np.int32)
    for s in np.argsort(-q * np.exp(jit * rng.standard_normal(len(q)))):
        j = int(np.argmax(left)); out[s] = j; left[j] -= q[s] / q.sum()
    return out


def info(x, y):
    T = np.zeros((x.max() + 1, y.max() + 1)); np.add.at(T, (x, y), 1); T /= T.sum()
    e = T.sum(1, keepdims=True) * T.sum(0, keepdims=True); m = T > 0
    return float((T[m] * np.log2(T[m] / e[m])).sum())


class Corpus(LB.Corpus):
    def __init__(self, segs, frame, fit=0, **k):
        super().__init__(segs, frame, fit=fit, **k)
        f, t, A, Z = self.f, self.ids, self.a["A"], self.a["Z"]; NS, NA, NZ = self.pe.shape[0], len(self.uA), len(self.uZ)
        i = np.arange(len(t) - 1); i = i[(f["seg"][i] == f["seg"][i + 1]) & (f["clean"][i] == 1) & (f["half"][i] == 0)]

        def second(x, y, z, nx, ny, nz):  # log lift of (x, next y) beyond z -> y
            T = np.zeros((nz, ny)); np.add.at(T, (z, y), 1); Q = T / np.maximum(T.sum(1, keepdims=True), 1)
            X = np.zeros((nx, nz)); np.add.at(X, (x, z), 1); O = np.zeros((nx, ny)); np.add.at(O, (x, y), 1)
            return np.log((O + 3) / (X @ Q + 3))
        E2, E3 = np.zeros((NS, NA, NA), np.float32), np.zeros((NS, NZ, NZ), np.float32)
        for s in range(NS):
            k = i[f["str"][i] == s]; a, z, a2, z2 = A[t[k]], Z[t[k]], A[t[k + 1]], Z[t[k + 1]]
            E2[s] = second(a, a2, z, NA, NA, NZ); E3[s] = second(z, z2, a2, NZ, NZ, NA)
        self.E2, self.E3 = np.ascontiguousarray(E2), np.ascontiguousarray(E3)
        self.nh = int(f["hand"].max()) + 1; self._tab = {}
        self.half0 = np.where(f["half"] == 0)[0]
        # context codes, fit half: last glyph before (or place), and place in line
        prev = np.where(f["st"] == 0, np.r_[0, Z[t[:-1]]], NZ + f["st"]); prevA = np.where(f["st"] == 0, np.r_[0, A[t[:-1]]], NA + f["st"])
        self.ctx = [(prev[self.half0], prevA[self.half0]), (np.where(f["en"] == 0, 0, f["en"])[self.half0], prev[self.half0])]

    def glyph_deals(self, side, k, tuned, rng):
        key = (side, k)
        if key not in self._tab:
            r = np.random.default_rng(40 + side * 10 + k); g = self.a["AZ"[side]][self.ids[self.half0]]; n = len([self.uA, self.uZ][side])
            m = np.bincount(g, minlength=n) + 0.1; ds = [deal(m, k, r, 0.7) for _ in range(400)]; sc = [sum(info(d[g], c) for c in self.ctx[side]) for d in ds]
            H = [-(q * np.log2(q)).sum() for q in (np.bincount(d, weights=m, minlength=k) / m.sum() for d in ds)]
            ok = [j for j in np.argsort(sc) if H[j] >= 0.93 * np.log2(k)] or list(np.argsort(sc))
            self._tab[key] = ([ds[j] for j in ok[:8]], [ds[j] for j in range(400) if H[j] >= 0.93 * np.log2(k)] or ds, m)
        good, all_, m = self._tab[key]; pool = good if tuned else all_
        return pool[rng.integers(len(pool))], m

    def sums(self, n, rng):
        """A number for every glyph; class = sum mod n. The scribe keeps tables that use the classes about equally."""
        if n not in self._tab:
            g = [LB.U.findall(w) for w in self.types]; units = sorted({u for x in g for u in x}); ui = {u: i for i, u in enumerate(units)}
            G = np.zeros((len(g), len(units)), np.float32)
            for i, x in enumerate(g):
                for u in x:
                    G[i, ui[u]] += 1
            mass = np.bincount(self.ids[self.half0], minlength=len(g)) / len(self.half0); on = np.where(mass > 0)[0]; r = np.random.default_rng(99); cand = []
            for _ in range(400):
                v = r.integers(0, n, len(units)); cm = np.bincount((G[on] @ v).astype(int) % n, weights=mass[on], minlength=n) * n
                cand.append((float((np.maximum(cm, 1e-9) * np.log2(np.maximum(cm, 1e-9))).mean()), v))
            cand.sort(key=lambda x: x[0]); self._tab[n] = ([((G @ v).astype(int) % n).astype(np.int32) for _, v in cand[:12]], units, [v for _, v in cand[:12]])
        T = self._tab[n][0]; i = rng.integers(len(T))
        return T[i]

    def same(self, c):  # how often the fit half's neighbours share a class: which letter should be 'shift 0'
        t, f = self.ids, self.f; i = self.half0[:-1]; i = i[f["seg"][i] == f["seg"][np.minimum(i + 1, len(t) - 1)]]
        return float(np.mean(c[t[i]] == c[t[i + 1]]))

    def carrier(self, kind, source, need, rng):
        """-> code for C, symbols, number of classes, class table per hand (or None), modulus of the difference."""
        if kind in ("L", "N", "W", "M"):
            sym, S = LB.symbols(source, kind); k = rng.integers(0, max(1, len(sym) - need))
            return 2 if kind == "M" else 1, sym[k:k + need], S, None, 0
        A, Z = self.a["A"], self.a["Z"]
        let, S = LB.symbols(source, "L"); two = kind not in ("D", "G", "E"); m = need * (2 if two else 1)
        k = rng.integers(0, max(1, len(let) - m)); x = let[k:k + m]; q = np.bincount(let, minlength=S).astype(float)
        if two:
            x = x[:len(x) // 2 * 2].reshape(-1, 2)
        if kind[0] == "F":
            kF, kL = {"4": (4, 2), "8": (8, 4)}[kind[1]]; tuned = not kind.endswith("n")
            cF, mF = self.glyph_deals(0, kF, tuned, rng); cL, mL = self.glyph_deals(1, kL, tuned, rng)
            fF = match(q, np.bincount(cF, weights=mF, minlength=kF), rng); fL = match(q, np.bincount(cL, weights=mL, minlength=kL), rng)
            return 1, fF[x[:, 0]] * kL + fL[x[:, 1]], kF * kL, np.tile(cF[A] * kL + cL[Z], self.nh), 0
        if kind == "P":
            NA, NZ = len(self.uA), len(self.uZ); t = self.ids[self.half0]
            mA, mZ = np.bincount(A[t], minlength=NA) + 0., np.bincount(Z[t], minlength=NZ) + 0.
            gA, gZ = match(q, mA, rng), match(q, mZ, rng); s = gA[x[:, 0]] * NZ + gZ[x[:, 1]]; c = A * NZ + Z
            use = np.zeros(NA * NZ); np.add.at(use, c, self.pe.sum(0) + 1e-3 * self.pt.sum(0)); best = use.reshape(NA, NZ).argmax(1)
            return 1, np.where(use[s] > 0, s, s // NZ * NZ + best[s // NZ]), NA * NZ, np.tile(c, self.nh), 0
        if kind == "E":  # medieval spelling merges first (k c, j y i, v w u, z s), then 100 differences shared out by frequency
            ab = np.unique([ch for ch in _alphabet(source)]); to = {"k": "c", "j": "i", "y": "i", "v": "u", "w": "u", "z": "s"}
            mp = np.array([list(ab).index(to.get(ch, ch)) if to.get(ch, ch) in ab else j for j, ch in enumerate(ab)], np.int32)
            x = mp[x]; q = np.bincount(mp[let], minlength=S) / len(let); n = 100; c = self.sums(n, rng); m = np.bincount(c, weights=self.pe.mean(0), minlength=n)
            dm = np.array([(m * np.roll(m, -r)).sum() for r in range(n)]); dm[0] = max(dm[0], self.same(c)); dm /= dm.sum(); hom = np.zeros(n, np.int32)
            left = np.where(q > 0, np.maximum(q, .006), 0) / np.where(q > 0, np.maximum(q, .006), 0).sum()
            for r in np.argsort(-dm * np.exp(.1 * rng.standard_normal(n))):
                hom[r] = int(np.argmax(left)); left[hom[r]] -= dm[r]
            miss = [j for j in range(S) if q[j] > 0 and j not in hom]  # a letter left without a difference is written as its nearest in frequency (rare)
            for j in miss:
                x = np.where(x == j, hom[rng.integers(n)], x)
            self.hom = np.ascontiguousarray(hom, np.int32); return 1, x, n, np.tile(c, self.nh), 0
        c = self.sums(S, rng)
        if kind == "G":
            return 1, rng.permutation(S)[x] * 0 + match_perm(q, np.bincount(c, weights=self.pe.mean(0), minlength=S), rng)[x], S, np.tile(c, self.nh), 0
        zero = int(np.argmin(np.abs(q / q.sum() - self.same(c)))); perm = 1 + rng.permutation(S - 1); perm = np.insert(perm, zero, 0)
        if kind == "D":
            return 1, perm[x], S, np.tile(c, self.nh), S
        c2 = self.sums(S, rng)
        return 1, perm[x[:, 0]] * S + perm[x[:, 1]], S * S, np.tile(c * S + c2, self.nh), S

    def make(self, th, cell, seed, source=None, full=False):
        out, car = np.empty(self.N, np.int32), np.zeros(self.N, np.int32); rng = np.random.default_rng(seed); kind, scope, rate = cell
        code, sym, S, ext, diff = 0, np.zeros(1, np.int32), 1, None, 0
        if kind:
            code, sym, S, ext, diff = self.carrier(kind, source or SOURCES[rng.integers(len(SOURCES))], int(self.N * rate) + 200, rng)
        sym = np.ascontiguousarray(sym, np.int32); ext = None if ext is None else np.ascontiguousarray(ext, np.int32); th = np.ascontiguousarray(th, np.float64)
        self.hom = self.hom if kind == "E" else None; lib.seth(P(self.hom), 100 if kind == "E" else 0, 1)
        lib.setx(P(self.E2), P(self.E3), ctypes.c_double(th[7]), ctypes.c_double(th[8]), P(ext), diff)
        pe = self.pe
        if len(th) > 9:
            pe = np.where(pe > 0, pe, 1) ** th[9] * (pe > 0); pe = np.ascontiguousarray(pe / pe.sum(1, keepdims=True), np.float32)
        lib.generate(ctypes.c_uint64(int(rng.integers(1 << 62))), ctypes.byref(self.L), ctypes.byref(self.F), P(pe), P(self.pt), P(self.E), P(self.LS), P(self.LE),
                     P(th), code, int(scope == "s"), ctypes.c_double(rate), P(sym), len(sym), S, P(out), P(car))
        return (out, car, sym, S, ext, diff) if full else out

    def both(self, w, seed=1):
        return np.r_[self.stats(w, 0, seed), self.stats(w, 1, seed + 1)]

    def sim(self, u, cell, seed, source=None):
        return self.both(self.make(theta(u), cell, seed, source), seed % (1 << 40) + 1)


def match_perm(q, mass, rng):
    """One class per letter, common letters on the well-used classes."""
    p = np.zeros(len(q), np.int32); p[np.argsort(-q * np.exp(.1 * rng.standard_normal(len(q))))] = np.argsort(-mass)
    return p


def decode(C, made):
    """Read the message back with the key: share of carried symbols recovered exactly."""
    w, car, sym, S, ext, diff = made; c = ext[C.f["hand"] * len(C.types) + w]; i = np.where(car == 1)[0]; pc = np.r_[0, c[:-1]]
    if C.hom is not None:
        d = C.hom[(c - pc) % 100]
    elif diff:
        n = diff; d = ((c // n - pc // n) % n) * n + (c % n - pc % n) % n if S > n else (c - pc) % n
        d[0] = c[0]
    else:
        d = c
    return float(np.mean(d[i] == sym[:len(i)]))


def shq(C, w, half=None):
    """sh- then q- and q- then sh-, inside segments, READING ORDER (row = word, column = next word): observed, expected given
    the first word's last glyph (touching rule), pooled over strata."""
    f, A, Z = C.f, C.a["A"], C.a["Z"]; i = np.arange(C.N - 1); i = i[(f["seg"][i] == f["seg"][i + 1]) & (f["clean"][i] == 1)]
    if half is not None:
        i = i[f["half"][i] == half]
    a, z, b = C.uA[A[w[i]]], Z[w[i]], C.uA[A[w[i + 1]]]; r = {}
    for x, y in (("sh", "q"), ("q", "sh"), ("ch", "q")):
        o = np.sum((a == x) & (b == y)); e = 0.
        for s in np.unique(f["str"][i]):
            for g in np.unique(z):
                m = (z == g) & (f["str"][i] == s)
                if m.any():
                    e += np.sum(a[m] == x) * np.mean(b[m] == y)
        r[x + ">" + y] = (int(o), round(float(e), 1))
    return r
