"""Adjudicator check of contest-2: is the Currier B rejection of dense messages a property of the family?
The family makes first-to-first ('chain') dependence only through copying, which message classes block. Here
EVERY cell gets the same 8th free parameter gamma: the writer weights a word's first glyph by
exp(gamma * FF[first glyph of previous word, first glyph]), FF = first-to-first log ratio beyond the touching
rule, learned from the fit half only (as E is). Same prior box for the other 7, gamma in [0, 2.5] (or fixed 0 as
a reproduction control), same 240-draw budget, same surrogate, same 20-draw parametric bootstrap. Frame B,
original split, ZL. Decision rule fixed before the run: if any rate>=0.5 cell that had p=0 reaches p>=0.05
with gamma, contest-2's 'excluded' is family-dependent.
Run: python -m investigation.r2_review_adj_contest_ff"""
import ctypes, subprocess, sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from investigation import r2_contest_lib as CL
from investigation.r1_prod_edges import segments
from investigation.common import save
from investigation.common import SCRATCH

OUT = SCRATCH / "adj"
SRC = CL.SRC.replace("const f32*LE,\n  const double*th", "const f32*LE,const f32*FF,\n  const double*th")
SRC = SRC.replace("rho=th[5],nu=th[6];", "rho=th[5],nu=th[6],gam=th[7];")
SRC = SRC.replace("if(st==0&&i>0){const f32*e=E+(g*NZ+L->Z[out[i-1]])*NA;for(int a=0;a<NA;a++)fa[a]=expf(beta*e[a]);}",
                  "if(st==0&&i>0){const f32*e=E+(g*NZ+L->Z[out[i-1]])*NA;const f32*ff=FF+(g*NA+L->A[out[i-1]])*NA;for(int a=0;a<NA;a++)fa[a]=expf(beta*e[a]+gam*ff[a]);}")
assert SRC.count("gam*ff") == 1 and SRC.count("const f32*FF") == 1
(OUT / "ff.c").write_text(SRC)
subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-w", "-o", str(OUT / "ff.so"), str(OUT / "ff.c"), "-lm"], check=True)
LIB = ctypes.CDLL(str(OUT / "ff.so"))
LOW = np.r_[CL.LOW, 0.0]; HIGH = np.r_[CL.HIGH, 2.5]


class FFCorpus(CL.Corpus):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        f, t, A, Z = self.f, self.ids, self.a["A"], self.a["Z"]
        NS, NA, NZ = self.E.shape[0], len(self.uA), len(self.uZ)
        i = np.arange(len(t) - 1); i = i[(f["seg"][i] == f["seg"][i + 1]) & (f["clean"][i] == 1) & (f["half"][i] == 0)]
        FF = np.zeros((NS, NA, NA), np.float32)
        for s in range(NS):
            j = i[f["str"][i] == s]; ap, z, an = A[t[j]], Z[t[j]], A[t[j + 1]]
            T = np.zeros((NA, NA)); np.add.at(T, (ap, an), 1)
            PZ = np.zeros((NZ, NA)); np.add.at(PZ, (z, an), 1); PZ = PZ / np.maximum(PZ.sum(1, keepdims=True), 1)
            Az = np.zeros((NA, NZ)); np.add.at(Az, (ap, z), 1)
            FF[s] = np.log((T + 1) / (Az @ PZ + 1))
        self.FF = np.ascontiguousarray(FF)

    def generate(self, theta, cell, rate, seed, source=None):
        out, car = np.empty(self.N, np.int32), np.zeros(self.N, np.int32)
        rng = np.random.default_rng(seed)
        kind, scope = (cell[0], cell[1]) if cell else (None, "h")
        if kind:
            sym, S = CL.symbols(source or CL.SOURCES[rng.integers(len(CL.SOURCES))], kind)
            need = int(self.N * rate) + 200; k = rng.integers(0, max(1, len(sym) - need)); sym = np.ascontiguousarray(sym[k:k + need])
        else:
            sym, S = np.zeros(1, np.int32), 1
        th = np.ascontiguousarray(theta, np.float64); p = lambda x: ctypes.c_void_p(x.ctypes.data)
        LIB.generate(ctypes.c_uint64(int(rng.integers(1 << 62))), ctypes.byref(self.L), ctypes.byref(self.F), p(self.pe), p(self.pt), p(self.E), p(self.LS), p(self.LE), p(self.FF),
                     p(th), CL.CODE.get(kind, 0), int(scope == "s"), ctypes.c_double(rate), p(sym), len(sym), S, p(out), p(car))
        return out, car


def feats(U):
    U = np.atleast_2d(U); d = U.shape[1]
    return np.stack([np.ones(len(U))] + [U[:, i] for i in range(d)] + [U[:, i] * U[:, j] for i in range(d) for j in range(i, d)] + [U[:, i] ** 3 for i in range(d)], 1)


class Sur:
    def __init__(self, u, x, lam=1e-4):
        F = feats(u); self.W = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ x); R = np.zeros_like(x)
        for k in range(5):
            te = np.arange(len(u)) % 5 == k
            Wk = np.linalg.solve(F[~te].T @ F[~te] + lam * np.eye(F.shape[1]), F[~te].T @ x[~te]); R[te] = x[te] - F[te] @ Wk
        self.P = [np.linalg.inv(np.cov(R[:, h * 15:(h + 1) * 15].T) + 1e-9 * np.eye(15)) for h in (0, 1)]; self.sd = R.std(0)
        self.grid = np.random.default_rng(9).random((5000, u.shape[1])); self.Fg = feats(self.grid)

    def D(self, U, o, h):
        r = o - feats(U) @ self.W[:, h * 15:(h + 1) * 15]; return np.einsum("ij,jk,ik->i", r, self.P[h], r)

    def score(self, x):
        o = x[:15]; r = o - self.Fg @ self.W[:, :15]; d = np.einsum("ij,jk,ik->i", r, self.P[0], r); best = (None, np.inf)
        for s in self.grid[np.argsort(d)[:3]]:
            m = minimize(lambda u: self.D(u, o, 0)[0], s, bounds=[(0, 1)] * len(s), method="L-BFGS-B")
            if m.fun < best[1]: best = (m.x, float(m.fun))
        return best[0], best[1], float(self.D(best[0], x[15:], 1)[0])


if __name__ == "__main__":
    C = FFCorpus(segments("ZL"), "B", fit=0)
    o = np.r_[C.stats(C.ids, 0, 1), C.stats(C.ids, 1, 2)]
    cells = [("none", None, 0.0, True), ("none_g0", None, 0.0, False), ("Lh@1.0", ("L", "h"), 1.0, True), ("Lh@1.0_g0", ("L", "h"), 1.0, False),
             ("Lh@0.5", ("L", "h"), 0.5, True), ("Ls@0.5", ("L", "s"), 0.5, True), ("Mh@0.5", ("M", "h"), 0.5, True), ("Wh@0.5", ("W", "h"), 0.5, True)]
    only = sys.argv[1:]
    res = {}
    for name, cell, rate, free in cells:
        if only and name not in only: continue
        hi = HIGH.copy() if free else np.r_[CL.HIGH, 0.0]
        th = lambda u: LOW + np.asarray(u) * (hi - LOW)
        rng = np.random.default_rng(abs(hash(name)) % 2**32)
        U = rng.random((240, 8)); X = np.array([C.simulate(th(u), cell, rate, int(rng.integers(1 << 40))) for u in U])
        S = Sur(U, X); u, dfit, dtest = S.score(o)
        B = np.array([S.score(C.simulate(th(u), cell, rate, int(rng.integers(1 << 40))))[1:] for _ in range(20)])
        mu = feats(u) @ S.W; z = dict(zip(CL.NAMES, ((o[15:] - mu[0, 15:]) / S.sd[15:]).round(1).tolist()))
        res[name] = dict(D_fit=round(dfit, 1), p_fit=float(np.mean(B[:, 0] >= dfit)), D_test=round(dtest, 1), p_test=float(np.mean(B[:, 1] >= dtest)),
                         boot_med=round(float(np.median(B[:, 1])), 1), theta=th(u).round(3).tolist(), z_big={k: v for k, v in z.items() if abs(v) >= 2.5})
        print(name, res[name], flush=True)
    (OUT / f"contest_ff{'_' + '_'.join(only) if only else ''}.json").write_text(json.dumps(res))
