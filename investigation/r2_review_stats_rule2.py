"""Reviewer check: is the exclusion of dense messages in Currier B a property of messages, or of a rule missing from the
contest's family? The family can make first-to-first / last-to-last dependence ('chain') only by copying nearby words, and
gives no cell a free line-edge strength. r2_transfer_shq shows a second word-edge rule (sh- then q-) exists. Here EVERY cell
gets the same two extra parameters:
  gam  strength (0-2) of a first->next first and last->next last glyph table, learned on the FIT half beyond the touching rule
  lam  exponent (0.5-3) on the author's line-start / line-end tables
Everything else (tables, statistics, surrogate, search, halves) is the author's. 9 parameters, 320 draws per cell.
PREDICTION before running: if the exclusion is about messages, dense cells stay far worse than no message and p stays ~0;
if it is about the missing rule, D_test of letter / letter-pair / middle cells at 0.5 drops to the no-message level.
Usage: table j-j | score [boot]   (CONTEST_FIT=1 swaps halves)"""
import ctypes, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from investigation import r2_contest_lib as LB, r2_contest_run as RN

FRAME = os.environ.get("REV_FRAME", "B"); D = Path(os.environ["VOYNICH_CONTROLS"]).parent / ("rev_stats" if FRAME == "B" else "rev_statsA"); D.mkdir(exist_ok=True)
src = LB.SRC
def sub(a, b):
    global src
    assert src.count(a) == 1, (a, src.count(a)); src = src.replace(a, b)
sub("#define NT (1<<20)", "#define NT (1<<20)\nstatic const f32*E2=0,*E3=0;static double GA=0,LA=1;void setx(const f32*a,const f32*b,double g,double l){E2=a;E3=b;GA=g;LA=l;}")
sub("for(int a=0;a<NA;a++)fa[a]=expf(beta*e[a]);}", "const f32*e2=E2+(g*NA+L->A[out[i-1]])*NA;for(int a=0;a<NA;a++)fa[a]=expf(beta*e[a]+GA*e2[a]);}")
sub("for(int a=0;a<NA;a++)fa[a]=e[a];}", "for(int a=0;a<NA;a++)fa[a]=st?powf(e[a],LA):e[a];}")
sub("for(int z=0;z<NZ;z++){fz[z]=e[z];if(fz[z]>mz)mz=fz[z];}}", "const f32*e3=(st==0&&i>0)?E3+(g*NZ+L->Z[out[i-1]])*NZ:0;for(int z=0;z<NZ;z++){fz[z]=(en?powf(e[z],LA):e[z])*(e3?expf(GA*e3[z]):1);if(fz[z]>mz)mz=fz[z];}}")
c, so = D / "rule2.c", D / "rule2.so"
if not so.exists() or c.read_text() != src:
    c.write_text(src); subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-w", "-o", str(so), str(c), "-lm"], check=True)
LB._lib = ctypes.CDLL(str(so))
C = RN.corpus(FRAME); f, t = C.f, C.ids; A, Z = C.a["A"], C.a["Z"]; NA, NZ, NS = len(C.uA), len(C.uZ), C.pe.shape[0]
i = np.arange(len(t) - 1); i = i[(f["seg"][i] == f["seg"][i + 1]) & (f["clean"][i] == 1) & (f["half"][i] == 0)]
def second(x, y, z, nx, ny, nz):  # log lift of (x,y) beyond the rule z->y (or y|z)
    T = np.zeros((nz, ny)); np.add.at(T, (z, y), 1); P = T / np.maximum(T.sum(1, keepdims=True), 1); X = np.zeros((nx, nz)); np.add.at(X, (x, z), 1)
    O = np.zeros((nx, ny)); np.add.at(O, (x, y), 1); return np.log((O + 3) / (X @ P + 3))
E2, E3 = np.zeros((NS, NA, NA), np.float32), np.zeros((NS, NZ, NZ), np.float32)
for s in range(NS):
    k = i[f["str"][i] == s]; a, z, a2, z2 = A[t[k]], Z[t[k]], A[t[k + 1]], Z[t[k + 1]]
    E2[s] = second(a, a2, z, NA, NA, NZ); E3[s] = second(z, z2, a2, NZ, NZ, NA)
E2, E3 = np.ascontiguousarray(E2), np.ascontiguousarray(E3)
LOW, HIGH = np.r_[LB.LOW, 0, .5], np.r_[LB.HIGH, 2, 3]
def sim(u, cell, rate, seed, source=None):
    th = LOW + np.asarray(u) * (HIGH - LOW)
    LB._lib.setx(ctypes.c_void_p(E2.ctypes.data), ctypes.c_void_p(E3.ctypes.data), ctypes.c_double(th[7]), ctypes.c_double(th[8]))
    return C.simulate(th[:7], cell, rate, seed, source)
class Sur(RN.Sur):
    def __init__(self, j, lam=1e-4):
        z = np.load(D / f"r2_{RN.FIT}_{j}.npz"); u, x = z["u"], z["x"]; F = RN.feats(u); I = lam * np.eye(F.shape[1]); self.W = np.linalg.solve(F.T @ F + I, F.T @ x); R = np.zeros_like(x)
        for k in range(5):
            te = np.arange(len(u)) % 5 == k; R[te] = x[te] - F[te] @ np.linalg.solve(F[~te].T @ F[~te] + I, F[~te].T @ x[~te])
        self.P = [np.linalg.inv(np.cov(R[:, h * 15:(h + 1) * 15].T) + 1e-9 * np.eye(15)) for h in (0, 1)]; self.sd = R.std(0)
        self.grid = np.random.default_rng(9).random((8000, 9)); self.Fg = RN.feats(self.grid)
    def fit(self, o):
        from scipy.optimize import minimize
        r = o - self.Fg @ self.W[:, :15]; d = np.einsum("ij,jk,ik->i", r, self.P[0], r); best = (None, np.inf)
        for s in self.grid[np.argsort(d)[:3]]:
            m = minimize(lambda u: self.D(u, o, 0)[0], s, bounds=[(0, 1)] * 9, method="L-BFGS-B")
            if m.fun < best[1]: best = (m.x, float(m.fun))
        return best
name = lambda j: "none" if RN.CELLS[j][0] is None else "".join(RN.CELLS[j][0]) + f"@{RN.CELLS[j][1]}"
WANT = [j for j in range(41) if name(j) == "none" or (name(j)[0] in "LNM" and RN.CELLS[j][1] >= .25) or (name(j)[0] == "W" and RN.CELLS[j][1] == .5)]
if os.environ.get("REV_WANT"): WANT = [j for j in range(41) if name(j) in os.environ["REV_WANT"].split(",")]
if __name__ == "__main__":
    if sys.argv[1] == "table":
        for j in WANT:
            p = D / f"r2_{RN.FIT}_{j}.npz"
            if p.exists(): continue
            rng = np.random.default_rng(7000 + j); U = rng.random((320, 9)); X = np.array([sim(u, *RN.CELLS[j], int(rng.integers(1 << 40))) for u in U]); np.savez(p, u=U, x=X); print(j, name(j), flush=True)
    else:
        o = np.r_[C.stats(C.ids, 0, 1), C.stats(C.ids, 1, 2)]; rng = np.random.default_rng(3); n = int(sys.argv[2])
        for j in WANT:
            if not (D / f"r2_{RN.FIT}_{j}.npz").exists(): continue
            S = Sur(j); u, df, dt = S.score(o); B = np.array([S.score(sim(u, *RN.CELLS[j], int(rng.integers(1 << 40))))[1:] for _ in range(n)]); mu = (RN.feats(u) @ S.W)[0]
            print(RN.FIT, name(j), f"D_fit {df:.1f} p {(B[:,0]>=df).mean():.2f} | D_test {dt:.1f} p {(B[:,1]>=dt).mean():.2f} med {np.median(B[:,1]):.1f}", "gam,lam", (LOW + u * (HIGH - LOW))[7:].round(2), "par", (LOW + u * (HIGH - LOW))[:7].round(2).tolist(), {a: b for a, b in zip(LB.NAMES, ((o[15:] - mu[15:]) / S.sd[15:]).round(1)) if abs(b) >= 3}, flush=True)
