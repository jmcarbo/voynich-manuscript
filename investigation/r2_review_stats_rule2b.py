"""Follow-ups to r2_review_stats_rule2. recover: at the manuscript-fitted point of the EXTENDED family, does the held-out contest
still find a message at 0.5 / 1.0?  spread (REV_FRAME=A or B): is the between-sheet spread of the statistics still outside the
extended no-message generator, and does it rest on one sheet?"""
import sys, numpy as np
mode = sys.argv[1]; sys.argv = sys.argv[:1] + ["lib"]
from investigation import r2_review_stats_rule2 as X
from investigation.r2_contest_split import spread
C, RN = X.C, X.RN; o = np.r_[C.stats(C.ids, 0, 1), C.stats(C.ids, 1, 2)]; rng = np.random.default_rng(8)
if mode == "recover":
    S = {j: X.Sur(j) for j in X.WANT}; U = {j: S[j].fit(o[:15])[0] for j in X.WANT}; src = RN.UNSEEN
    fams = [c for c in RN.FAMS if c[0] in "LNM"]; est = {}
    for j in [0] + [j for j in X.WANT if RN.CELLS[j][0] in fams and RN.CELLS[j][1] >= .5]:
        n = 24 if j == 0 else 10; E = []
        for k in range(n):
            x = X.sim(U[j], *RN.CELLS[j], int(rng.integers(1 << 40)), src[k % 3])
            fs = fams if j == 0 else [RN.CELLS[j][0]]; row = {}
            for f in fs:
                c = [0] + [i for i in X.WANT if RN.CELLS[i][0] == f]; row[f] = RN.CELLS[c[int(np.argmin([S[i].score(x)[2] for i in c]))]][1]
            E.append(row)
        est[j] = E
    for f in fams:
        p0 = np.mean([e[f] >= .5 for e in est[0]]); print("".join(f), "false alarm est>=0.5:", round(float(p0), 2), {RN.CELLS[j][1]: "J " + str(round(float(np.mean([e[f] >= .5 for e in est[j]]) - p0), 2)) for j in est if RN.CELLS[j][0] == f}, flush=True)
else:
    import os
    p = X.D / f"r2_{RN.FIT}_0.npz"
    if not p.exists():
        r = np.random.default_rng(7000); V = r.random((320, 9)); np.savez(p, u=V, x=np.array([X.sim(u, None, 0., int(r.integers(1 << 40))) for u in V]))
    S = X.Sur(0); u, df, dt = S.score(o); B = np.array([S.score(X.sim(u, None, 0., int(rng.integers(1 << 40))))[1:] for _ in range(200)])
    print(X.FRAME, f"extended no-message: D_fit {df:.1f} p {(B[:,0]>=df).mean():.3f} D_test {dt:.1f} p {(B[:,1]>=dt).mean():.3f}", (X.LOW + u * (X.HIGH - X.LOW)).round(2).tolist())
    ms = spread(C, C.ids, rng, 60).std(0); th = X.LOW + u * (X.HIGH - X.LOW); G = []
    import ctypes
    for s in range(16):
        X.LB._lib.setx(ctypes.c_void_p(X.E2.ctypes.data), ctypes.c_void_p(X.E3.ctypes.data), ctypes.c_double(th[7]), ctypes.c_double(th[8]))
        G.append(spread(C, C.generate(th[:7], None, 0., 500 + s)[0], rng, 30).std(0))
    G = np.array(G)
    for k in ("R2", "ttr", "sheet", "phiM", "ledge", "chain"):
        i = X.LB.NAMES.index(k); print("  spread", k, "ms", ms[i].round(3), "gen mean/min/max", G[:, i].mean().round(3), G[:, i].min().round(3), G[:, i].max().round(3), "share gen>=ms", (G[:, i] >= ms[i]).mean())
    if X.FRAME == "A":  # which sheets carry R2? words used twice, both on one page
        from collections import Counter
        t, f = C.ids, C.f; c = Counter(t); by = Counter(); tot = 0
        for h in (0, 1):
            m = f["half"] == h; cc = Counter(t[m]); pg = {}
            for w, p, s in zip(t[m], f["page"][m], f["sheet"][m]):
                if cc[w] == 2: pg.setdefault(w, []).append((p, s))
            same = [v[0][1] for v in pg.values() if v[0][0] == v[1][0]]; print("  half", h, "twice-used words", len(pg), "on one page", len(same), "by sheet", sorted(Counter(map(int, same)).items(), key=lambda x: -x[1]))
