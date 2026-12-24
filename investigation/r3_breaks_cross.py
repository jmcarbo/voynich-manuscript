"""Does Rule 2 (an sh- word is followed by a q- word more often than other words are) cross line breaks, drawing
gaps and paragraph breaks?

SEEN BEFORE WRITING: round 2's rough look (r2_review_adj_shq_break: B 1.59 for sh>q against 1.58 for q>sh over 46
pairs, A1 0.6) and, from this file's own library, the MARGINS only: 114 sh- words end a line that has a successor in
its paragraph and 474 words after a break start with q-; at gaps 35 sh- words and 24 q- words; at paragraph breaks 36
and 21. Crossed counts at gaps and paragraph breaks had not been seen by anyone.

ESTIMATORS (all condition on the last glyph of the earlier word, so Rule 1 cannot leak in)
  rest   sh- against every other class except q-, strata block x last glyph
  pair   sh- against ch-, strata block x last glyph (the minimal-pair version)
  tail   sh- against ch- with the SAME remainder of the word, strata block x remainder
  page   sh- against the rest, strata page x (last glyph y or not): removes pages rich in both classes
For each, the conditional (fixed margins) odds ratio with a profile interval, and
  LLR = log P(break counts | odds ratio as within lines) - log P(break counts | odds ratio 1), exact, given the margins.
Pooled: a multinomial model of the next word's first-glyph class, fitted within lines: block x line-end margin + G(last
glyph, next class) + R(class, next class). At a break or gap the margin is refitted and G and R enter with strengths
lamG, lamR: 1 = carried in full, 0 = restarted. lam2 is the same with only the sh>q cell of R.

CONTROLS (100 texts each, poured into the manuscript's own lines, segments and paragraphs)
  A real Latin text (Pliny) enciphered one letter per token; each letter owns many word shapes. The writer picks among a
  letter's shapes with weights = the manuscript's own frequencies for that block, page and place in line, times Rule 1 and
  the whole R table, tuned so that the within-line odds ratios come out as in the manuscript.
  a  straight  the choice looks at the previous word everywhere, line breaks and gaps included
  a2 masked    as a, but line-first words are overwritten, independently, at the smallest rate that turns the
               interior distribution of first glyphs into the line-first one
  b  lines     the choice restarts at each line, but not at gaps
  c  restart   restarts at each line and after each gap
  Each also without the letter constraint (no message): n-a, n-b, n-c.
DECISION RULE, per boundary kind, for the estimator that separates a from b best on the controls (chosen before the
manuscript's value is computed): CROSSES if LLR lies above the 97.5% point of the restarting controls and inside the central
95% of the straight ones; STOPS if it lies below the 2.5% point of the straight controls and inside the central 95% of the
restarting ones; otherwise UNDECIDED. The power is the share of control texts given the right verdict.
PREDICTION: stops at line breaks. Gaps and paragraph breaks: q- is so rare there that I expect too little power.
Note what the result can mean: a stop contradicts dependence that lives in the enciphered stream; it does not contradict a
message whose writer applies the habit within a line, because b and c carry the same message as a.
Run: python -m investigation.r3_breaks_cross power | look
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from investigation import r3_breaks_lib as B
from investigation.common import natural_text, save
from investigation.common import SCRATCH

SCR = SCRATCH / "r3_breaks"
C, LG = B.CLASSES, list("ynrlmos*")
BL = ["A1", "Ax", "B2", "B3", "Bx", "x"]
NC, NL = len(C), len(LG)
SH, CH, Q = C.index("sh"), C.index("ch"), C.index("q")
NT = 100


class Frame:
    """Every word slot in reading order with its place; class codes f, l (-1 where unreadable)."""

    def __init__(self, rs):
        slot, link, bl, pg, sh, f, l, w, pos = [], [], [], [], [], [], [], [], []
        pages = {}; sheets = {}
        prev = None
        for r in rs:
            n = sum(map(len, r.parts)); i = 0
            for s, p in enumerate(r.parts):
                for j, x in enumerate(p):
                    adj = prev is not None and prev[1] is r and True
                    if i == 0:
                        ok = prev is not None and prev[2] == r.page and prev[3] == r.index - 1 and "=" not in r.tag[0] + prev[5]
                        k = -1 if not ok else 3 if (prev[4] or r.start) else 2
                        sl = 1 if r.start else 0
                    elif j == 0 and s > 0:
                        k, sl = 1, 2
                    else:
                        k, sl = 0, 3
                    if i == n - 1 and i > 0:
                        sl = 4
                    slot.append(sl); link.append(k); bl.append(BL.index(r.block)); pos.append(i)
                    pg.append(pages.setdefault(r.page, len(pages))); sh.append(sheets.setdefault(r.sheet, len(sheets)))
                    f.append(C.index(B.cls(x)) if x else -1); l.append(LG.index(B.last(x)) if x else -1); w.append(x)
                    i += 1; prev = (0, r, r.page, r.index, r.end, r.tag[0])
        a = lambda z: np.array(z)
        self.slot, self.link, self.bl, self.pg, self.sh, self.f, self.l, self.pos = map(a, (slot, link, bl, pg, sh, f, l, pos))
        self.w, self.n, self.np = w, len(w), len(pages)


def counts(F, f, l, group=None):
    """N[kind, block, end, u, l, v] for one text's class codes."""
    ok = (F.link[1:] >= 0) & (f[1:] >= 0) & (f[:-1] >= 0)
    end = (F.slot[1:] == 4).astype(int)
    k = np.ravel_multi_index((F.link[1:][ok], F.bl[1:][ok], end[ok], f[:-1][ok], l[:-1][ok], f[1:][ok]), (4, 6, 2, NC, NL, NC))
    return np.bincount(k, minlength=4 * 6 * 2 * NC * NL * NC).reshape(4, 6, 2, NC, NL, NC).astype(float)


def two(N, kind, est, F=None, f=None, l=None):
    """List of 2x2 tables for an estimator; page strata need the raw codes."""
    if est == "page":
        ok = (F.link[1:] == kind) & (f[1:] >= 0) & (f[:-1] >= 0)
        u, v = f[:-1][ok], f[1:][ok]; s = F.pg[1:][ok] * 2 + (l[:-1][ok] == 0)
        keep = u != Q
        T = np.zeros((F.np * 2, 2, 2)); np.add.at(T, (s[keep], (u[keep] == SH).astype(int), (v[keep] == Q).astype(int)), 1)
        return T
    M = N[kind].sum(1)  # block, u, l, v
    one = M[:, SH]
    ref = M[:, CH] if est == "pair" else M[:, [i for i in range(NC) if i not in (SH, Q)]].sum(1)
    t = np.stack([ref, one], 2).reshape(-1, 2, NC)
    return np.stack([t.sum(2) - t[:, :, Q], t[:, :, Q]], 2)


asd = lambda T: {i: t for i, t in enumerate(T) if t.sum(1).min() > 0 and t.sum(0).min() > 0}


def llr(Tk, psi):
    a, b = B.logp(asd(Tk), [psi, 1.0])
    return float(a - b)


def ipf(N, rounds=60):
    """Within-line fit: next class ~ (block x end margin) + G[l,v] + R[u,v]. Returns G, R (log, centred) ."""
    n = N.sum(-1, keepdims=True); E = n / NC * np.ones(NC)
    G, R = np.zeros((NL, NC)), np.zeros((NC, NC))
    for _ in range(rounds):
        r = (N.sum((2, 3)) + .2) / (E.sum((2, 3)) + .2); E = E * r[:, :, None, None]
        g = (N.sum((0, 1, 2)) + 1) / (E.sum((0, 1, 2)) + 1); E = E * g[None, None, None]; G += np.log(g)
        h = (N.sum((0, 1, 3)) + 1) / (E.sum((0, 1, 3)) + 1); E = E * h[None, None, :, None]; R += np.log(h)
        E = E / np.maximum(E.sum(-1, keepdims=True), 1e-12) * n
    c = lambda X, w: X - (X * w[:, None]).sum(0) / w.sum()
    G = c(G, N.sum((0, 1, 2, 4))); R = c(R, N.sum((0, 1, 3, 4)))
    pv = N.sum((0, 1, 2, 3)); pv = pv / pv.sum()
    return G - (G @ pv)[:, None], R - (R @ pv)[:, None]


def lam(M, G, R, only=None):
    """Strengths of G and R at one boundary kind. M[block, u, l, v]. Returns lamG, lamR, se, by Newton (weak ridge)."""
    if only == "sh>q":
        R2 = np.zeros_like(R); R2[SH, Q] = R[SH, Q] - np.average(np.delete(R[:, Q], [SH, Q])); R = R2
    b, u, l = np.nonzero(M.sum(-1)); Y = M[b, u, l]; n = Y.sum(1)
    P = 6 * NC + 2; X = np.zeros((len(b), NC, P))
    for v in range(NC):
        X[np.arange(len(b)), v, b * NC + v] = 1
    X[:, :, -2] = G[l]; X[:, :, -1] = R[u]
    th = np.zeros(P); rid = np.full(P, .05); rid[-2:] = 1e-4
    for _ in range(12):
        e = X @ th; p = np.exp(e - e.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        g = np.einsum("iv,ivp->p", Y - n[:, None] * p, X) - rid * th
        mx = np.einsum("iv,ivp->ip", p, X)
        H = np.einsum("i,iv,ivp,ivq->pq", n, p, X, X, optimize=True) - np.einsum("i,ip,iq->pq", n, mx, mx, optimize=True) + np.diag(rid)
        d = np.linalg.solve(H, g); th += np.clip(d, -1, 1)
        if np.abs(d).max() < 1e-4:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return [float(th[-2]), float(th[-1]), float(se[-2]), float(se[-1])]


def analyse(F, f, l, kinds=(1, 2, 3)):
    N = counts(F, f, l); out = {}
    G, R = ipf(N[0])
    for est in ("rest", "pair", "page"):
        psi = B.cond(asd(two(N, 0, est, F, f, l)))[0]
        out[f"within {est}"] = psi
        for k in kinds:
            T = two(N, k, est, F, f, l); m = B.mh(asd(T))
            out[f"{B.KINDS[k]} {est}"] = [round(llr(T, psi), 3), round(float(m["obs"]), 1), round(float(m["exp"]), 2)]
    for k in kinds:
        M = N[k].sum(1)
        out[f"{B.KINDS[k]} lam"] = [round(x, 3) for x in lam(M, G, R)]
        out[f"{B.KINDS[k]} lam2"] = [round(x, 3) for x in lam(M, G, R, "sh>q")]
    return out


def letters(n, k):
    s = re.sub("[^a-z]", "", natural_text("la_pliny").lower().replace("j", "i").replace("v", "u"))
    ab = "".join(sorted(set(s))); a = np.array([ab.index(x) for x in s])
    off = np.linspace(0, len(a) - 1, k, endpoint=False).astype(int)
    return a, off, len(ab)


class Maker:
    """Samples NT texts at once. State = (f, l) of the previous word; the choice weights are described in the docstring."""

    def __init__(self, F, G, R, scale, seed=11):
        self.F, rng = F, np.random.default_rng(seed)
        ok = F.f >= 0; NS = NC * NL; s = np.where(ok, F.f * NL + F.l, 0)
        base = np.full((6, 5, NS), .02)
        glob = np.bincount(s[ok], minlength=NS) + .01
        for b in range(6):
            bb = np.bincount(s[ok & (F.bl == b)], minlength=NS) + 3 * glob / glob.sum()
            for q in range(5):
                k = ok & (F.bl == b) & (F.slot == q)
                base[b, q] = np.bincount(s[k], minlength=NS) + 10 * bb / bb.sum()
            base[b] /= base[b].sum(1, keepdims=True)
        pf = np.zeros((F.np, NC)); np.add.at(pf, (F.pg[ok], F.f[ok]), 1)
        bf = np.zeros((6, NC)); np.add.at(bf, (F.bl[ok], F.f[ok]), 1); bf = (bf + .1) / (bf + .1).sum(1, keepdims=True)
        pb = np.zeros(F.np, int); pb[F.pg] = F.bl
        self.tilt = ((pf + 50 * bf[pb]) / (pf.sum(1, keepdims=True) + 50)) / bf[pb]
        self.base = base; self.fs = np.arange(NS) // NL; self.ls = np.arange(NS) % NL
        rule = scale[0] * G[:, None, :] + scale[1] * R[None]  # l, u, v
        self.W = np.exp(rule)[:, :, self.fs].transpose(1, 0, 2).reshape(NS, NS)  # prev state, next state
        self.W = np.vstack([self.W, np.ones(NS)])
        a, off, na = letters(F.n, NT)
        self.a, self.off = a, off
        # each (f,l) shape is shared among letters: weight of letter x in shape s, Dirichlet, balanced to letter frequency
        fq = np.bincount(a, minlength=na) / len(a)
        own = rng.gamma(.25 * na * np.maximum(fq, 1e-4)[:, None], size=(na, NS)) + 1e-9
        gp = glob / glob.sum()
        for _ in range(300):
            own /= own.sum(0, keepdims=True); own *= (fq / np.maximum(own @ gp, 1e-12))[:, None]
        self.own = own

    def make(self, variant, message=True, seed=0):
        F, rng = self.F, np.random.default_rng(seed); K = np.arange(NT)
        out = np.zeros((F.n, NT), int); st = np.full(NT, NC * NL); none = NC * NL
        U = rng.random((F.n, NT)); key = {}
        for t in range(F.n):
            k = F.link[t]
            cut = k in (-1, 3) if variant in ("a", "a2") else k in (-1, 2, 3) if variant == "b" else k != 0
            if variant in ("a", "a2") and k == 3:
                cut = False
            prev = np.full(NT, none) if cut else st
            z = (F.pg[t], F.slot[t])
            if z not in key:
                key[z] = self.base[F.bl[t], F.slot[t]] * self.tilt[F.pg[t]][self.fs]
            p = key[z] * self.W[prev]
            if message:
                p = p * self.own[self.a[(self.off + t) % len(self.a)]]
            c = np.cumsum(p, 1); st = (c < U[t][:, None] * c[:, -1:]).sum(1)
            out[t] = st
        if variant == "a2":
            out = self.mask(out, rng)
        f, l = out // NL, out % NL
        bad = F.f < 0
        f[bad] = -1; l[bad] = -1
        return f.T, l.T

    def mask(self, out, rng):
        """Interior-like line-first words, then the least overwriting that restores the line-first distribution."""
        F = self.F
        for b in range(6):
            t = np.nonzero((F.slot == 0) & (F.bl == b))[0]
            if len(t) < 20:
                continue
            p, q = self.base[b, 3], self.base[b, 0]
            hit = rng.random((len(t), NT)) < np.maximum(p - q, 0)[out[t]] / np.maximum(p[out[t]], 1e-12)
            new = rng.choice(len(q), size=hit.shape, p=np.maximum(q - p, 0) / np.maximum(q - p, 0).sum())
            out[t] = np.where(hit, new, out[t])
        return out


class MaskMaker(Maker):
    def make(self, variant, message=True, seed=0):
        if variant == "a2":
            keep = self.base.copy(); self.base[:, 0] = self.base[:, 3]
            f = Maker.make(self, "a", message, seed); self.base = keep
            out = np.where(f[0] >= 0, f[0] * NL + f[1], 0).T
            out = self.mask(out, np.random.default_rng(seed + 1)); a, l = out // NL, out % NL
            bad = self.F.f < 0; a[bad] = -1; l[bad] = -1
            return a.T, l.T
        return Maker.make(self, variant, message, seed)


def tune(F, G, R, message, target):
    """Rule strengths (Rule 1, first-to-first table) so that a typical control has the manuscript's within-line sizes."""
    sc = np.array([1.3, 1.3] if message else [1., 1.])
    for it in range(5):
        f, l = MaskMaker(F, G, R, sc).make("b", message, 100 + it)
        N = np.mean([counts(F, f[i], l[i])[0] for i in range(12)], 0) * 1.0
        g, r = ipf(N); got = np.array([np.sum(g * G) / np.sum(G * G), (r[SH, Q] - r[CH, Q]) / (R[SH, Q] - R[CH, Q])])
        sc = sc / np.clip(got, .5, 1.6)
    return sc


def main(mode):
    res = {}
    for ed in ("ZL", "IT") if mode == "look" else ("ZL",):
        F = Frame(B.rows(ed)); N = counts(F, F.f, F.l); G, R = ipf(N[0])
        if mode == "power":
            wi = {e: B.cond(asd(two(N, 0, e, F, F.f, F.l))) for e in ("rest", "pair", "page")}
            print("manuscript within lines", wi, "R[.,q]", {c: round(float(x), 2) for c, x in zip(C, R[:, Q])}, flush=True)
            res["within"] = wi
            for mes in (True, False):
                sc = tune(F, G, R, mes, wi); mk = MaskMaker(F, G, R, sc); print("message", mes, "scales", sc.round(2), flush=True)
                for v in ("a", "a2", "b", "c"):
                    if v == "a2" and not mes: continue
                    f, l = mk.make(v, mes, 7)
                    rr = [analyse(F, f[i], l[i]) for i in range(NT)]
                    res[("" if mes else "n-") + v] = rr
                    med = lambda k, j=None: round(float(np.median([x[k] if j is None else x[k][j] for x in rr])), 2)
                    print(f"  {v:3s}", "within", [med(f"within {e}") for e in ("rest", "pair", "page")], *[f"| {k}: LLR " + " ".join(f"{e} {med(k + ' ' + e, 0)}" for e in ("rest", "pair", "page")) + f" lam {med(k + ' lam', 0)} {med(k + ' lam', 1)} lam2 {med(k + ' lam2', 1)}" for k in ("gap", "break", "para")], flush=True)
            (SCR / "power.json").write_text(json.dumps(res))
        else:
            res[ed] = analyse(F, F.f, F.l); print(ed, json.dumps(res[ed], indent=1), flush=True)
    if mode == "look":
        (SCR / "look.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1])
