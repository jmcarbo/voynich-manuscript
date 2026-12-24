"""Three follow-ups to r3_frontier_sweep, declared after its run (so exploratory in that sense), rules unchanged.

1 NULLS AT READABLE FOLDS. The sweep showed nulls (q = 0.3) let 8x4 pass. Nulls dilute plaintext dependence but a
  key-holding reader reads each message token as well as without them, so readability stays that of the fold
  while the rate falls. Sweep q in {0.5, 0.7, 0.85} at 8x4, 8x8, 16x8, single key, the sweep's chosen glyph
  assignment, all four plaintexts, same fitting, same held-out bands and judge.
2 HYBRID TRADE-OFF. In the sweep the hybrid (middle carries the index) failed exact pairs (PAIR 3-6 against 1.26).
  A writer can spell a brand-new word for the index with probability rho, which lowers repeated pairs but raises
  hapaxes. rho in {0.25, 0.5, 0.75, 1.0} at 4x2, 4x4, 8x2 (Latin, Italian): does any rho pass PAIR and HAP together?
3 FREE CHOICE LEFT. Held-out cross-entropy (bits per token, trained on the tuning half per hand block):
  (a) edges under the fitted habit field (exact, forward algorithm), against the edge unigram;
  (b) whole tokens: glyph n-gram (orders 2-6, interpolated Witten-Bell) over each line with word spaces.
  Cross-entropy bounds the entropy rate from above, so (b) bounds any message rate, whatever the cipher; (a) bounds
  what edges can carry while obeying the edge habits.
PREDICTIONS: 16x8 needs q >= 0.7 to pass and then carries < 2 bits per token; the hybrid has no rho passing both
PAIR and HAP; (a) is about 3-4 bits per token, (b) about 8-10.
Run: python -m investigation.r3_frontier_extra
"""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation import r3_frontier_lib as X
from investigation.common import natural_text, save
from investigation.r3_frontier_sweep import KEYS, LANGS, SCR, evaluate, hybrid_index, judge, setup


def field_xent(fr, fields, xs, rows):
    """Bits per token of the observed edges under the habit field (positional unaries, line-wise normalised)."""
    t = fr.t
    tot, ntok = 0.0, 0
    for b in X.BLOCKS:
        r = np.nonzero(rows & (t.block == b))[0]
        f = fields[b]
        Psi, Un = f.psi(np.asarray(xs[b], float)), f.unary(np.asarray(xs[b], float))
        n, pos = t.n[r], fr.pos[r]
        s = t.F[r] * X.NL1 + t.L[r]
        phi = Un[pos]
        a = phi[:, 0]
        z = a.sum(1)
        logZ = np.log(z)
        a = a / z[:, None]
        e = np.log(phi[np.arange(len(r)), 0, s[:, 0]])
        for j in range(1, t.shape[1]):
            act = n > j
            if not act.any():
                break
            na = (a[act] @ Psi) * phi[act, j]
            z = na.sum(1)
            logZ[act] += np.log(z)
            a[act] = na / z[:, None]
            e[act] += np.log(Psi[s[act, j - 1], s[act, j]] * phi[act, j, s[act, j]])
        tot += float((logZ - e).sum()) / math.log(2)
        ntok += int(n.sum())
    return tot / ntok


def unigram_xent(fr, tune, held):
    t, tot, n = fr.t, 0.0, 0
    for b in X.BLOCKS:
        a = ((tune & (t.block == b))[:, None] & t.mask)
        h = ((held & (t.block == b))[:, None] & t.mask)
        c = np.bincount((t.F * X.NL1 + t.L)[a], minlength=X.S) + 0.5
        p = c / c.sum()
        tot -= np.log2(p[(t.F * X.NL1 + t.L)[h]]).sum()
        n += int(h.sum())
    return tot / n


def glyph_xent(fr, tune, held, orders=(2, 3, 4, 5, 6)):
    """Witten-Bell interpolated glyph n-gram over lines ('#' line start, ' ' word space, '$' line end)."""
    t = fr.t
    out = {}
    for N in orders:
        tot, ntok = 0.0, 0
        for b in X.BLOCKS:
            def lines(rows):
                return [["#"] * (N - 1) + [g for i, w in enumerate(x.words) for g in ((" ",) if i else ()) + lib.glyphs(w)] + ["$"]
                        for x, ok in zip(t.lines, rows & (t.block == b)) if ok]
            c = [defaultdict(Counter) for _ in range(N)]
            V = set()
            for s in lines(tune):
                V |= set(s)
                for i in range(N - 1, len(s)):
                    for k in range(N):
                        c[k][tuple(s[i - k:i])][s[i]] += 1
            V = len(V) + 1
            for s in lines(held):
                for i in range(N - 1, len(s)):
                    p = 1 / V
                    for k in range(N):
                        h = c[k].get(tuple(s[i - k:i]))
                        if h:
                            T, n = len(h), sum(h.values())
                            p = (h[s[i]] + T * p) / (n + T)
                    tot -= math.log2(p)
            ntok += int(t.n[held & (t.block == b)].sum())
        out[N] = round(tot / ntok, 3)
    return out


if __name__ == "__main__":
    fr, fields, lex, tune, held = setup()
    base = json.loads((SCR / "sweep_base.json").read_text())
    ms, bd = base["ms_held"], base["bands"]
    rng = np.random.default_rng(55)
    res = {"nulls": {}, "hybrid_rho": {}, "bits": {}}
    # 3 free choice
    res["bits"]["edge_field_xent"] = round(field_xent(fr, fields, base["ctrl_xs"], held), 3)
    res["bits"]["edge_unigram_xent"] = round(unigram_xent(fr, tune, held), 3)
    res["bits"]["token_glyph_ngram_xent"] = glyph_xent(fr, tune, held)
    print("bits", res["bits"], flush=True)
    # 1 nulls
    for lang in LANGS:
        P = X.Plain(fr, natural_text(lang))
        sw = json.loads((SCR / f"sweep_{lang}.json").read_text())
        z = dict(np.load(SCR / f"codes_{lang}.npz"))
        for kF, kL in ((8, 4), (8, 8), (16, 8)):
            assign = sw[f"{kF}x{kL}:single"]["assign"]
            gF, gL = X.glyph_classes(fr, kF, "F", assign, tune), X.glyph_classes(fr, kL, "L", assign, tune)
            for q in (0.5, 0.7, 0.85):
                c, rate = P.classes(kF, kL, q, False, False, 1)
                xs, resid = X.fit_strength(fr, fields, tune, rng, c, gF, gL)
                s, _, _ = evaluate(fr, fields, lex, xs, held, 7, c, gF, gL)
                key = f"{kF}x{kL}:nulls{q}"
                j = judge(s, ms, bd)
                res["nulls"][f"{lang}|{key}"] = {"rate_bits": round(rate, 2), "assign": assign, "tune_resid": round(resid, 3), "held": s, "judge": j}
                Ff, Lf = X.generate(fr, fields, xs, np.ones(len(fr.t.n), bool), np.random.default_rng(21), c, gF, gL)
                z[key.replace(":", "_")] = np.stack([Ff, Lf]).astype(np.int8)
                print(f"{lang[:8]:8s} {key:14s} rate {rate:4.2f} misfit {j['misfit']:.2f} fails {j['fails']} strict {j['strict_fails']}", flush=True)
        np.savez_compressed(SCR / f"codes_{lang}.npz", **z)
    # 2 hybrid trade-off
    for lang in ("la_pliny", "it_dante"):
        P = X.Plain(fr, natural_text(lang))
        sw = json.loads((SCR / f"sweep_{lang}.json").read_text())
        for kF, kL in ((4, 2), (4, 4), (8, 2)):
            row = sw[f"{kF}x{kL}:single"]
            c, _ = P.classes(kF, kL, 0, False, False, 1)
            gF, gL = X.glyph_classes(fr, kF, "F", row["assign"], tune), X.glyph_classes(fr, kL, "L", row["assign"], tune)
            xs = {b: np.array(v) for b, v in row["xs"].items()}
            g = np.random.default_rng(7)
            F, L = X.generate(fr, fields, xs, held, g, c, gF, gL)
            G, idx = hybrid_index(fr, c, P.nlet, kF, kL)
            for rho in (0.25, 0.5, 0.75, 1.0):
                Wd, coin = X.realise(fr, lex, F, L, held, g, idx=idx, G=G, rho=rho)
                w = X.word_stats(fr, Wd, F, L, held, g)
                s = dict(row["held"], **w)
                j = judge(s, ms, bd)
                res["hybrid_rho"][f"{lang}|{kF}x{kL}|{rho}"] = {"PAIR": round(w["PAIR"], 3), "HAP": round(w["HAP"], 3), "TTR": round(w["TTR"], 3),
                                                              "coined": round(coin, 3), "fails": j["fails"], "misfit": j["misfit"]}
                print(lang[:8], f"{kF}x{kL}", rho, res["hybrid_rho"][f"{lang}|{kF}x{kL}|{rho}"], flush=True)
    (SCR / "extra.json").write_text(json.dumps(res, indent=1))
