"""Two-sided edge frontier: can a message-carrying edge cipher, written by a scribe who obeys every measured edge
habit inside the freedom the cipher leaves, reproduce the manuscript on HELD-OUT sheets?

Machinery: r3_frontier_lib (habit field fitted on the tuning half; cipher writer = same field restricted to
cipher classes, strengths refitted per construction on the tuning half; words drawn from the tuning lexicon).
Constructions (letter pairs of a plaintext in reading order -> first-glyph class, last-glyph class):
  folds 4x2, 4x4, 8x2, 8x4, 8x8, 16x8 (16x8 = unfolded reference); glyph-to-class assignment 'rank' or 'spread'
  (line-edge glyphs dealt into every class: homophones arranged for the habits), the better one on the TUNING
  half is kept; then variants of that one: nulls q=0.3, keys re-drawn per folded sheet, page transposition.
  Extra: 4x2 and 8x4 with the first-to-first habit removed (gamma=0), to see which habit the cipher needs.
  HYBRID: every single-key construction is also realised with the word middle carrying the letter's index in its
  class (edges identical, so only the word statistics change; readable 100% by construction).
  Control without message: the habit field alone, same fitting, 6 seeds -> bands.
Plaintexts: Latin (Pliny), Italian (Dante), German (herbal), English (Culpeper).

STATISTICS on the held-out half (all two-sided): T touching information (Rule 1), F1 first-to-first, L1
last-to-last (page-excess, r2_edge_frontier.stats); S2 = Rule 2 log ratio sh->q against ch->q, S2rev the reverse
(q->sh against q->ch) which must stay near the manuscript's (about 0); ST = I(first glyph; line start), EN =
I(last glyph; line end); PAIR exact adjacent-word-pair coincidences over edge-fixed within-page permutation; HAP
share of hapax tokens. Reported only: F1s, O1, TTR, IT values. Higher orders: r3_frontier_ngram.
BAND for statistic k, set on the control before any cipher is scored: |ctrl_k - ms_k| + 3 sqrt2 max(sd_k, floor_k),
sd_k over 6 control seeds, floor_k = 5% of |ms_k| (0.05 for S2, S2rev). A construction PASSES if every decision
statistic is inside its band; misfit = max_k |s_k - ms_k| / band_k. A strict variant drops the |ctrl - ms| term.
PREDICTIONS (written before the run): the control passes strict on most statistics (calibration). 4x2 and 4x4
single-key ciphers pass all edge statistics only with the first-to-first habit; without it S2 and F1 fall short.
8x8 and 16x8 fail ST/EN (too few homophones per class to keep line habits) and F1/L1 (plaintext leaks).
Page transposition passes F1/L1 down to 8x4 but not ST/EN at 8x8. Hybrids fail HAP or PAIR at 4x2 and 4x4,
because the middle must carry 5-6 bits; perhaps pass at 8x4 and above where the edges already fail.
Tests counted: (constructions scored on held-out) x 9 statistics; reported in the output.
Run: python -m investigation.r3_frontier_sweep [lang ...] [quick]
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

from investigation import r3_frontier_lib as X
from investigation.common import natural_text, save
from investigation.common import SCRATCH

SCR = SCRATCH / "r3_frontier"
SCR.mkdir(parents=True, exist_ok=True)
FOLDS = [(4, 2), (4, 4), (8, 2), (8, 4), (8, 8), (16, 8)]
LANGS = ["la_pliny", "it_dante", "de_herbarium", "en_culpeper_herbal"]
KEYS = ["T", "F1", "L1", "S2", "S2rev", "ST", "EN", "PAIR", "HAP"]
SHOW = KEYS + ["F1s", "O1", "TTR"]
FLOOR = {"S2": 0.05, "S2rev": 0.05}


def setup():
    fr = X.Frame("ZL")
    tune, held = fr.half == 0, fr.half == 1
    cache = SCR / "fields.npz"
    if cache.exists():
        z = np.load(cache)
        fields = {b: X.Field([z[f"{b}_{i}"] for i in range(6)]) for b in X.BLOCKS}
    else:
        fields = X.fit_fields(fr, tune, np.random.default_rng(11))
        np.savez(cache, **{f"{b}_{i}": tab for b, f in fields.items()
                           for i, tab in enumerate([f.A, f.B, f.C, f.U, f.Us, f.Ue])})
    return fr, fields, X.lexicon(fr, tune), tune, held


def evaluate(fr, fields, lex, xs, rows, seed, cls=None, gF=None, gL=None, hyb=None):
    rng = np.random.default_rng(seed)
    F, L = X.generate(fr, fields, xs, rows, rng, cls, gF, gL)
    Wd, coin = X.realise(fr, lex, F, L, rows, rng)
    s = X.all_stats(fr, F, L, rows, rng, Wd)
    s["coined"] = coin
    if hyb is not None:
        Wh, ch = X.realise(fr, lex, F, L, rows, rng, idx=hyb[1], G=hyb[0])
        s.update({"hyb_" + k: v for k, v in X.word_stats(fr, Wh, F, L, rows, rng).items()})
        s["hyb_coined"] = ch
        Wh, ch = X.realise(fr, lex, F, L, rows, rng, idx=hyb[1], G=hyb[0], fresh=True)
        s.update({"hybf_" + k: v for k, v in X.word_stats(fr, Wh, F, L, rows, rng).items()})
    return {k: round(float(v), 4) for k, v in s.items()}, F, L


def bands(ms, ctrl):
    out = {}
    for k in KEYS:
        v = np.array([c[k] for c in ctrl])
        sd = max(v.std(ddof=1), 0.05 * abs(ms[k]), FLOOR.get(k, 0))
        out[k] = {"ctrl_mean": round(float(v.mean()), 4), "ctrl_sd": round(float(v.std(ddof=1)), 4),
                  "rel": round(float(abs(v.mean() - ms[k]) + 3 * math.sqrt(2) * sd), 4),
                  "strict": round(float(3 * math.sqrt(2) * sd), 4)}
    return out


def judge(s, ms, bd, prefix=""):
    z = {k: (s[prefix + k] if prefix + k in s else s[k]) for k in KEYS}
    rel = {k: round(abs(z[k] - ms[k]) / bd[k]["rel"], 2) for k in KEYS}
    fails = [k for k in KEYS if rel[k] > 1]
    strict = [k for k in KEYS if abs(z[k] - ms[k]) > bd[k]["strict"]]
    return {"misfit": max(rel.values()), "misfit_by_stat": rel, "fails": fails, "pass": not fails, "strict_fails": strict}


def hybrid_index(fr, cls, nlet, kF, kL):
    nIL = math.ceil(nlet / kL)
    G = math.ceil(nlet / kF) * nIL
    idx = np.zeros(fr.t.shape, int)
    g = np.where(cls[0] < 0, 0, cls[2] * nIL + cls[3])
    idx[fr.t.mask] = g
    return G, idx


if __name__ == "__main__":
    quick = "quick" in sys.argv
    langs = [a for a in sys.argv[1:] if a != "quick"] or LANGS
    t0 = time.time()
    fr, fields, lex, tune, held = setup()
    print(f"fields ready {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(5)
    out_path = SCR / "sweep_base.json"
    import json
    if out_path.exists():
        base = json.loads(out_path.read_text())
    else:
        ms = X.all_stats(fr, fr.t.F, fr.t.L, held, rng, fr.words)
        ms.update(X.rule2(fr.t.F, fr.t.L, fr, held, detail=True))
        ms_tune = X.all_stats(fr, fr.t.F, fr.t.L, tune, rng, fr.words)
        fi = X.Frame("IT")
        it = X.all_stats(fi, fi.t.F, fi.t.L, fi.half == 1, rng, fi.words)
        xs0, res0 = X.fit_strength(fr, fields, tune, rng)
        ctrl = [evaluate(fr, fields, lex, xs0, held, 100 + i)[0] for i in range(6)]
        xsB, _ = X.fit_strength(fr, fields, tune, rng, fix={1: 0.0})
        ctrl_noB = evaluate(fr, fields, lex, xsB, held, 99)[0]
        base = {"ms_held": ms, "ms_tune": ms_tune, "IT_held": it, "ctrl": ctrl, "ctrl_xs": {b: v.round(3).tolist() for b, v in xs0.items()},
                "ctrl_fit_resid": res0, "ctrl_noB": ctrl_noB}
        base["bands"] = bands(ms, ctrl)
        base["ctrl_judge"] = [judge(c, ms, base["bands"]) for c in ctrl]
        base["ctrl_noB_judge"] = judge(ctrl_noB, ms, base["bands"])
        base["IT_judge"] = judge(it, ms, base["bands"])
        out_path.write_text(json.dumps(base, indent=1))
    ms, bd = base["ms_held"], base["bands"]
    print("ZL held", {k: round(ms[k], 3) for k in SHOW}, "\nRule2 raw (reading order, obs/exp):", ms["raw_reading_order"])
    print("IT held", {k: round(base["IT_held"][k], 3) for k in SHOW})
    print("ctrl mean", {k: bd[k]["ctrl_mean"] for k in KEYS}, "\nctrl sd", {k: bd[k]["ctrl_sd"] for k in KEYS})
    print("bands rel", {k: bd[k]["rel"] for k in KEYS})
    print("ctrl judge", [(j["misfit"], j["fails"], j["strict_fails"]) for j in base["ctrl_judge"]])
    print("ctrl noB", base["ctrl_noB_judge"]["fails"], base["ctrl_noB_judge"]["misfit_by_stat"])
    folds = FOLDS[:2] if quick else FOLDS
    for lang in langs:
        P = X.Plain(fr, natural_text(lang))
        res, codes = {}, {}
        for kF, kL in folds:
            cls, rate = P.classes(kF, kL, 0, False, False, 1)
            best = None
            for assign in ("rank", "spread"):
                gF, gL = X.glyph_classes(fr, kF, "F", assign, tune), X.glyph_classes(fr, kL, "L", assign, tune)
                xs, resid = X.fit_strength(fr, fields, tune, rng, cls, gF, gL)
                if best is None or resid < best[0]:
                    best = (resid, assign, gF, gL, xs)
            resid, assign, gF, gL, xs = best
            variants = [("single", 0, False, False, None)]
            if not quick:
                variants += [("nulls0.3", 0.3, False, False, None), ("sheetkeys", 0, True, False, None), ("transposed", 0, False, True, None)]
                if (kF, kL) in ((4, 2), (8, 4)) and lang == "la_pliny":
                    variants += [("single_noB", 0, False, False, {1: 0.0})]
            for name, q, sh, tr, fix in variants:
                c, r8 = (cls, rate) if name == "single" else P.classes(kF, kL, q, sh, tr, 1)
                if name == "single":
                    xv = xs
                else:
                    xv, resid = X.fit_strength(fr, fields, tune, rng, c, gF, gL, fix=fix)
                hyb = hybrid_index(fr, c, P.nlet, kF, kL) if name == "single" else None
                s, _, _ = evaluate(fr, fields, lex, xv, held, 7, c, gF, gL, hyb)
                key = f"{kF}x{kL}:{name}"
                row = {"rate_bits": round(r8, 2), "assign": assign, "tune_resid": round(resid, 3), "held": s,
                       "xs": {b: v.round(2).tolist() for b, v in xv.items()}, "judge": judge(s, ms, bd)}
                if hyb is not None:
                    row["hybrid_judge"] = judge(s, ms, bd, "hyb_")
                    row["hybrid_fresh_judge"] = judge(s, ms, bd, "hybf_")
                    row["hybrid_middle_bits"] = round(math.log2(hyb[0]), 2)
                res[key] = row
                Ff, Lf = X.generate(fr, fields, xv, np.ones(len(fr.t.n), bool), np.random.default_rng(21), c, gF, gL)
                codes[key.replace(":", "_")] = np.stack([Ff, Lf]).astype(np.int8)
                j = row["judge"]
                print(f"{lang[:8]:8s} {key:18s} rate {r8:4.2f} {assign:6s} resid {resid:.2f} misfit {j['misfit']:.2f} fails {j['fails']} strict {j['strict_fails']}"
                      + (f" | HYB misfit {row['hybrid_judge']['misfit']:.2f} fails {row['hybrid_judge']['fails']} coined {s['hyb_coined']:.3f} PAIR {s['hyb_PAIR']:.3f} HAP {s['hyb_HAP']:.3f} | fresh PAIR {s['hybf_PAIR']:.3f} HAP {s['hybf_HAP']:.3f} fails {row['hybrid_fresh_judge']['fails']}" if hyb else "")
                      + f"  [{time.time() - t0:.0f}s]", flush=True)
                print("      ", {k: s[k] for k in SHOW}, flush=True)
        np.savez_compressed(SCR / f"codes_{lang}.npz", **codes)
        (SCR / f"sweep_{lang}{'_quick' if quick else ''}.json").write_text(json.dumps(res, indent=1))
