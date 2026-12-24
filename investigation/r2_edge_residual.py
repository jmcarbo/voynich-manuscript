"""Is the manuscript's first-to-first-glyph residual (r1_review_meaning_edgechain, 44 mbit) a line-level
habit, a wider boundary habit, or real order inside the line?

Statistics, all inside hand/variety blocks A1, B2, B3 and averaged by number of pairs:
  F1, L1, T      round 1's excess over a page shuffle that holds the conditioning glyph
  lag profile    F1 taken at distance 1, 2, 3, 4 (glyph touching the second word held fixed)
  rule           F1 and L1 minus their mean under rule_null: every line keeps its own tokens, order is
                 free except for a fitted boundary rule last glyph -> next first glyph
  wide           the same when the rule may also read the last two / the first two glyphs
  offdiag        'rule' with pairs of words sharing the first glyph (F) or last glyph (L) left out

PREDICTIONS, written before the run
  line-level habit      lag profile flat (mean of lags 2-3 at least 0.7 of lag 1); rule excess about 0
  boundary habit        rule excess about 0, or about 0 once wide
  message in the edges  rule excess at least half of the page excess, lag profile falls to < 0.3,
                        excess stays in pairs with different first glyphs
Controls: v12 (boundary rule only, no message), v13, Timm (no message); E3 word-pick cipher on Pliny and
Dante and plain Dante (message). The rule null is valid only if v12 and a sampled null text score near 0.
Decision: residual is 'explained by line and boundary habits' if the wide-rule excess is < 2 sd in ZL and
IT; 'partly' if it falls below half of the page excess but stays > 3 sd.
Run: python -m investigation.r2_edge_residual [names]
"""
import sys

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation import r2_edge_lib as E
from investigation.common import Line, generated, natural_text, save, voynich
from investigation.r1_review_meaning_wordpick import wordpick

REPS = 25


def corpus(name):
    if name in ("ZL", "IT"):
        return voynich(name)
    if name == "ZLnull":  # the manuscript's own tokens re-ordered by the fitted rule: true value 0
        t = E.Text(voynich())
        o = E.rule_null(t, np.random.default_rng(77), 1)[0]
        return [Line(x.page, x.para, [x.words[j] for j in o[i][:len(x.words)]], x.start, x.end, x.meta, x.clean)
                for i, x in enumerate(t.lines)]
    if name.startswith("E3:"):
        return wordpick(natural_text(name[3:]), False)[0]
    if name.startswith("timm"):  # own pages poured into the manuscript's line lengths
        ws = [w for x in lib.timm(int(name[4:])) for w in x.words]
        return fill(ws)
    return lib.mask_like(lib.corpus(name))


def fill(ws):
    out, i = [], 0
    for x in voynich():
        if i + len(x.words) > len(ws):
            break
        out.append(Line(x.page, x.para, ws[i:i + len(x.words)], x.start, x.end, x.meta, x.clean))
        i += len(x.words)
    return out


def excess(t, stat, orders, off=False):
    def value(order, rows):
        _, x, y, z = E.triple(t, stat, order, rows)
        if off:
            k = x != y
            x, y, z = x[k], y[k], z[k]
        return E.mi(x, y, z)
    obs = E.by_block(t, lambda r: value(None, r))
    null = np.array([E.by_block(t, lambda r: value(o, r)) for o in orders])
    return [round(float(obs - null.mean()), 1), round(float(null.std(ddof=1)), 1)]


def analyse(lines, rng):
    t = E.Text(lines)
    out = {"pairs": len(E.slots(t)[0])}
    for s in "FLT":
        out[s + "1_page"] = [round(float(v), 1) for v in E.by_block(t, lambda r: E.page_excess(t, s, rng, r))]
    out["F_lags"] = [round(float(E.by_block(t, lambda r: E.page_excess(t, "F", rng, r, k)[0])), 1) for k in (1, 2, 3, 4)]
    out["L_lags"] = [round(float(E.by_block(t, lambda r: E.page_excess(t, "L", rng, r, k)[0])), 1) for k in (1, 2, 3, 4)]
    for name, wide in (("rule", False), ("wide", True)):
        orders = E.rule_null(t, rng, REPS, wide)
        for s in "FLT":
            out[f"{s}1_{name}"] = excess(t, s, orders)
        out[f"F1_{name}_off"] = excess(t, "F", orders, True)
        out[f"L1_{name}_off"] = excess(t, "L", orders, True)
    return out


if __name__ == "__main__":
    res = {}
    for name in sys.argv[1:] or ["ZLnull", "v12", "v13", "timm1", "E3:la_pliny", "E3:it_dante", "it_dante", "ZL", "IT"]:
        res[name] = analyse(corpus(name), np.random.default_rng(3))
        print(name, " ".join(f"{k}={v}" for k, v in res[name].items()), flush=True)
    save("r2_edge_residual", res)
