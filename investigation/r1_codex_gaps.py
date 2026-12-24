"""How does writing behave where a drawing interrupts a line?

The outline drawing came first (voynich.nu, Davis). A line that meets a stem is broken: <-> or <~>.
Predictions
 Space-driven habits (squeezing, abbreviating, padding at a physical edge): the token before a
   drawing looks like a line-end token, the one after like a line-start token.
 Line as a unit of text or of procedure (verse, table row, one encipherment per line, restarting
   the copying at the margin): tokens at a drawing look like mid-line tokens.
 Stream written straight through (any of N,C,K,S,T,G): neighbour dependence y->qo and
   exact/near repetition cross the drawing at full strength; if each patch is composed on its own, weaker.
None of these outcomes separates message from no message. Poured controls have no drawings, so the
test has no positive control: it informs HOW only.
Scale: 0 = mid-line, 1 = line edge, for each feature. Pages are bootstrapped. Only pages with
at least one drawing gap are used, so section, hand and layout are matched.
"""
import numpy as np
from collections import Counter, defaultdict
from corpus import DATA, parse, verified
from investigation.common import save

def load(ed):
    meta, rows = parse(verified(DATA / {"ZL": "ZL3b-n.txt", "IT": "IT2a-n.txt"}[ed]))
    return meta, [r for r in rows if r.words and not r.dropped and all(r.parts)]

def collect(rows):
    """events per page: (slot, token) and pairs (kind, a, b)"""
    ev, pr = defaultdict(list), defaultdict(list); gp = {r.page for r in rows if len(r.parts) > 1}; prev = None
    for r in rows:
        if r.page not in gp: continue
        W = r.words; cuts = set(np.cumsum([len(p) for p in r.parts])[:-1].tolist()); n = len(W)
        for i, w in enumerate(W):
            if i == 0: s = None if r.start else "linestart"
            elif i == n - 1: s = None if r.end else "lineend"
            elif i in cuts and i + 1 in cuts: s = None
            elif i in cuts: s = "aftergap"
            elif i + 1 in cuts: s = "beforegap"
            else: s = "mid"
            if s and not r.start: ev[r.page].append((s, w))
        for i in range(n - 1): pr[r.page].append(("gap" if i + 1 in cuts else "mid", W[i], W[i + 1]))
        if prev and prev.page == r.page and not prev.end and not r.start: pr[r.page].append(("linebreak", prev.words[-1], W[0]))
        prev = r
    return ev, pr

FE = {"ends_m": lambda w: w[-1] == "m", "ends_n": lambda w: w[-1] == "n", "ends_y": lambda w: w[-1] == "y", "length": len}
FS = {"starts_s_not_sh": lambda w: w[0] == "s" and w[:2] != "sh", "starts_y": lambda w: w[0] == "y", "starts_d": lambda w: w[0] == "d", "starts_ch_sh": lambda w: w[:2] in ("ch", "sh"), "starts_qo": lambda w: w[:2] == "qo", "length": len}

def summary(ev, pr, pages):
    b = defaultdict(list); T = defaultdict(lambda: np.zeros((2, 2))); E = defaultdict(list)
    for p in pages:
        for s, w in ev[p]: b[s].append(w)
        for k, x, y in pr[p]: T[k][int(x[-1] == "y"), int(y[:2] == "qo")] += 1; E[k].append(x == y)
    o = {}
    for side, F, a, e in (("before", FE, "beforegap", "lineend"), ("after", FS, "aftergap", "linestart")):
        for f, fn in F.items():
            m, g, l = [np.mean([fn(w) for w in b[k]]) for k in ("mid", a, e)]
            o[side, f] = (m, g, l, g - m, l - m)
    for k, t in T.items(): t = t + .5; o["y_qo_logOR", k] = (np.log(t[1, 1] * t[0, 0] / t[1, 0] / t[0, 1]),)
    for k, v in E.items(): o["repeat_rate", k] = (np.mean(v),)
    o["n",] = tuple(len(b[k]) for k in ("mid", "beforegap", "lineend", "aftergap", "linestart"))
    return o

def main():
    out = {}
    for ed in ("ZL", "IT"):
        meta, rows = load(ed)
        for lab, sel in (("all", lambda m: True), ("herbal_A_hand1", lambda m: m.get("L") == "A" and m["H"] == "1" and m["I"] == "H"), ("B", lambda m: m.get("L") == "B")):
            ev, pr = collect([r for r in rows if sel(meta[r.page])]); P = list(ev); rng = np.random.default_rng(2)
            o = summary(ev, pr, P); B = [summary(ev, pr, [P[i] for i in rng.integers(len(P), size=len(P))]) for _ in range(300)]
            r = {}
            for k, v in o.items():
                if k == ("n",): r["n mid,beforegap,lineend,aftergap,linestart"] = v; continue
                ci = lambda j: [round(float(x), 3) for x in np.nanpercentile([b[k][j] for b in B if k in b], [2.5, 97.5])]
                key = " ".join(k)
                r[key] = dict(mid=round(float(v[0]), 3), gap=round(float(v[1]), 3), edge=round(float(v[2]), 3), gap_minus_mid=[round(float(v[3]), 3), *ci(3)], edge_minus_mid=[round(float(v[4]), 3), *ci(4)]) if len(v) == 5 else [round(float(v[0]), 3), *ci(0)]
            out[f"{ed} {lab}"] = r; print(ed, lab, len(P), "pages"); [print("  ", k, v) for k, v in r.items()]
    save("r1_codex_gaps", out)
if __name__ == "__main__": main()
