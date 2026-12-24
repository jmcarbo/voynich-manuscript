"""Is the 'restart' after a drawing real, or an artefact of words cut in two by a stem?

If words are split across a drawing, joining the two pieces yields attested words more often than
joining two mid-line neighbours. If instead a glyph is added when writing restarts, tokens in y-,
d-, s- after a gap leave a common mid-line word when that glyph is stripped, more often than
mid-line tokens in y-, d-, s- do. First lines of paragraphs are excluded. Interiors of lines only.
Also: does the restart depend on the width of the interruption? Not testable, widths are not recorded.
Permutation: slot labels (gap or mid) permuted within page, 1000 times.
"""
import numpy as np
from collections import Counter, defaultdict
from investigation.common import save
from investigation.r1_codex_gaps import load, collect

def main():
    out = {}
    for ed in ("ZL", "IT"):
        meta, rows = load(ed); ev, pr = collect(rows); rng = np.random.default_rng(1); r = {}
        ct = Counter(w for x in rows if not x.start for w in x.words[1:-1])
        pr2 = {p: [(k, a, b) for k, a, b in v if k != "linebreak"] for p, v in pr.items()}
        ok = {p: np.array([ct[a + b] >= 2 for _, a, b in v]) for p, v in pr2.items()}; gp = {p: np.array([k == "gap" for k, _, _ in v]) for p, v in pr2.items()}
        G, A = np.concatenate(list(gp.values())), np.concatenate([ok[p] for p in gp]); obs = A[G].mean()
        nul = [np.concatenate([rng.permutation(gp[p]) for p in gp]) for _ in range(1000)]; nul = np.array([A[n].mean() for n in nul])
        r["join_attested"] = dict(gap=round(float(obs), 3), mid=round(float(A[~G].mean()), 3), p=round(float((1 + (nul >= obs).sum()) / 1001), 3))
        for slot in ("mid", "aftergap", "linestart"):
            ws = [w for v in ev.values() for s, w in v if s == slot and w[0] in "yds" and w[:2] != "sh" and len(w) > 2]
            c = sum(ct[w[1:]] >= 5 for w in ws); r[f"strip_{slot}"] = [c, len(ws), round(c / len(ws), 3)]
        # restart signature on tokens whose neighbours are long, so no fragments
        a = [(s, w) for v in ev.values() for s, w in v if len(w) >= 4]
        for slot in ("mid", "aftergap", "linestart"):
            ws = [w for s, w in a if s == slot]; r[f"yds_initial_len4plus_{slot}"] = [round(float(np.mean([w[0] in "yds" and w[:2] != "sh" for w in ws])), 3), len(ws)]
        # permutation test for the pooled restart score (y,d,s not sh) within page
        T = defaultdict(list)
        for p, v in ev.items(): T[p] = [(s == "aftergap", w[0] in "yds" and w[:2] != "sh") for s, w in v if s in ("mid", "aftergap")]
        g = [np.array([x for x, _ in v]) for v in T.values() if v]; y = np.concatenate([np.array([z for _, z in v]) for v in T.values() if v])
        o = y[np.concatenate(g)].mean(); n = np.array([y[np.concatenate([rng.permutation(x) for x in g])].mean() for _ in range(1000)])
        r["yds_after_gap"] = dict(observed=round(float(o), 3), null_mean=round(float(n.mean()), 3), null_sd=round(float(n.std()), 3), p=round(float((1 + (n >= o).sum()) / 1001), 4))
        T = defaultdict(list)
        for p, v in ev.items(): T[p] = [(s == "aftergap", w[:2] == "qo") for s, w in v if s in ("mid", "aftergap")]
        g = [np.array([x for x, _ in v]) for v in T.values() if v]; y = np.concatenate([np.array([z for _, z in v]) for v in T.values() if v])
        o = y[np.concatenate(g)].mean(); n = np.array([y[np.concatenate([rng.permutation(x) for x in g])].mean() for _ in range(1000)])
        r["qo_after_gap"] = dict(observed=round(float(o), 3), null_mean=round(float(n.mean()), 3), null_sd=round(float(n.std()), 3), p=round(float((1 + (n <= o).sum()) / 1001), 4))
        out[ed] = r; print(ed); [print("  ", k, v) for k, v in r.items()]
    save("r1_codex_gapsplit", out)
main()
