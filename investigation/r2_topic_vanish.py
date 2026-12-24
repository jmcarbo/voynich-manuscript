"""(b) At what level of variation does the subject signal vanish, and what is the largest topic effect Herbal A allows?

vanish: every letter gets m equally used written forms (free choice each time), after shortening words to k signs. The manuscript half used for
  matching is not used here. For each cell: rare R1 and `keys` excess (pages owning a word, minus the within-leaf shuffle), next to vocabulary
  size, repeat rate and near/exact ratio, all in the 95 Herbal A pages. A cell HIDES the subject if median R1 < 1.42 and keys excess < 3
  (the manuscript, less favourable edition, IT: R1 1.42, excess 0.3; so this rule is post hoc in its numbers, not in its form).
  A hiding cell is an ESCAPE for meaning only if vocabulary, repeats and near/exact are within a factor 1.5 of the manuscript's.
bound: at the matched variation, share s of tokens kept on their own page and the rest exchanged between pages. Joint tail: share of draws with
  R1 <= 1.418 AND keys excess <= 0.3 (IT), and the same with ZL (1.032, -1.8). Largest s with tail >= 5% is the limit.
Run: python -m investigation.r2_topic_vanish vanish | bound
"""
import sys

from investigation.common import save
from investigation.r2_topic_herbal import *


def many(lines, k, m, seed):
    rng = np.random.default_rng(seed); out = []
    for x in lines:
        out.append(Line(x.page, x.para, ["".join(chr(ord(c) + 0x3000 * int(rng.integers(m))) for c in shorten(w, k)) for w in x.words], x.start, x.end, x.meta, x.clean))
    return out


if __name__ == "__main__":
    part = sys.argv[1]; rng = np.random.default_rng(23); fr = voynich("ZL", **HERBAL); U = units(fr); res = {}
    if part == "vanish":
        o = {ed: observables(voynich(ed, **HERBAL)) for ed in ("ZL", "IT")}; res["ms"] = {e: {k: round(float(v), 3) for k, v in z.items()} for e, z in o.items()}; print(res["ms"])
        for n in TEXTS:
            for k in (0, 4, 3, 2, 1):
                for m in (1, 2, 3, 5, 8):
                    D = [many(pour(fr, assign(n, U, rng)), k, m, i) for i in range(4)]; ob = [observables(L) for L in D]; K = [keys_test(L, rng, 10) for L in D]
                    c = dict(R1=round(float(np.median([r1(leaf_blocks(L, "rare")) for L in D])), 2), keys=round(float(np.mean([z["observed"] - z["null"] for z in K])), 1), **{z: round(float(np.mean([y[z] for y in ob])), 3) for z in ("ttr", "rep", "near")})
                    c["hides"] = bool(c["R1"] < 1.42 and c["keys"] < 3); c["fits"] = bool(all(1 / 1.5 < c[z] / o["ZL"][z] < 1.5 for z in ("ttr", "rep", "near"))); res[f"{n} k{k} m{m}"] = c
            print(n); [print("   ", z.split(" ", 1)[1], c) for z, c in res.items() if z.startswith(n) and (c["hides"] or c["fits"] or " k0" in z)]; sys.stdout.flush()
    if part == "bound":
        for n in TEXTS:
            out = {}
            for share in (.35, .5, .65, .8):
                v = []
                for c, (k, g, a), seed in matched(n, None, None, rng, 30):
                    L = pour(fr, assign(n, U, rng)); where = [(i, j) for i, x in enumerate(L) for j in range(len(x.words)) if rng.random() > share]; toks = [L[i].words[j] for i, j in where]
                    for (i, j), z in zip(where, rng.permutation(len(where))):
                        L[i].words[j] = toks[z]
                    L = vary(L, int(k), g, a, seed); t = keys_test(L, rng, 10); v.append((r1(leaf_blocks(L, "rare")), t["observed"] - t["null"]))
                v = np.array(v); out[share] = dict(R1=q(v[:, 0]), keys=q(v[:, 1]), tail_IT=round(float(((v[:, 0] <= 1.418) & (v[:, 1] <= .3)).mean()), 3), tail_ZL=round(float(((v[:, 0] <= 1.032) & (v[:, 1] <= -1.8)).mean()), 3))
            res[n] = out; print(n, out, flush=True)
    save(f"r2_topic_{part}", res)
