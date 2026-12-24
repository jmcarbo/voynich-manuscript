"""(b) Which statistic sees one subject per page, and at what level of variation does it vanish? CONTROLS ONLY.

Written before the manuscript's values were computed. No manuscript statistic is printed here except `observables`
(vocabulary size, repeat rate, near/exact ratio, sheet habit), which say how variable the spelling is and nothing about pages;
those are taken from the TUNING half of the sheets.

Part 1  five readable one-entry-per-page texts in the 95 Herbal A pages, unvaried: R1 for every kernel, R2, R3.
Part 2  the same pages through Naibbe (with and without sheet-level table habits) and through the edge cipher
        (sheet-level habits). Also message-free: v12, v13, Timm. Question: which kernel, if any, sees a subject
        through each cipher? A kernel that no cipher moves says nothing about that cipher.
Part 3  variation sweep. Words shortened to k signs (0 = whole), a share g of letters given two forms, sheet
        preference Beta(alpha). For each text find the setting whose observables best match the manuscript's tuning
        half, and the smallest g at which the primary R1 falls below 1.3 (about the smallest effect resolvable here).
Predictions: rare-word R1 > 2 in readable herbals; near 1 in Naibbe, v12, v13; `skel` is the kernel that can see
        the edge cipher, because a repeated plaintext word gives a repeated edge sequence in one of two phases.
Run: python -m investigation.r2_topic_calib [1|2|3]
"""
import sys

from investigation.common import generated, save
from investigation.r2_topic_lib import *

TEXTS = ("la_macer", "en_culpeper", "de_herbarium", "nl_cruydeboeck", "it_artusi")
q = lambda v: [round(float(x), 2) for x in np.nanpercentile(v, [2.5, 50, 97.5])]


def summary(draws, rng, kernels=KERNELS, perms=60):
    out = {}
    for k in kernels:
        t = [test(L, k, rng, perms, ci=False) for L in draws]
        out[k] = dict(R1=q([x["R1"] for x in t]), seen=round(float(np.mean([x["z"] > 2.33 for x in t])), 2))
    a = [r23(L, "all") for L in draws]; b = [r23(L, "rare") for L in draws]
    out["R2 R3 all"] = [q([x[0] for x in a]), q([x[1] for x in a])]; out["R2 R3 rare"] = [q([x[0] for x in b]), q([x[1] for x in b])]
    return out


def show(name, r):
    print(f"{name:28s}", " | ".join(f"{k} {v['R1'][1]} [{v['R1'][0]},{v['R1'][2]}] seen {v['seen']}" for k, v in r.items() if k in KERNELS), "| R2,R3 rare", [x[1] for x in r["R2 R3 rare"]], flush=True)


if __name__ == "__main__":
    part = sys.argv[1]; fr = voynich("ZL", **HERBAL); U = units(fr); rng = np.random.default_rng(3); res = {}
    if part == "1":
        for n in TEXTS:
            D = [pour(fr, assign(n, U, rng)) for _ in range(10)]; res[n] = r = summary(D, rng); r["pages"] = float(np.mean([len({x.page for x in L}) for L in D])); r["obs"] = {k: round(float(np.mean([observables(L)[k] for L in D])), 3) for k in ("ttr", "rep", "near", "habit")}
            show(n, r); print("     pages", r["pages"], r["obs"])
    if part == "2":
        for n in TEXTS[:3] + TEXTS[4:]:
            for tag, f in (("naibbe", lambda s, i: naibbe_pages(fr, s, i)), ("naibbe sheet habit", lambda s, i: naibbe_pages(fr, s, i, .5)), ("edge sheet habit", lambda s, i: edge_pages(fr, s, i))):
                D = [f(assign(n, U, rng, .8), i) for i in range(8)]; res[f"{tag}: {n}"] = r = summary(D, rng); show(f"{tag}: {n}", r)
        for n in ("v12", "v13", "timm", "naibbe_pliny"):
            keep = {x.page for x in fr}; L = [x for x in generated(n) if x.page in keep]
            res[n] = r = summary([L], rng, perms=200); show(n, r)
    if part == "3":
        half = halves(fr)[0]; UH = units(half); want = observables(half); print("manuscript, tuning half:", {k: round(float(v), 3) for k, v in want.items()})
        want_it = observables(halves(voynich("IT", **HERBAL))[0]); print("IT:", {k: round(float(v), 3) for k, v in want_it.items()})
        res["want"] = {k: float(v) for k, v in want.items()}
        for n in TEXTS:
            grid = {}
            for k in (0, 4, 3, 2):
                for g in (0, .15, .3, .5, .75, 1):
                    for al in ((.5, 5) if g else (1,)):
                        o, t = [], []
                        for i in range(4):
                            L = vary(pour(half, assign(n, UH, rng)), k, g, al, 100 * i + 7); o.append(observables(L)); b = leaf_blocks(L, "rare"); t.append(r1(b))
                        m = {x: float(np.mean([y[x] for y in o])) for x in want}
                        # distance in log units, each scaled by a tolerance: 10% for vocabulary, 25% for repeats, 25% near/exact, 15% habit
                        dist = sum((np.log(m[x] / want[x]) / s) ** 2 for x, s in (("ttr", .1), ("rep", .25), ("near", .25), ("habit", .15))) ** .5
                        grid[f"k{k} g{g} a{al}"] = dict(m={x: round(v, 3) for x, v in m.items()}, R1=round(float(np.nanmean(t)), 2), dist=round(float(dist), 2))
            res[n] = grid; best = sorted(grid, key=lambda c: grid[c]["dist"])[:3]
            print(n, "BEST", [(c, grid[c]) for c in best]); print("    R1 whole words, by g (a=5):", {g: grid[f"k0 g{g} a{5 if g else 1}"]["R1"] for g in (0, .15, .3, .5, .75, 1)}, "ttr", {g: grid[f"k0 g{g} a{5 if g else 1}"]["m"]["ttr"] for g in (0, .3, 1)}, flush=True)
    save(f"r2_topic_calib{part}", res)
