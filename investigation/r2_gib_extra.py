"""Checks on the improvisation control. Each line says what would overturn the reading of r2_gib_profile.

 a practice   volunteers' first against second half. If people drift towards the manuscript as they go on, a longer
              stint could supply the missing properties. Prediction if 'needs training' is wrong: second > first.
 b glyphs     manuscript with ch, sh, cth, ckh, cph, cfh as single letters. If letter-link and line-edge values fall into
              the volunteers' range, they were an artefact of the EVA alphabet.
 c who        volunteers and natural sources whose own value reaches the manuscript's held-out value.
 d sober      volunteers without keyboard-mash texts (mean word shape far from pronounceable: under 20% vowels a e i o u y)
              and without the DA_ texts.
 e line end   mean length of first and last words of a line against inner words, in letters / sd.
 f known      Martian (improvised words, message), its word-for-word French, Loagaeth leaves 1a, 1b (improvised or
              dictated, never translated), each as one text. No line statistics: the printed rows are not known lines.
"""
import json
from pathlib import Path

import numpy as np

from investigation import r2_gib_corpora as C
from investigation.common import save
from investigation.r2_gib_inner import nopara
from investigation.r2_gib_profile import ADD, CNT, boot, measure, persons, text_stats, value

KEY = ["like1", "like23", "junc", "start", "end", "lenac", "rep1", "pairs", "pairsE", "rare"]
load = lambda n: json.loads((Path(__file__).parent / "results" / f"{n}.json").read_text())


def merge(w):
    for a, b in (("cth", "T"), ("ckh", "K"), ("cph", "P"), ("cfh", "F"), ("ch", "C"), ("sh", "S")): w = w.replace(a, b)
    return w


def line_ends(texts):
    f, l = [], []
    for x in texts:
        z = np.array([len(w) for r in x for w in r], float); s = z.std(); inner = np.mean([len(w) for r in x for w in r[1:-1]] or [np.nan])
        f.append((np.mean([len(r[0]) for r in x if len(r) > 2]) - inner) / s); l.append((np.mean([len(r[-1]) for r in x if len(r) > 2]) - inner) / s)
    se = lambda v: round(float(np.nanstd(v, ddof=1) / np.sqrt(len(v))), 3); return dict(first=round(float(np.nanmean(f)), 3), first_se=se(f), last=round(float(np.nanmean(l)), 3), last_se=se(l))


def main():
    res = {}; vol = C.volunteers(); flat = lambda d: [t for v in d.values() for t in v]
    def halves(ls):
        c = np.cumsum([len(l) for l in ls]); k = int(np.searchsorted(c, c[-1] / 2)) + 1; return ls[:k], ls[k:]
    H = [halves(x) for x in vol.values()]; A, B = measure([h[0] for h in H]), measure([h[1] for h in H]); res["practice"] = {}
    for k in KEY:
        if k in ADD:
            d = B[k][:, 0] - A[k][:, 0]; d = d[~np.isnan(d)]; res["practice"][k] = dict(first=round(value(k, A[k]), 3), second=round(value(k, B[k]), 3), change=round(float(d.mean()), 3), se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 3))
        else: res["practice"][k] = dict(first=round(value(k, A[k]), 3), first_ci=boot(k, A[k]), second=round(value(k, B[k]), 3), second_ci=boot(k, B[k]))
        print("practice", k, res["practice"][k])
    for ed in ("ZL", "IT"):
        for tag, m in (("eva", lambda w: w), ("merged", merge)):
            x = measure([[[m(w) for w in l] for l in t] for t in flat(nopara(ed, 1))]); res[f"{ed}_held_nopara_{tag}"] = r = {k: dict(value=round(value(k, x[k]), 3), ci=boot(k, x[k])) for k in KEY}; print(ed, tag, {k: (v["value"], v["ci"]) for k, v in r.items()})
    P, V = load("r2_gib_profile_controls"), load("r2_gib_profile_manuscript")["ZL_held"]; res["who"] = {}
    for k in ("like1", "like23", "junc", "start", "end", "lenac", "rep1", "rep23"):
        e = P["volunteers"][k]["each"]; t = V[k]["value"]
        a = [n for n, (o, s) in e.items() if (o >= t if k in ADD else (o / s >= t and o >= 2))]; b = [n for n, r in P["natural"].items() if r[k] >= t]
        res["who"][k] = dict(manuscript=round(t, 2), volunteers=a, of=len(e), natural=b, natural_of=len(P["natural"])); print("who", k, round(t, 2), len(a), a, len(b), b[:6])
    y = lambda x: np.mean([c in "aeiouy" for l in x for w in l for c in w if c.isascii()]); v = {k: float(y(x)) for k, x in vol.items()}; keep = [k for k in vol if v[k] >= .2 and not k.startswith("DA")]
    x = measure([vol[k] for k in keep]); res["sober"] = dict(n=len(keep), left_out=[k for k in vol if k not in keep], values={k: dict(value=round(value(k, x[k]), 3), ci=boot(k, x[k]), person=persons(k, x[k])[2]) for k in KEY})
    print("sober", len(keep), res["sober"]["left_out"], {k: (z["value"], z["ci"], np.round(z["person"], 2).tolist()) for k, z in res["sober"]["values"].items()})
    nat = [t for n in C.prose_names() for t in C.prose(n, 6)[2:6:2]]
    res["line_end"] = {"volunteers": line_ends(list(vol.values())), "natural": line_ends(nat), "ZL_held": line_ends(flat(nopara("ZL", 1)))}; print(res["line_end"])
    mars, fr = C.martian(); lo = C.loagaeth(); rng = np.random.default_rng(4); res["known"] = {}
    for n, t in dict(martian=mars, martian_french=fr, loagaeth_1a=C.pour([w for r in lo["LEAF 1a"] for w in r]), loagaeth_1b=C.pour([w for r in lo["LEAF 1b"] for w in r])).items():
        t = [l for x in t for l in x] if n.startswith("loag") else t; r = text_stats(t, rng, 200); ws = [w for l in t for w in l]
        res["known"][n] = dict(words=len(ws), types=len(set(ws)), **{k: [round(float(z), 3) for z in r[k]] for k in ("like1", "like23", "junc", "lenac", "near1", "rep1", "rep23", "pairs", "pairsE", "rare")}); print(n, res["known"][n])
    save("r2_gib_extra", res)


if __name__ == "__main__":
    main()
