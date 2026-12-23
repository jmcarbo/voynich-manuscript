"""Published claim 1: Montemurro & Zanette (2013), echoed by Sterneck, Polish & Bowern (2021):
vocabulary tied to parts of the book "suggests the presence of a genuine linguistic structure".

Part A replays their statistic, dI(s) = shuffle-corrected information between a word and the
part of the text it is in, parts of s words. They never ran it on a message-free generator that
reuses words, nor on a cipher that hides word identity.
  N, K  topics: dI well above 0.          C (Naibbe) homophones, respacing: dI near 0.
  S     local reuse: dI well above 0.     T a fixed table, G: ~0 unless the writer drifts.
If S scores as high as N, dI cannot show a message.

Part B asks WHICH words are uneven, inside one Currier variety, hand and section, by page.
phi_w = between-page squared coefficient of variation of the rate of word w, with multinomial
noise removed (0 = even). TOP = the 15 commonest words, MID = ranks 40-150.
gap = log2(phi_MID / phi_TOP).
  N, K (word code)  function words are even, content words are not: gap clearly > 0.
  S, G, drift       every word is subject to it: gap near 0, both phi clearly > 0.
  C (Naibbe)        no word is uneven: both phi near 0, gap undefined.
  T                 fixed table: both phi near 0.
Uncertainty: delete-one-page jackknife. Controls have the same page sizes as the stratum.
"""

import sys

import numpy as np

from investigation.common import (
    generated, macer, natural_names, natural_text, save, tokens, voynich, words, wrap)

STRATA = {"A1H": dict(L="A", H="1", I="H"), "B3S": dict(L="B", H="3", I="S"),
          "B2B": dict(L="B", H="2", I="B")}
rng = np.random.default_rng(1)


def delta_i(ws, s, reps=10):
    n = len(ws) // s * s
    if n < 4 * s:
        return None
    ids = np.unique(ws[:n], return_inverse=True)[1]
    part = np.arange(n) // s

    def cond(idx):  # sum_w p(w) H(J|w), bits
        c = np.zeros((idx.max() + 1, n // s))
        np.add.at(c, (idx, part), 1)
        t = c.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -np.nansum(np.where(c > 0, c / t * np.log2(c / t), 0), 1)
        return float((t[:, 0] / n * h).sum())

    return float(np.mean([cond(rng.permutation(ids)) for _ in range(reps)]) - cond(ids))


def counts(lines):
    pages = {p: i for i, p in enumerate(dict.fromkeys(x.page for x in lines))}
    ws = words(lines)
    types, ids = np.unique(ws, return_inverse=True)
    c = np.zeros((len(types), len(pages)))
    np.add.at(c, (ids, [pages[x.page] for x in lines for _ in x.words]), 1)
    order = np.argsort(-c.sum(1), kind="stable")
    return c[order], types[order]


def phis(c, groups):
    size = c.sum(0)
    p = size / size.sum()
    n = c.sum(1, keepdims=True)
    e = n * p
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = ((c - e) ** 2 - e * (1 - p)).sum(1) / (e ** 2).sum(1) * n[:, 0] / np.maximum(n[:, 0] - 1, 1)
    w = np.where(n[:, 0] > 1, n[:, 0], 0)  # a word left on no page or once carries no weight
    phi = np.nan_to_num(phi)
    return [float(np.sum(phi[g] * w[g]) / np.sum(w[g])) for g in groups]


def profile(lines, top_n=15, lo=39, hi=150):
    c, types = counts(lines)
    groups = [np.arange(0, top_n), np.arange(lo, min(hi, len(types)))]
    top, mid = phis(c, groups)
    jack = np.array([phis(np.delete(c, j, 1), groups) for j in range(c.shape[1])])
    k = c.shape[1]
    se = np.sqrt((k - 1) / k * ((jack - jack.mean(0)) ** 2).sum(0))
    out = dict(top=top, top_se=float(se[0]), mid=mid, mid_se=float(se[1]), pages=k,
               tokens=int(c.sum()), top_words=" ".join(types[:15]))
    if top > 2 * se[0] and mid > 2 * se[1] and (jack > 0).all():
        g = np.log2(jack[:, 1] / jack[:, 0])
        out |= dict(gap=float(np.log2(mid / top)),
                    gap_se=float(np.sqrt((k - 1) / k * ((g - g.mean()) ** 2).sum())))
    return out


def by_plant(frame):
    """Macer Floridus with one plant per page, cut to the page's own length."""
    out, plants = [], [tokens(t) for t in macer().values()]
    pages = {}
    for x in frame:
        pages.setdefault(x.page, []).append(x)
    for xs, ws in zip(pages.values(), plants):
        out += wrap(ws, xs)
    return out


def main():
    res = {"dI": {}, "phi": {}, "docstring": __doc__}
    streams = {f"V_{e}": words(voynich(e)) for e in ("ZL", "IT")}
    streams |= {f"V_ZL_{k}": words(voynich(**v)) for k, v in STRATA.items()}
    nat = {n: tokens(natural_text(n)) for n in natural_names()}
    gen = {n: words(generated(n)) for n in ("naibbe_pliny", "timm", "v12", "v13")}
    print("dI bits/word: scale", [100, 200, 400, 800, 1600])
    for cap in (6200, 10300, 32000):
        for n, ws in (streams | gen | nat).items():
            if len(ws) >= cap:
                r = [delta_i(ws[:cap], s) for s in (100, 200, 400, 800, 1600)]
                res["dI"][f"{cap}/{n}"] = r
                if n not in nat:
                    print(cap, n, [None if v is None else round(v, 3) for v in r])
        group = np.array([res["dI"][f"{cap}/{n}"][:4] for n in nat if len(nat[n]) >= cap], float)
        print(cap, "natural n=%d  min" % len(group), group.min(0).round(3), "median",
              np.median(group, 0).round(3), "max", group.max(0).round(3))
    for ed in ("ZL", "IT"):
        for k, where in STRATA.items():
            frame = voynich(ed, **where)
            pages = {x.page for x in frame}
            rows = {"VOYNICH": profile(frame)}
            cuts = {"top5": (5, 39, 150), "top30": (30, 39, 150), "mid30-80": (15, 30, 80)}
            for c, v in cuts.items():
                rows["VOYNICH/" + c] = profile(frame, *v)
            if ed == "ZL":
                need = int(len(words(frame)) * 1.15)
                for n, ws in nat.items():
                    for i in range(min(4, len(ws) // need)):  # up to four windows per text
                        lines = wrap(ws[i * need:(i + 1) * need], frame)
                        rows[f"{n}#{i}"] = profile(lines)
                        if i == 0:
                            for c, v in cuts.items():
                                rows[f"{n}/{c}"] = profile(lines, *v)
                for n in ("naibbe_pliny", "timm"):
                    lines = wrap(gen[n], frame)
                    rows[n] = profile(lines)
                    for c, v in cuts.items():
                        rows[f"{n}/{c}"] = profile(lines, *v)
                for n in ("v12", "v13"):
                    rows[n] = profile([x for x in generated(n) if x.page in pages])
                if k == "A1H":
                    rows["macer_by_plant"] = profile(by_plant(frame))
            res["phi"][f"{ed}/{k}"] = rows
            print(f"\n{ed} {k}  phi_top  phi_mid  gap")
            for n, r in rows.items():
                if "#" in n or ("/" in n and n.split("/")[0] in nat):
                    continue
                g = f"{r['gap']:+.2f} ({r['gap_se']:.2f})" if "gap" in r else "undefined"
                print(f"  {n:22s} {r['top']:.3f} ({r['top_se']:.3f})  {r['mid']:.3f} ({r['mid_se']:.3f})  {g}")
            v = rows["VOYNICH"]
            for tag, sel in [("windows", lambda n: "#" in n)] + [(c, lambda n, c=c: n.endswith("/" + c) and n.split("/")[0] in nat) for c in cuts]:
                nn = {n: r for n, r in rows.items() if sel(n)}
                if not nn:
                    continue
                ref = v if tag == "windows" else rows["VOYNICH/" + tag]
                raw = np.array([np.log2(max(r["mid"], 1e-3) / max(r["top"], 1e-3)) for r in nn.values()])
                t = np.array([r["top"] for r in nn.values()])
                m = np.array([r["mid"] for r in nn.values()])
                mine = np.log2(ref["mid"] / ref["top"])
                low = sorted((round(float(g), 2), n) for g, n in zip(raw, nn) if g <= mine)
                summary = dict(n=len(nn), gap_quantiles=np.quantile(raw, [0, .05, .5, .95, 1]).round(2).tolist(),
                               top_quantiles=np.quantile(t, [0, .05, .5, .95, 1]).round(3).tolist(),
                               mid_quantiles=np.quantile(m, [0, .05, .5, .95, 1]).round(3).tolist(),
                               voynich_gap=float(mine), natural_at_or_below=low)
                res["phi"][f"{ed}/{k}/natural_{tag}"] = summary
                print("  natural", tag, summary)
    save("r1_prior_topics", res)


if __name__ == "__main__":
    sys.exit(main())
