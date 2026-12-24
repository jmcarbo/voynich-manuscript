"""How to read the `mix` result of r2_topic_herbal (own page gets 4-6 points more weight than the leaf's other side, like the verse herbal):
the same fit for texts without a message, for ciphers with one entry per page, and for the manuscript with lines shuffled inside each leaf
(expected 0) or restricted to interior words. Prediction: message-free text fitted to the manuscript also gives a few points, so `mix` cannot
tell a subject from page habit. Post hoc, descriptive.
Run: python -m investigation.r2_topic_mix
"""
from investigation.common import generated, save
from investigation.r2_topic_herbal import *
from investigation.r2_topic_page import inner


def both(L):
    a, b = halves(L); x, y = mix(a, b), mix(b, a)
    return [round((x["page_minus_side"] + y["page_minus_side"]) / 2, 3), round((x["bits"] + y["bits"]) / 2, 4)]


def leafshuffle(L, rng):
    idx = defaultdict(list); out = [x.page for x in L]
    for i, x in enumerate(L):
        idx[leaf(x.page), x.start].append(i)
    for v in idx.values():
        for i, j in zip(v, rng.permutation(v)):
            out[i] = L[j].page
    return [Line(p, x.para, x.words, x.start, x.end, x.meta, x.clean) for p, x in zip(out, L)]


if __name__ == "__main__":
    rng = np.random.default_rng(2); fr = voynich("ZL", **HERBAL); U = units(fr); keep = {x.page for x in fr}; res = {}
    for ed in ("ZL", "IT"):
        L = voynich(ed, **HERBAL); s = [both(leafshuffle(L, rng)) for _ in range(20)]
        res[ed] = dict(real=both(L), interior=both(inner(L)), shuffled=[q([x[0] for x in s]), [round(float(z), 4) for z in np.percentile([x[1] for x in s], [2.5, 50, 97.5])]]); print(ed, res[ed], flush=True)
    for g in ("v12", "v13", "timm"):
        res[g] = both([x for x in generated(g) if x.page in keep]); print(g, res[g], flush=True)
    for n in ("la_macer", "en_culpeper", "de_herbarium"):
        for tag, f in (("naibbe", lambda s, i: naibbe_pages(fr, s, i, .5)), ("edge", lambda s, i: edge_pages(fr, s, i))):
            v = [both(f(assign(n, U, rng, .8), i)) for i in range(5)]; res[f"{tag} {n}"] = np.mean(v, 0).round(4).tolist(); print(tag, n, res[f"{tag} {n}"], flush=True)
    save("r2_topic_mix", res)
