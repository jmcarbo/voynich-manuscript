"""Robustness of W1 (words that belong to one page). Same predictions as r1_seman_topicwords.

Counts types with n tokens all on one page (n=2, n>=3) and types with >=3 tokens on a page and at
least half of all uses there; each beside its expectation when words are dealt at random. More
readable controls: Apicius, Culpeper, the German Herbarius and the Cruydeboeck, whose entries are
cut to the same 95 page sizes. The count is repeated for spelling families (words merged when they
are equal after removing the first glyph if o/q/y/d and collapsing repeated e and i), in case one
name is spelled several ways.
"""
from investigation.r1_seman_labels import *
from investigation.r1_seman_pagejump import pages, pour


def count(P, reps=200):
    toks = [w for p in P for w in p]; t = np.unique(toks, return_inverse=True)[1]; V = t.max() + 1; pg = np.repeat(np.arange(len(P)), [len(p) for p in P])
    def f(t):
        T = np.zeros((V, len(P)), int); np.add.at(T, (t, pg), 1); n, m = T.sum(1), T.max(1)
        return np.array([((n == 2) & (m == 2)).sum(), ((n >= 3) & (m == n)).sum(), ((m >= 3) & (m >= .5 * n)).sum()])
    o = f(t); nu = np.array([f(rng.permutation(t)) for _ in range(reps)]); return {k: f"{o[i]}/{nu[:, i].mean():.1f} (null95 {np.percentile(nu[:, i], 97.5):.0f})" for i, k in enumerate(("pairs", "3+all", "3+half"))}


def family(w):
    w = re.sub(r"^qo|^[oyd]", "", w) or w; return re.sub(r"i+", "i", re.sub(r"e+", "e", w))


if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        HA = pages(voynich(ed, L="A", H="1", I="H")); res[f"{ed} HerbalA"] = count(HA); res[f"{ed} HerbalA families"] = count([[family(w) for w in p] for p in HA])
        res[f"{ed} HerbalA mid-line only"] = count(pages([Line(x.page, x.para, x.words[1:-1], x.start, x.end, x.meta) for x in voynich(ed, L="A", H="1", I="H")]))
    sz = [len(p) for p in pages(voynich("ZL", L="A", H="1", I="H"))]
    split = {"la_apicius_recipes": r"\n\s*\n", "it_artusi_recipes": r"\n\s*\n\d+\. ", "en_culpeper_herbal": r"\n\s*\n[A-Z][A-Z ,’'-]{3,}\.\n", "de_herbarium": r"\n\s*\n", "nl_cruydeboeck": r"\n\s*\n"}
    for n, rx in split.items():
        E = [tokens(x) for x in re.split(rx, natural_text(n))]; E = [p for p in E if len(p) >= 50]; res[f"MSG {n} ({len(E)} entries)"] = count(pour(E[:95], sz))
    res["MSG macer"] = count(pour([tokens(b) for b in macer().values()], sz))
    res["DRIFT ONLY la_pliny page cuts ignore topics"] = count(pages([x for x in natural("la_pliny") if x.meta.get("L") == "A" and x.meta.get("I") == "H"]))
    ok = {x.page for x in voynich("ZL", L="A", H="1", I="H")}
    for g in generated_names(): res[("MSG " if "naibbe" in g else "NONE ") + g] = count(pages([x for x in generated(g) if x.page in ok]))
    for k, v in res.items(): print(f"{k:50s}", v)
    save("r1_seman_topicsweep", res)
