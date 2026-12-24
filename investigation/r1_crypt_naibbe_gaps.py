"""Which properties of the manuscript does the published Naibbe cipher fail to reproduce?

A failure matters only if the property is not an accident of one plaintext, so three
Naibbe ciphertexts are measured (Pliny as published, Dante, Macer's herbal encrypted
here), all poured into the manuscript's pages and lines. v12 and v13 were fitted to the
manuscript and are shown only as a scale. Timm's text keeps its own lines and pages.

Every measure is an excess over a shuffle that leaves the relevant unit intact, so the
expected value without the property is 0 (or 1 for ratios).
  line_first / line_last  bits the place (first or last in line against interior) gives
                          about the first or last sign of the token; shuffle: in the line
  para_gallows            share of paragraphs whose first token starts with t, k, p or f
                          divided by that share among other tokens
  edge_coupling           bits between touching signs; shuffle: interior of the line
  y_qo                    observed/expected count of ...y qo...; same shuffle
  repeat_next             observed/expected identical neighbours; shuffle: page
  near_next               observed/expected neighbours one edit apart; shuffle: page
  page_topic              chi2 per degree of freedom of the 100 commonest tokens over
                          pages with 100+ tokens; 1 means one homogeneous source
  hapax_types             share of types seen once in the first 30,000 tokens
  new_words               share of tokens whose type never occurs in the manuscript (ZL)
Usage: python -m investigation.r1_crypt_naibbe_gaps [corpus ...]   (with names: appends)
"""

from collections import Counter

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import save, voynich, words
from investigation.r1_crypt_dependence import load

G = lib.glyphs


def mi(pairs):
    ab, a, b = Counter(pairs), Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    n = len(pairs)
    return sum(c / n * np.log2(c * n / a[x] / b[y]) for (x, y), c in ab.items())


def near(u, v):
    """Edit distance exactly 1 between sign sequences."""
    if u == v or abs(len(u) - len(v)) > 1:
        return False
    if len(u) > len(v):
        u, v = v, u
    i = 0
    while i < len(u) and u[i] == v[i]:
        i += 1
    return u[i + (len(u) == len(v)):] == v[i + 1:]


def line_stats(rows):
    j = [(w[k], w[k + 1]) for w in rows for k in range(len(w) - 1)]
    inner = [w for r in rows for w in r[1:-1]]
    first, last = [r[0] for r in rows], [r[-1] for r in rows]
    return np.array([
        mi([("a", G(w)[0]) for w in first] + [("b", G(w)[0]) for w in inner[: 3 * len(first)]]),
        mi([("a", G(w)[-1]) for w in last] + [("b", G(w)[-1]) for w in inner[: 3 * len(last)]]),
        mi([(G(a)[-1], G(b)[0]) for a, b in j]),
        sum(a[-1] == "y" and b[:2] == "qo" for a, b in j)])


def neighbour_stats(pages):
    j = [p for rows in pages for r in rows for p in zip(r, r[1:])]
    return np.array([sum(a == b for a, b in j), sum(near(G(a), G(b)) for a, b in j)], float)


def measure(lines, vocabulary, rng, reps=20):
    rows = [x.words for x in lines if x.clean and len(x.words) >= 4]
    seen = line_stats(rows)
    null = np.array([line_stats([[r[i] for i in rng.permutation(len(r))] for r in rows]) for _ in range(reps)])
    inner = np.array([line_stats([[r[0], *[r[i] for i in rng.permutation(np.arange(1, len(r) - 1))], r[-1]] for r in rows])
                      for _ in range(reps)])
    out = {"line_first": seen[0] - null[:, 0].mean(), "line_last": seen[1] - null[:, 1].mean(),
           "edge_coupling": seen[2] - inner[:, 2].mean(), "y_qo": seen[3] / max(inner[:, 3].mean(), 1)}
    z = {"line_first": out["line_first"] / null[:, 0].std(), "line_last": out["line_last"] / null[:, 1].std(),
         "edge_coupling": out["edge_coupling"] / inner[:, 2].std(), "y_qo": (seen[3] - inner[:, 3].mean()) / (inner[:, 3].std() + 1e-9)}
    by = {}
    for x in lines:
        if x.clean:
            by.setdefault(x.page, []).append(x.words)
    pages = list(by.values())

    def page_shuffle(rs):
        flat = [w for r in rs for w in r]
        it = iter(rng.permutation(len(flat)))
        return [[flat[next(it)] for _ in r] for r in rs]
    seen = neighbour_stats(pages)
    null = np.array([neighbour_stats([page_shuffle(p) for p in pages]) for _ in range(reps)])
    for i, k in enumerate(("repeat_next", "near_next")):
        out[k], z[k] = seen[i] / null[:, i].mean(), (seen[i] - null[:, i].mean()) / null[:, i].std()
    openers = [x.words[0] for x in lines if x.start]
    rest = [w for x in lines for w in x.words[1:]]
    if openers:
        gallow = lambda ws: sum(w[0] in "tkpf" for w in ws) / len(ws)
        out["para_gallows"] = gallow(openers) / gallow(rest)
    every = words(lines)
    top = [w for w, _ in Counter(every).most_common(100)]
    counts = [Counter(w for r in p for w in r) for p in pages if sum(map(len, p)) >= 100]
    t = np.array([[c[w] for w in top] + [sum(c.values()) - sum(c[w] for w in top)] for c in counts], float)
    e = t.sum(1, keepdims=True) * t.sum(0) / t.sum()
    out["page_topic"] = float("nan") if len(t) < 3 else float(((t - e)**2 / e).sum() / ((t.shape[0] - 1) * (t.shape[1] - 1)))
    n = Counter(every[:30000])
    out["hapax_types"] = sum(c == 1 for c in n.values()) / len(n)
    out["new_words"] = sum(w not in vocabulary for w in every) / len(every)
    return {k: [float(v), float(z.get(k, np.nan))] for k, v in out.items()}


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    path = Path(__file__).parent / "results" / "r1_crypt_naibbe_gaps.json"
    rng, vocabulary = np.random.default_rng(3), set(words(voynich()))
    result = json.loads(path.read_text()) if path.exists() and sys.argv[1:] else {}
    for name in sys.argv[1:] or ("ZL", "IT", "ZL/B_stars_h3", "ZL/A_herbal_h1", "naibbe_pliny", "naibbe:it_dante", "naibbe:la_macer_herbal",
                 "euphonic:la_pliny", "timm1", "timm102", "v12", "v13"):
        result[name] = r = measure(load(name), vocabulary, rng)
        print(f"{name:24s}", " ".join(f"{k} {v:.3f}" + (f"({z:.0f})" if z == z else "") for k, (v, z) in r.items()), flush=True)
    save("r1_crypt_naibbe_gaps", result)
