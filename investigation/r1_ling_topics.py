"""Do paragraphs have topics? A step in shared vocabulary AT the paragraph boundary.

Copying from nearby lines and topical language both make words bursty. They differ at a paragraph
boundary: for two lines the same number of lines apart on the same page, language whose paragraphs
are entries (recipes, remedies, stars) shares more words when both lie in ONE paragraph than when a
boundary falls between them. A copyist looking at nearby lines has no such step.

Statistic: matches observed between inner lines (never a paragraph's first line) of one paragraph,
over matches expected from all line pairs of the same page at the same line distance (1-8). Kinds
of match: exact word; exact word outside the 15 commonest; exact word weighted by squared idf twice
over (idf); words used 2-20 times (low); look-alike (edit distance 1). The kind with most power on
the topical controls was to be chosen BEFORE looking at the manuscript (run with "controls").
Frame "all" uses every page: strata are pages, so section, hand and variety cannot confound it.
Null: on each page the order of paragraph lengths is shuffled 1,000 times, so boundaries move but
the text, the page and all distances stay. First lines are masked at their true places throughout.

PREDICTIONS. N/K with topical paragraphs: ratio > 1. N with continuous prose, or paragraphs that do
not match topics (the "poured" controls): 1. S, T, G: 1. C letter-level cipher: near 1 even when
the plaintext is topical (tested: Naibbe over the same entries), so a null result speaks to N, not C.

Also decay = match rate one or two lines apart / five to eight apart, same page. S: > 1.
"""
import random
import re
import sys

import numpy as np

from investigation import r1_ling_corpora as X
from investigation.common import GRESHKO, Line, generated, natural_text, save, tokens, voynich, words, wrap
from investigation.r1_ling_tokens import EVA, FRAMES, edit1


def aligned(ents, frame, rng=None):
    """Entry k fills paragraph k (surplus dropped; short entries are topped up by skipping them)."""
    paras, out = {}, []
    for x in frame:
        paras.setdefault(x.para, []).append(x)
    ents = iter(ents)
    for ls in paras.values():
        need = sum(len(x.words) for x in ls)
        e = next((e for e in ents if len(e) >= need * 0.8), None)
        if e is None:
            break
        i = 0
        for x in ls:
            w = e[i:i + len(x.words)]; i += len(x.words)
            if w:
                out.append(Line(x.page, x.para, w, x.start, x.end, x.meta))
    return out


def naibbe_entries(ents):
    import importlib.util, os
    here = os.getcwd(); os.chdir(GRESHKO)
    X_csv()
    try:
        spec = importlib.util.spec_from_file_location("naibbe_mod2", GRESHKO / "naibbe.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally:
        os.chdir(here)
    random.seed(5)
    return [m.encrypt_naibbe(re.sub("[^a-z]", "", m.clean_line(" ".join(e))), m.naibbe_tables, m.placeholder_to_glyph, use_78=False) for e in ents]


def X_csv():
    import csv, types
    def read_csv(path):
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        return {k: [x[k] for x in rows] for k in rows[0]}
    sys.modules.setdefault("pandas", types.SimpleNamespace(read_csv=read_csv))


def corpora(frame, controls_only=False):
    where = FRAMES.get(frame, {})
    fr = voynich("ZL", **where); n = len(words(fr))
    if not controls_only:
        yield "ZL", "vms", fr
        yield "IT", "vms", voynich("IT", **where)
    for k in ("la_macer", "it_artusi", "en_culpeper", "la_apicius"):
        yield f"{k} entries", "topical", aligned(X.entries(k), fr)
    for k in ("la_macer", "it_artusi", "la_apicius"):
        yield f"naibbe({k} entries)", "topical cipher", aligned(naibbe_entries(X.entries(k)[:400]), fr)
    for k in ("la_pliny", "it_dante", "la_vulgate_nt", "en_culpeper_herbal", "de_herbarium", "ar_avicenna", "la_macer_herbal"):
        yield f"{k} poured", "poured", wrap(tokens(natural_text(k))[:2 * n], fr)
    for k in ("v12", "v13"):
        yield k, "free", [x for x in generated(k) if all(x.meta.get(a) == c for a, c in where.items())]
    yield "timm_paper", "free", wrap(words(generated("timm")), fr)
    for k in ("timm_s7", "timm_s101", "timm_s55pos", "timm_s8pos"):
        yield k, "free", wrap(X.extra(k), fr)


def analyse(lines, eva, rng, B=500, D=8):
    toks = [X.glyphs(w) if eva else w for x in lines for w in x.words]
    types, t = np.unique(np.array(toks, dtype=str), return_inverse=True)
    V = len(types); L = len(lines)
    row = np.repeat(np.arange(L), [len(x.words) for x in lines])
    M = np.zeros((L, V), np.float32); np.add.at(M, (row, t), 1)
    top = np.argsort(-M.sum(0))[:15]
    mid = M.copy(); mid[:, top] = 0
    E = edit1([str(x) for x in types])
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (V, V)); A = (A + A.T).tocsr()
    c = M.sum(0); idf = np.log(c.sum() / c)
    low = M * ((c >= 2) & (c <= 20)); w2 = M * idf ** 2
    S = {"exact": M @ M.T, "rare": mid @ mid.T, "idf": w2 @ w2.T, "low": low @ low.T, "alike": np.asarray((A @ M.T).T @ M.T)}
    n = M.sum(1)
    page = np.unique([x.page for x in lines], return_inverse=True)[1]
    para = np.array([x.para for x in lines]); first = np.array([x.start for x in lines])
    i, j = np.triu_indices(L, 1)
    ok = (page[i] == page[j]) & (j - i <= D) & ~first[i] & ~first[j]
    i, j = i[ok], j[ok]
    d, w = j - i, n[i] * n[j]
    cell = page[i] * (D + 1) + d
    K = cell.max() + 1
    W = np.bincount(cell, w, K)
    # paragraph lengths by page
    runs = []
    for p in dict.fromkeys(page):
        q = para[page == p]
        runs.append((np.nonzero(page == p)[0], np.unique(q, return_counts=True)[1]))
    def labels(shuffle):
        lab = np.empty(L, int); b = 0
        for idx, c in runs:
            c = rng.permutation(c) if shuffle else c
            lab[idx] = b + np.repeat(np.arange(len(c)), c); b += len(c)
        return lab
    G = [labels(False)] + [labels(True) for _ in range(B)]
    assert ((G[0][i] == G[0][j]) == (para[i] == para[j])).all()
    out = {"lines": L, "pairs_same": int((para[i] == para[j]).sum())}
    same = np.array([g[i] == g[j] for g in G])
    for k, m in S.items():
        v = m[i, j].astype(float)
        rate = np.bincount(cell, v, K) / np.maximum(W, 1e-9)
        ex = rate[cell] * w
        r = (same * v).sum(1) / (same * ex).sum(1)
        out[k] = float(r[0]); out[f"null_{k}"] = float(r[1:].mean()); out[f"sd_{k}"] = float(r[1:].std())
        z = (r[1:] - r[1:].mean()) / r[1:].std()
        out[f"z_{k}"] = float((r[0] - r[1:].mean()) / r[1:].std()); out[f"p_{k}"] = float((1 + (r[1:] >= r[0]).sum()) / (B + 1))
        pw = np.bincount(page[i], v) / np.bincount(page[i], w)
        e = pw[page[i]] * w
        near, far = d <= 2, d >= 5
        out[f"decay_{k}"] = float((v[near].sum() / e[near].sum()) / (v[far].sum() / e[far].sum()))
    return out


if __name__ == "__main__":
    frame = sys.argv[1] if len(sys.argv) > 1 else "S"
    rng = np.random.default_rng(3)
    res = {}
    show = ["lines", "pairs_same", "exact", "z_exact", "rare", "z_rare", "idf", "sd_idf", "z_idf", "low", "sd_low", "z_low", "p_low", "alike", "z_alike", "decay_exact", "decay_low", "decay_alike"]
    only = "controls" in sys.argv
    print("name".ljust(30), *[s[:9].rjust(9) for s in show])
    for name, kind, lines in corpora(frame, only):
        r = analyse(lines, name.startswith(EVA), rng); r["kind"] = kind; res[name] = r
        print(name.ljust(30), *[(f"{r[s]:9.3f}" if isinstance(r[s], float) else str(r[s]).rjust(9)) for s in show], flush=True)
    if not only:
        save(f"r1_ling_topics_{frame}", res)
