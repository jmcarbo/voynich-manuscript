"""Power check: would these tests SEE word order if it were there, written in Voynichese shapes?

A one-to-one code book (K, or a word-for-word nomenclator, C) replaces each word of a real text by
a manuscript word type of matching frequency rank, so shapes, junction classes and vocabulary are
the manuscript's own while the order is real language. Also a homophonic code book in which each of
the 300 commonest words has h = 3 or 6 code words used at random, and a code book over SHUFFLED
text (page and line kept: topics, no order).

PREDICTIONS. If the residual-order test has power inside this vocabulary, code books give
coll_J2 > 1 and dgain2 > 0 at the languages' level, homophones keep coll_J2 high (both sides of the
ratio fall together) but lower dgain2, and the shuffled code book gives 1 and 0. Then the
manuscript's own values (about 1.06 and 0.06) mean absence of word order, not blindness.
rep1: code books inherit the avoidance of repeats (< 1).
"""
import sys

import numpy as np

from investigation import r1_ling_corpora as X
from investigation.common import Line, natural_text, save, tokens, voynich, words, wrap
from investigation.r1_ling_order import heldout, prepare, residual
from investigation.r1_ling_tokens import FRAMES, block_perm, codes


def codebook(text, source, h, rng):
    """text: list of tokens. Code words: manuscript types ordered by frequency; spelled in EVA."""
    ct, cn = np.unique(text, return_counts=True)
    vt, vn = np.unique(source, return_counts=True)
    ct = ct[np.argsort(-cn, kind="stable")]
    vt = vt[np.lexsort((rng.random(len(vt)), -vn))]
    k, book = 0, {}
    for r, w in enumerate(ct):
        m = h if r < 300 else 1
        book[w] = [vt[(k + j) % len(vt)] for j in range(m)]; k += m
    return [book[w][rng.integers(len(book[w]))] for w in text]


if __name__ == "__main__":
    frame = sys.argv[1] if len(sys.argv) > 1 else "BB"
    rng = np.random.default_rng(99)
    fr = voynich("ZL", **FRAMES[frame]); n = len(words(fr)); source = words(voynich("ZL"))
    res = {}
    print(f"{'name':34}{'rep1':>6}{'coll_J2':>8}{'sd':>6}{'z':>6}{'rep_J2':>8}{'dgain1':>8}{'dgain2':>8}")

    def run(name, lines):
        types, t, line, page, clean, pos = d = prepare(lines, True)
        r, near, i = residual(*d, rng, B=40)
        h = heldout(types, t, page, near, i, rng)
        g0 = codes(page, pos)
        base = [heldout(types, t[block_perm(g0, rng)], page, near, i, rng) for _ in range(2)]
        for c in ("gain1", "gain2"):
            r["d" + c] = h[c] - float(np.mean([b[c] for b in base]))
        P = page.max() + 1; M = np.zeros((len(types), P)); np.add.at(M, (t, page), 1); q = M.sum(0)
        r["rep1"] = float((t[i] == t[i + 1]).sum() / ((M * (M - 1)).sum(0) / np.maximum(q * (q - 1), 1))[page[i]].sum())
        res[name] = r
        print(f"{name:34}{r['rep1']:6.2f}{r['coll_J2']:8.3f}{r['sd_coll_J2']:6.3f}{r['z_coll_J2']:6.1f}{r['rep_J2']:8.3f}{r['dgain1']:8.3f}{r['dgain2']:8.3f}", flush=True)

    run("manuscript", fr)
    for k in ("la_vulgate_nt", "la_pliny", "en_culpeper_herbal", "it_artusi_recipes", "ar_avicenna"):
        text = tokens(natural_text(k))[:2 * n]
        for h in (1, 3, 6):
            run(f"code book h={h} {k}", wrap(codebook(text, source, h, rng), fr))
        base = wrap(codebook(text, source, 1, rng), fr)
        w = np.array(words(base), dtype=object)
        lab = np.repeat([x.para for x in base], [len(x.words) for x in base])
        w = w[block_perm(np.unique(lab, return_inverse=True)[1], rng)]
        j, out = 0, []
        for x in base:
            out.append(Line(x.page, x.para, list(w[j:j + len(x.words)]), x.start, x.end, x.meta)); j += len(x.words)
        run(f"  shuffled in paragraph {k}", out)
    save(f"r1_ling_codebook_{frame}", res)
