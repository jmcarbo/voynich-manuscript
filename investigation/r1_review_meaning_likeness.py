"""Advocate-for-meaning check 3.

(a) prod-6: are neighbours more alike than same-page words only because short words sit next to
    short words? Short Voynich words are all within one edit of one another (ar/or/ol/al/dy...).
    Expected likeness is recomputed from same-page random pairs WITH THE SAME LENGTH PAIR
    (lengths capped at 7). Excess in points, page bootstrap 95% interval.
(b) prod-4 / codex-3 cost of the word-pick cipher (r1_review_meaning_wordpick): does its
    touching-glyph coupling survive line breaks if the plaintext runs on (continuous), and does it
    vanish if every line enciphers one verse line (Dante, line-wise)? Manuscript ratio about 0.04.
Run: python -m investigation.r1_review_meaning_likeness
"""
import random
from collections import Counter, defaultdict

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation.common import Line, natural, natural_text, save, tokens, voynich, words, wrap
from investigation.r1_prod_edges import as_segments, boundaries, carry
from investigation.r1_prod_vertical import edit
from investigation.r1_review_meaning_wordpick import book, wordpick


def likeness(lines, B=300, seed=3):
    rng = np.random.default_rng(seed)
    pages = defaultdict(list)
    for x in lines:
        pages[x.page].append(x)
    adj, base = [], []
    for p, ls in enumerate(pages.values()):
        flat = [w for x in ls for w in x.words[1:-1]]
        if len(flat) < 20:
            continue
        i, j = rng.integers(len(flat), size=(2, 8 * len(flat)))
        base += [(p, flat[a], flat[b]) for a, b in zip(i, j) if a != b]
        for x in ls:
            if x.clean:
                adj += [(p, s, t) for s, t in zip(x.words[1:-1], x.words[2:-1])]
    cap = lambda w: min(len(w), 7)
    da = edit([a for _, a, _ in adj], [b for *_, b in adj]) <= 1
    db = edit([a for _, a, _ in base], [b for *_, b in base]) <= 1
    cell = lambda a, b: (min(cap(a), cap(b)), max(cap(a), cap(b)))
    P = 1 + max(p for p, *_ in adj)
    pa = np.array([p for p, *_ in adj]); pb = np.array([p for p, *_ in base])
    ca = [cell(a, b) for _, a, b in adj]; cb = [cell(a, b) for _, a, b in base]
    keys = {k: i for i, k in enumerate(sorted(set(ca) | set(cb)))}
    ka = np.array([keys[k] for k in ca]); kb = np.array([keys[k] for k in cb])
    long_a = np.array([min(len(a), len(b)) >= 4 for _, a, b in adj])
    W = np.vstack([np.ones(P), rng.multinomial(P, np.ones(P) / P, B)])
    out = {}
    for tag, m in (("all", np.ones(len(adj), bool)), ("both>=4", long_a)):
        res = []
        for w in W:
            wa, wb = w[pa] * m, w[pb]
            rate = np.bincount(kb, wb * db, len(keys)) / np.maximum(np.bincount(kb, wb, len(keys)), 1e-9)
            obs = (wa * da).sum() / wa.sum()
            raw = (wb * db).sum() / wb.sum() if tag == "all" else (wb * db * (np.array([min(cap(a), cap(b)) >= 4 for _, a, b in base]))).sum() / (wb * np.array([min(cap(a), cap(b)) >= 4 for _, a, b in base])).sum()
            res.append((100 * (obs - raw), 100 * (obs - (wa * rate[ka]).sum() / wa.sum())))
        res = np.array(res)
        out[tag] = {"excess_raw": [round(float(res[0, 0]), 2), *np.percentile(res[1:, 0], [2.5, 97.5]).round(2).tolist()],
                    "excess_len_matched": [round(float(res[0, 1]), 2), *np.percentile(res[1:, 1], [2.5, 97.5]).round(2).tolist()],
                    "pairs": int(m.sum())}
    return out


def linewise_dante():
    first, last, cls = book()
    rows = [lib.latin_letters(x) for x in natural_text("it_dante").splitlines()]
    rows = [r for r in rows if 12 <= len(r) <= 60][:4000]
    allx = "".join(rows)
    rank = [x for x, _ in Counter(allx).most_common()]
    A = {x: first[i % len(first)] for i, x in enumerate(rank)}
    Z = {x: last[i % len(last)] for i, x in enumerate(rank)}
    rng = random.Random(4)
    out = []
    for i, r in enumerate(rows):
        r = r + (rng.choice(r) if len(r) % 2 else "")
        ws = []
        for a, b in zip(r[0::2], r[1::2]):
            k = (A[a], Z[b]) if (A[a], Z[b]) in cls else (A[a], "y")
            ws.append(rng.choices(list(cls[k]), list(cls[k].values()))[0])
        out.append(Line(f"p{i // 30}", i // 30, ws, False, False, {"Q": str(i // 300), "L": None, "H": None}))
    return as_segments(out)


if __name__ == "__main__":
    res = {}
    for name, lines in (("ZL", voynich("ZL")), ("IT", voynich("IT")), ("E3s:it_dante", wordpick(natural_text("it_dante"), True)[0]),
                        ("la_vulgate_nt", natural("la_vulgate_nt")), ("it_dante", natural("it_dante")), ("tl_nt", natural("tl_nt")),
                        ("mi_nt", natural("mi_nt")), ("naibbe:la_pliny", lib.mask_like(lib.corpus("naibbe:la_pliny")))):
        res[name] = {"likeness": likeness(lines)}
        print(name, res[name], flush=True)
    for name, segs in (("E3:it_dante continuous", as_segments(wordpick(natural_text("it_dante"), False)[0])),
                       ("E3:it_dante line-wise verse", linewise_dante()), ("ZL", as_segments(voynich("ZL")))):
        k = carry(boundaries(segs))
        res.setdefault(name, {})["carry"] = {"interior": k["interior"], "break_ratio": k["break_ratio"]}
        print(name, res[name]["carry"], flush=True)
    save("r1_review_meaning_likeness", res)
