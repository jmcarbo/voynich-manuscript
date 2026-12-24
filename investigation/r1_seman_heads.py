"""Are the first words of herbal pages plant names?

A plant name placed first is (i) unlike other first words, (ii) not a common word in disguise,
(iii) seldom shared between plants, yet (iv) repeated later in its own entry or on the pages
that cite the plant. N,K: i-iv. C homophonic: i,iii without iv. S: a decorated first word whose
remainder seeds copies, so iv holds by form but ii fails. T,G: ii fails, iv absent.
Tests on Herbal A (hand 1) and Herbal B (hand 2):
 H1 share of page-first words found nowhere else, against first words of later paragraphs, other
    line-first words and mid-line words, the last three re-sampled to the same word lengths.
 H2 share whose form minus its first glyph is itself a word of the running text; the same operation
    on mid-line words of equal length is the baseline.
 H3 recurrence of the first word (exact, one edit, or with the first glyph removed) in the REST of
    its page against the other pages; page permutation.
Macer: true headings and true first words, one plant per page, same page lengths.
"""
from collections import Counter

from investigation.r1_seman_labels import *


def strip(w): return w[1:] if len(w) > 3 else w


def study(pages, others, reps=1000):
    """pages: [(first word, later-paragraph first words, line-first words, mid words, rest tokens)]; others: Counter of whole corpus"""
    first = [p[0] for p in pages]; pools = {"later_para_first": [w for p in pages for w in p[1]], "line_first": [w for p in pages for w in p[2]], "mid": [w for p in pages for w in p[3]]}
    uniq = lambda ws: float(np.mean([others[w] <= 1 for w in ws])); inlex = lambda ws: float(np.mean([others[strip(w)] >= 2 for w in ws]))
    out = {"n": len(first), "first": {"unique": round(uniq(first), 2), "stripped_is_word": round(inlex(first), 2), "len": round(float(np.mean([len(w) for w in first])), 2)}}
    for k, pool in pools.items():
        by = defaultdict(list)
        for w in pool: by[min(len(w), 9)].append(w)
        if not pool: continue
        def draw():
            return [ (lambda c: c[rng.integers(len(c))])(by.get(min(len(w), 9)) or pool) for w in first]
        S = [draw() for _ in range(300)]
        out[k] = {"unique": [round(float(np.mean([uniq(s) for s in S])), 2), round(float(np.std([uniq(s) for s in S])), 2)], "stripped_is_word": [round(float(np.mean([inlex(s) for s in S])), 2), round(float(np.std([inlex(s) for s in S])), 2)], "pool": len(pool)}
    lab = {i: [w] for i, w in enumerate(first) if len(w) >= 4}; text = {i: p[4] for i, p in enumerate(pages) if p[4]}
    for name, m in {"exact": lambda a, b: a == b, "one_edit": ed1, "stripped_exact": lambda a, b: strip(a) == b, "stripped_one_edit": lambda a, b: ed1(strip(a), b),
                    "stem": lambda a, b: a[:max(4, len(a) - 3)] == b[:max(4, len(a) - 3)]}.items():
        r = own_page(lab, text, m, reps); out["H3 " + name] = {"own_hits": round(r["hit"]["own"], 3), "other_page_hits": r["hit"]["null"], "ratio": r["hit"]["ratio"], "p": r["hit"]["p"]}
    return out


def build(lines):
    d = OrderedDict()
    for x in lines: d.setdefault(x.page, []).append(x)
    P = []
    for ls in d.values():
        P.append((ls[0].words[0], [x.words[0] for x in ls[1:] if x.start], [x.words[0] for x in ls[1:] if not x.start],
                  [w for x in ls for w in x.words[1:-1]], [w for i, x in enumerate(ls) for w in (x.words[1:] if i == 0 else x.words)]))
    return P


if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        c = Counter(words(voynich(ed)))
        res[f"{ed} HerbalA/1"] = study(build(voynich(ed, L="A", H="1", I="H")), c)
        res[f"{ed} HerbalB/2"] = study(build(voynich(ed, L="B", H="2", I="H")), c)
    sizes = [len(p[4]) for p in build(voynich("ZL", L="A", H="1", I="H"))]
    M = list(macer().items()); allm = Counter(tokens(natural_text("la_macer_herbal")))
    for head in (True, False):
        P = []
        for (t, b), n in zip(M, sizes):
            b = tokens(b); w = tokens(t)[0] if head else b[0]; rest = (b if head else b[1:])[:n]
            P.append((w, [], [], rest, rest))
        c = allm.copy(); 
        if head: c.update(p[0] for p in P)
        res["MSG macer " + ("heading as first word" if head else "real first word")] = study(P, c)
    ok = {x.page for x in voynich("ZL", L="A", H="1", I="H")}
    for g in generated_names(): G = generated(g); res[("MSG " if "naibbe" in g else "NONE ") + g] = study(build([x for x in G if x.page in ok]), Counter(words(G)))
    for k, v in res.items(): print(k); [print("    ", a, b) for a, b in v.items()]
    save("r1_seman_heads", res)
