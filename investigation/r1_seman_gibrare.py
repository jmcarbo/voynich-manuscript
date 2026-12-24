"""Rare-pair burstiness of human gibberish, on equal footing with readable text and the manuscript.

G predicts what volunteers show. Each volunteer text (Gaskell and Bowern 2022) is cut into 84-token
pages. Every other stream is cut into the same 36 text lengths first, so 'twice in the text' means
the same thing. Pooled ratio of observed to expected same-page pairs (exact, and one edit apart).
Permutation: tokens shuffled within each text. N high; G unknown until measured.
"""
from investigation.r1_seman_rarepairs import *


def pooled(texts):
    o = e = no = ne = 0
    for t in texts:
        P = [t[i:i + 84] for i in range(0, len(t) - 40, 84)]
        if len(P) < 2: continue
        r = R(P, 2); n = np.array([len(p) for p in P]); N = n.sum(); ch = (n * (n - 1)).sum() / (N * (N - 1))
        o += r["same"]; e += r["twice"] * ch; no += r["near_same"]; ne += r["near_pairs"] * ch
    return round(o / e, 2), round(no / ne, 2), int(o), int(no)


if __name__ == "__main__":
    G = [[w for x in L for w in x] for L in gibberish().values()]; sz = [len(t) for t in G]; res = {}
    def cut(ws, gap):
        out, i = [], 0
        for n in sz:
            if i + n > len(ws): i = 0
            out.append(ws[i:i + n]); i += n + gap
        return out
    res["human gibberish"] = pooled(G); bs = [pooled([G[i] for i in rng.integers(0, len(G), len(G))])[:2] for _ in range(100)]; res["human gibberish 95%"] = np.percentile(bs, [2.5, 97.5], 0).round(2).tolist()
    for ed in ("ZL", "IT"):
        for s, w in {"HerbalA/1": dict(L="A", H="1", I="H"), "Stars/3": dict(L="B", H="3", I="S"), "Bio/2": dict(L="B", H="2", I="B")}.items(): res[f"{ed} {s}"] = pooled(cut(words(voynich(ed, **w)), 0))
    nat = {n: pooled(cut(tokens(natural_text(n)), 0)) for n in natural_names()}; res["natural"] = nat; res |= {g: pooled(cut(words(generated(g)), 0)) for g in generated_names()}
    for k, v in res.items():
        if k != "natural": print(k, v)
    a = sorted((v[0], v[1], k) for k, v in nat.items()); print("natural sorted by exact:", a); print("volunteer lengths", min(sz), int(np.median(sz)), max(sz), sum(sz))
    save("r1_seman_gibrare", res)
