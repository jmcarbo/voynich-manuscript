"""Round 3: ciphertext-only decoding attacks with KNOWN POWER on three hand-workable cipher classes.

Classes (all one plaintext letter, or a folded letter pair, per token; one key for the whole frame):
 (a) dsum  differential glyph-sum: class(w) = sum of glyph-unit numbers mod n; letter = class(w_i) - class(w_{i-1}).
 (b) feature homophonic: letter = key(cell), cell = (first glyph, last glyph) [AZ], (first, last, gallows) [AZG]
     or (last glyph, length bin) [ZL]. Every word of a cell is a homophone of its letter.
 (c) fold  folded edge stream: letter pair -> (4 first-glyph classes, 2 last-glyph classes), about 3 bits/token.
Positive controls: the contest generator (r2_contest_lib) at the manuscript's fitted no-message habits, with the
class table injected (the writer keeps every freedom the class leaves), Currier B frame (hands 2-3) and Herbal A
frame (hand 1). Plaintexts: Vulgate NT (la), Dante (it), Luther NT (de); the attacker's models are trained on
OTHER texts (Pliny; Alberti + Artusi; a German herbal). Errors: 20% unmarked nulls (rate 0.8), or 10% / 25% of
tokens replaced by random tokens of the same text. Sizes: prefixes of 20000 / 7000 / 2000 tokens.
Nulls (no message), same size and the same attack effort: contest generator without message (3 seeds in B,
2 in A), v12, v13 (fitted, aligned to the manuscript's lines), the manuscript with words shuffled within lines
(2 seeds), timm (only where it is long enough). naibbe (a message, another cipher family) is reported apart.
Attack effort: (b) 3 attacker alphabets (AZ, AZG, AZL; AZL refines ZL) x 3 language models = 9 cells;
(c) 3 folded models; (a) beam over glyph numbers for every modulus in MODULI, then a trigram letter solve with
3 models. Positive controls get only their true model (and true n in (a)): a conservative handicap.

PREDICTIONS (written before any manuscript run): (b) positives detected and read (>60% letters) at 20000 and 7000
tokens, perhaps not at 2000; manuscript inside the null range. (c) weak power: folded alphabets are small and
the edge habits (Rule 1) mimic letter bigrams; expect the attack to fail at 2000 and maybe at 7000. (a) unknown:
if the staged beam recovers the key on positives at 20000, the manuscript will sit in the null range.
DECISION RULE (per frame, size N, attack cell): tau = max(null scores) + 2 sd(null scores).
 positive detected: its score > tau in at least one of its cells. Power(class, N, error) = share detected.
 manuscript: LEAD if ZL or IT > tau in any cell; NULL-LIKE if inside [min - 2 sd, tau] everywhere; BELOW otherwise.
 A class is EXCLUDED at (frame, N, error) only if power = 1 there and neither ZL nor IT is a lead.
 False-alarm check: each null against tau from the other nulls (leave-one-out), same any-cell rule.
Run: python -m investigation.r3_attack_run gen | b | c | a
"""
import json
import sys
import time
import zlib

import numpy as np

import investigation.r2_contest_run as CR
import investigation.r3_attack_lib as A
from investigation.common import generated, save, voynich, words

POS = {"B": [(d, l, r, s) for d in ("AZ", "AZG", "ZL", "fold", "dsum") for (l, r, s) in (("la", 1.0, 1), ("it", 1.0, 1), ("de", 1.0, 1), ("la", 0.8, 2))],
       "A": [(d, "la", 1.0, 1) for d in ("AZ", "fold", "dsum")]}
SIZES = {"B": (18900, 7000, 2000), "A": (7000, 2000)}
ERR = (0.1, 0.25)
WHERE = {"B": dict(L="B"), "A": dict(L="A", I="H")}
NULLS = ["gen_none1", "gen_none2", "gen_none3", "v12", "v13", "shuf1", "shuf2", "timm"]
MS = ["ms_ZL", "ms_IT"]
OTHER = ["naibbe"]
LANG = ("la", "it", "de")


def clean(ws):
    return [w for w in ws if w.isascii() and w.isalpha() and w.islower()]


def gen():
    import json as js
    th0 = js.load(open(A.Path(__file__).parent / "results" / "r2_contest.json"))
    for fr in ("B", "A"):
        t0 = time.time(); C = CR.corpus(fr); theta = np.array([th0[fr]["manuscript"]["cells"]["none"]["theta"][p] for p in A.CL.PARAMS])
        print(fr, "corpus", C.N, "tokens", round(time.time() - t0, 1), "s", flush=True)
        st = {}
        A.glib()
        for d, l, r, s in POS[fr]:
            o = A.positive(C, theta, d, l, r, s); st[f"{d}|{l}|{r}"] = o
            print(fr, d, l, r, "reader_acc", round(o["reader_acc"], 3), "carried", round(float(np.mean(np.array(o["truth"]) >= 0)), 3), flush=True)
        for s in (1, 2, 3)[: 3 if fr == "B" else 2]:
            w, _ = C.generate(theta, None, 0.0, 500 + s); st[f"gen_none{s}"] = dict(tokens=[C.types[x] for x in w])
        lines = {ed: voynich(ed, **WHERE[fr]) for ed in ("ZL", "IT")}
        for ed in ("ZL", "IT"):
            st[f"ms_{ed}"] = dict(tokens=clean(words(lines[ed])))
        for nm in ("v12", "v13"):
            st[nm] = dict(tokens=clean(words([x for x in generated(nm) if all(x.meta.get(k) == v for k, v in WHERE[fr].items())])))
        for s in (1, 2):
            rng = np.random.default_rng(s); t = []
            for x in lines["ZL"]:
                ws = clean(x.words); t += [ws[i] for i in rng.permutation(len(ws))]
            st[f"shuf{s}"] = dict(tokens=t)
        st["timm"] = dict(tokens=clean(words(generated("timm"))))
        st["naibbe"] = dict(tokens=clean(words(generated("naibbe_pliny"))))
        print(fr, {k: len(v["tokens"]) for k, v in st.items()}, flush=True)
        (A.SP / f"streams_{fr}.json").write_text(json.dumps(st))


def load(fr):
    return json.loads((A.SP / f"streams_{fr}.json").read_text())


def texts(fr, N, st):
    """(name, tokens, truth, meta) for every text long enough for N"""
    out = []
    for d, l, r, s in POS[fr]:
        o = st[f"{d}|{l}|{r}"]
        if len(o["tokens"]) >= N:
            out.append((f"pos|{d}|{l}|r{r}|e0", o["tokens"][:N], o["truth"][:N], o))
            if l == "la" and r == 1.0 and N == SIZES[fr][0]:
                for e in ERR:
                    t, tr = A.corrupt(o["tokens"], o["truth"], e, 77)
                    out.append((f"pos|{d}|{l}|r{r}|e{e}", t[:N], tr[:N], o))
    for k in NULLS + MS + OTHER:
        if k in st and len(st[k]["tokens"]) >= N:
            out.append((k, st[k]["tokens"][:N], None, None))
    return out


def judge(scores, cells_of):
    """scores: name -> {cell: score}. Apply the pre-set rule."""
    nulls = [k for k in scores if k in NULLS]
    tau, lo = {}, {}
    for c in cells_of:
        v = np.array([scores[k][c] for k in nulls if c in scores[k]])
        tau[c] = float(v.max() + 2 * v.std(ddof=1)); lo[c] = float(v.min() - 2 * v.std(ddof=1))
    verdict = {}
    for k, sc in scores.items():
        hit = [c for c in sc if sc[c] > tau[c]]
        below = [c for c in sc if sc[c] < lo[c]]
        verdict[k] = "detected/lead" if hit else ("below" if below else "null-like")
    fa = 0
    for k in nulls:  # leave-one-out
        others = [j for j in nulls if j != k]
        t = {c: max(scores[j][c] for j in others) + 2 * np.std([scores[j][c] for j in others], ddof=1) for c in cells_of}
        fa += any(scores[k][c] > t[c] for c in scores[k])
    return dict(tau={c: round(v, 4) for c, v in tau.items()}, lo={c: round(v, 4) for c, v in lo.items()}, verdict=verdict, loo_false_alarms=f"{fa}/{len(nulls)}")


def part_b():
    res = {}
    for fr in ("B", "A"):
        st = load(fr)
        for N in SIZES[fr]:
            scores, acc, t0 = {}, {}, time.time()
            for name, tok, tr, o in texts(fr, N, st):
                if name.startswith("pos") and name.split("|")[1] not in ("AZ", "AZG", "ZL"):
                    continue
                langs = (name.split("|")[2],) if name.startswith("pos") else LANG
                sc = {}
                for part in ("AZ", "AZG", "AZL"):
                    cl = A.cells(tok, part)
                    for l in langs:
                        s, g = A.solve(cl, A.lm(l), seed=zlib.crc32(f'{name}{part}{l}'.encode()) % 1000)
                        sc[f"{part}|{l}"] = round(s, 4)
                        if tr is not None:
                            t = np.array(tr); ok = t >= 0; acc[f"{name}|{part}"] = round(float(np.mean(g[cl][ok] == t[ok])), 3)
                scores[name] = sc
            cellsall = [f"{p}|{l}" for p in ("AZ", "AZG", "AZL") for l in LANG]
            J = judge(scores, cellsall)
            res[f"{fr}|{N}"] = dict(scores=scores, decode_acc=acc, **J, sec=round(time.time() - t0, 1))
            print(fr, N, round(time.time() - t0, 1), "s", J["verdict"], J["loo_false_alarms"], flush=True)
            print("  acc", acc, flush=True)
    save("r3_attack_b", res)


def part_c():
    res = {}
    for fr in ("B", "A"):
        st = load(fr)
        for N in SIZES[fr]:
            scores, acc, t0 = {}, {}, time.time()
            for name, tok, tr, o in texts(fr, N, st):
                if name.startswith("pos") and name.split("|")[1] != "fold":
                    continue
                langs = (name.split("|")[2],) if name.startswith("pos") else LANG
                s_, lo, hi, K = A.edge_stream(tok); sc = {}
                for l in langs:
                    s, g = A.solve(s_, A.lm(l, folded=True), lo, hi, sweeps=80, restarts=4, seed=zlib.crc32(f'{name}{l}'.encode()) % 1000)
                    sc[l] = round(s, 4)
                    if tr is not None:  # class recovery up to labels, on carried tokens
                        import itertools
                        t = np.array(o["truth_cls"][:N]); ok = np.array(tr) >= 0
                        da, dz = g[s_[0::2]], g[s_[1::2]] - 4; ta, tz = t // 2, t % 2
                        ba = max(np.mean([p[x] == y for x, y in zip(da[ok], ta[ok])]) for p in itertools.permutations(range(4)))
                        bz = max(np.mean(dz[ok] == tz[ok]), np.mean(dz[ok] != tz[ok]))
                        acc[name] = dict(first=round(float(ba), 3), last=round(float(bz), 3))
                scores[name] = sc
            J = judge(scores, list(LANG))
            res[f"{fr}|{N}"] = dict(scores=scores, class_acc=acc, **J, sec=round(time.time() - t0, 1))
            print(fr, N, round(time.time() - t0, 1), "s", J["verdict"], J["loo_false_alarms"], acc, flush=True)
    save("r3_attack_c", res)


MODULI = (21, 22, 23, 24, 25, 26)


def part_a():
    res = {}; ntrue = {l: A.lm(l)["n"] for l in LANG}
    print("alphabet sizes", ntrue, flush=True)
    for fr in ("B", "A"):
        st = load(fr)
        for N in SIZES[fr]:
            scores, info, t0 = {}, {}, time.time()
            for name, tok, tr, o in texts(fr, N, st):
                if name.startswith("pos") and name.split("|")[1] != "dsum":
                    continue
                pos = name.startswith("pos")
                ns = (ntrue[name.split("|")[2]],) if pos else MODULI
                best = None; sc = {}
                for n in ns:
                    r = A.dsum_beam(tok, n); sc[f"n{n}"] = round(r["J"], 4)
                    if best is None or r["J"] > best["J"]:
                        best = r
                d, idx = A.dstream(best)
                langs = (name.split("|")[2],) if pos else LANG
                lmsc = {}
                for l in langs:
                    s, g = A.solve(d, A.lm(l), sweeps=150, restarts=6, seed=5)
                    lmsc[l] = round(s, 4)
                    if pos:
                        t = np.array(tr)[idx]; ok = t >= 0
                        info[name] = dict(decode_acc=round(float(np.mean(g[d][ok] == t[ok])), 3), J_true_key=round(A.J_of(tok, o["key"], best["n"]), 4),
                                          J_found=round(best["J"], 4), Hc=round(best["Hc"], 3), Hd=round(best["Hd"], 3))
                scores[name] = dict(J=round(best["J"], 4), **{f"lm_{l}": v for l, v in lmsc.items()})
                info.setdefault(name, {}).update(J_by_n=sc, n_best=best["n"], Hc=round(best["Hc"], 3), Hd=round(best["Hd"], 3))
                print(" ", fr, N, name, scores[name], info.get(name, {}).get("decode_acc"), round(time.time() - t0, 1), flush=True)
            JJ = judge({k: {"J": v["J"]} for k, v in scores.items()}, ["J"])
            res[f"{fr}|{N}"] = dict(scores=scores, info=info, **JJ, sec=round(time.time() - t0, 1))
            print(fr, N, JJ["verdict"], JJ["loo_false_alarms"], flush=True)
    save("r3_attack_a", res)


if __name__ == "__main__":
    dict(gen=gen, b=part_b, c=part_c, a=part_a)[sys.argv[1]]()
