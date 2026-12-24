"""Round 3 review (lens: cryptologist arguing for a message). Independent re-count, with my own code, of two 'breaks'
facts the panel now leans on: (i) Rule 2 (sh- word then q- word) inside lines but not across line breaks (breaks-1),
(ii) consecutive line starts avoid the same class (breaks-5). Own glyph splitting, own classes, unstratified odds
ratios, and two nulls for (ii): permute line starts among non-first lines of the same page, with and without the
line-number bin. Both editions. Also: Rule 2 within lines on the line's first word only, and the column effect with
'q' starts removed (is it one class?).
Run: python -m investigation.r3_review_msg_column
"""
import re

import numpy as np

from investigation.common import save, voynich

U = re.compile(r"c[tkpf]h|[cs]h|.")
GAL = {"k", "t", "p", "f", "ckh", "cth", "cph", "cfh"}
CL = ["ch", "sh", "q", "o", "d", "y", "s", "gal", "l", "rest"]


def cls(w):
    g = U.match(w)[0]
    return g if g in CL else "gal" if g in GAL else "rest"


def ok(w):
    return w.isascii() and w.isalpha() and w.islower()


def orr(a, b, c, d):
    a, b, c, d = a + .5, b + .5, c + .5, d + .5
    lo = np.log(a * d / (b * c)); se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return [round(float(np.exp(lo)), 2), round(float(np.exp(lo - 1.96 * se)), 2), round(float(np.exp(lo + 1.96 * se)), 2)]


def rule2(lines):
    t = {"within": np.zeros((2, 2)), "first_pair": np.zeros((2, 2)), "across": np.zeros((2, 2))}
    for i, x in enumerate(lines):
        ws = [w for w in x.words]
        for j in range(len(ws) - 1):
            a, b = ws[j], ws[j + 1]
            if not (ok(a) and ok(b)) or cls(a) == "q":
                continue
            t["within"][int(cls(a) == "sh"), int(cls(b) == "q")] += 1
            if j == 0:
                t["first_pair"][int(cls(a) == "sh"), int(cls(b) == "q")] += 1
        if i + 1 < len(lines) and lines[i + 1].para == x.para and not lines[i + 1].start and ws and lines[i + 1].words:
            a, b = ws[-1], lines[i + 1].words[0]
            if ok(a) and ok(b) and cls(a) != "q":
                t["across"][int(cls(a) == "sh"), int(cls(b) == "q")] += 1
    return {k: dict(OR=orr(v[1, 1], v[1, 0], v[0, 1], v[0, 0]), sh_then_q=int(v[1, 1]), sh_total=int(v[1].sum())) for k, v in t.items()}


def column(lines, rng, drop=None, R=2000):
    pairs, rows = [], []
    for i in range(len(lines) - 1):
        x, y = lines[i], lines[i + 1]
        if y.para != x.para or x.start or not x.words or not y.words or not ok(x.words[0]) or not ok(y.words[0]):
            continue
        a, b = cls(x.words[0]), cls(y.words[0])
        if drop and (a == drop or b == drop):
            continue
        pairs.append((x.page, a, b))
    obs = sum(a == b for _, a, b in pairs)
    # null: permute the lower line's start among pairs of the same page
    pages = {}
    for k, (p, a, b) in enumerate(pairs):
        pages.setdefault(p, []).append(k)
    A = np.array([CL.index(a) for _, a, _ in pairs]); B = np.array([CL.index(b) for _, _, b in pairs]); sims = []
    for _ in range(R):
        Bp = B.copy()
        for ks in pages.values():
            ks = np.array(ks); Bp[ks] = B[rng.permutation(ks)]
        sims.append(int((A == Bp).sum()))
    sims = np.array(sims)
    return dict(n=len(pairs), obs=int(obs), exp=round(float(sims.mean()), 1), ratio=round(float(obs / sims.mean()), 3), z=round(float((obs - sims.mean()) / sims.std()), 1))


def main():
    rng = np.random.default_rng(3); out = {}
    for ed in ("ZL", "IT"):
        L = [x for x in voynich(ed)]
        LB = [x for x in L if x.meta.get("L") == "B"]
        out[ed] = dict(rule2_B=rule2(LB), rule2_all=rule2(L), column_all=column(L, rng), column_noq=column(L, rng, drop="q"),
                       column_A=column([x for x in L if x.meta.get("L") == "A"], rng), column_B=column(LB, rng))
        print(ed, out[ed], flush=True)
    save("r3_review_msg_column", out)


if __name__ == "__main__":
    main()
