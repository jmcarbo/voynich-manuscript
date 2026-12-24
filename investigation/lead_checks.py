"""Headline findings recounted from scratch, without any helper written for the three rounds.

  rule 2      sh- word followed by a q- word: counts in reading order, both directions, and across line breaks
  minimal     same page, same remainder of the word: sh- against ch- before q- (Mantel-Haenszel odds ratio)
  line start  successive lines of a paragraph starting alike, against two different lines of the same page
  split word  last word of a line joined to the first of the next: attested as often as random same-page pairs?
Line starts are also counted in every natural text and generator. Run: python -m investigation.lead_checks
"""
import collections

from investigation.common import generated, natural, natural_names, save, voynich


def start(w):
    return w[:2] if w[:2] in ("sh", "ch") else w[:1]


def odds(table):
    n = d = 0
    for a, b, c, e in table.values():
        n += a * e / (a + b + c + e)
        d += b * c / (a + b + c + e)
    return round(n / d, 2)


def rule2(pairs):
    """Odds ratio for a following q-, sh- words against all others but q-, within last glyph and hand block."""
    t = collections.defaultdict(lambda: [0, 0, 0, 0])
    for block, a, b in pairs:
        if start(a) != "q":
            t[block, a[-1]][2 * (start(a) != "sh") + (b[:1] != "q")] += 1
    exp = sum((a + b) * (a + c) / (a + b + c + d) for a, b, c, d in t.values())
    return {"odds": odds(t), "observed": sum(v[0] for v in t.values()), "expected": round(exp, 1)}


def line_starts(lines, key, lag=1):
    pages, obs, exp = collections.defaultdict(list), 0, 0
    for x in lines:
        if x.words and not x.start:  # paragraph openings have their own glyphs
            pages[x.page].append((x.para, key(x.words[0])))
    for v in pages.values():
        n = len(v)
        if n < 4:
            continue
        same = sum(k * (k - 1) for k in collections.Counter(s for _, s in v).values()) / (n * (n - 1))
        for (p, a), (q, b) in zip(v, v[lag:]):
            if p == q:
                obs, exp = obs + (a == b), exp + same
    return {"observed": obs, "expected": round(exp, 1), "ratio": round(obs / exp, 2)}


if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        lines = voynich(ed)
        block = lambda x: (x.meta.get("H"), x.meta.get("L"))
        inner = [(block(x), a, b) for x in lines for a, b in zip(x.words, x.words[1:])]
        turn = [(x, y) for x, y in zip(lines, lines[1:]) if x.para == y.para and x.words and y.words]
        pairs = collections.Counter((start(a), start(b)) for _, a, b in inner)
        rows, cols = collections.Counter(), collections.Counter()
        for (a, b), k in pairs.items():
            rows[a] += k
            cols[b] += k
        r = {f"{a} then {b}": [pairs[a, b], round(rows[a] * cols[b] / len(inner), 1)] for a, b in (("sh", "q"), ("q", "sh"))}
        tail = collections.defaultdict(lambda: [0, 0, 0, 0])
        for x in lines:
            for a, b in zip(x.words, x.words[1:]):
                if start(a) in ("sh", "ch"):
                    tail[x.page, a[2:]][2 * (start(a) == "ch") + (b[:1] != "q")] += 1
        r["minimal pairs, same page"] = odds(tail)
        r["within lines"] = rule2(inner)
        r["across line breaks"] = rule2([(block(x), x.words[-1], y.words[0]) for x, y in turn])
        r["line starts"], r["line starts, two down"] = line_starts(lines, start), line_starts(lines, start, 2)
        vocab, page = {w for x in lines for w in x.words}, collections.defaultdict(list)
        for x, y in turn:
            page[x.page].append((x.words[-1], y.words[0]))
        r["joined over a line break"] = {
            "attested": sum(a + b in vocab for v in page.values() for a, b in v),
            "random pairing": round(sum(sum(a + b in vocab for a, _ in v for _, b in v) / len(v) for v in page.values()), 1),
            "breaks": len(turn)}
        res[ed] = r
    first = lambda w: w[:1]
    res["natural texts, line starts"] = {n: line_starts(natural(n), first)["ratio"] for n in natural_names()}
    res["generators, line starts"] = {n: line_starts(generated(n), start)["ratio"] for n in ("naibbe_pliny", "timm", "v12", "v13")}
    for k, v in res.items():
        print(k, v)
    save("lead_checks", res)
