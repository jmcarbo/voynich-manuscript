"""Texts for the improvisation control, all cut to the size and line shape of the 38 volunteers.

A 'text' is (unit, lines): lines is a list of word lists. A unit is what may be resampled: one
volunteer, one natural-language source, or one folded sheet group of the manuscript.
  volunteers()     Gaskell and Bowern (2022), own lines.
  prose(name)      a meaningful source poured by width into successive volunteers' lines.
  verse(name)      Dante, Kalevala, Macer in their own lines, cut to volunteers' sizes.
  manuscript(ed)   native lines, inside one hand / Currier variety / section, two halves by sheet.
  loagaeth()       Liber Loagaeth leaves 1a, 1b, 2a (Dee and Kelley 1583, Sloane 3188/3189, ed.
                   Peterson, esotericarchives.com/dee/sl3189.htm): untranslated 'angelic' text. loagaeth_grid()
                   reads the few letter-square leaves with word marks (row ends there may cut words).
  martian()        Helene Smith's Martian (Flournoy 1900, Gutenberg 63092), improvised words that DO
                   carry a message, and the word-for-word French printed beneath them.
Downloads sit in gib_src beside the controls: loag1.html (the page above), flournoy.txt (gutenberg.org/cache/epub/63092).
"""
import re
import unicodedata
from collections import defaultdict

import numpy as np

from investigation.common import RAW, generated, gibberish, natural_names, natural_text, tokens, voynich, words

SRC = RAW.parent / "gib_src"
STRATA = {"herbalA/1": dict(L="A", H="1", I="H"), "pharmaA/1": dict(L="A", H="1", I="P"), "herbalB/2": dict(L="B", H="2", I="H"),
          "bioB/2": dict(L="B", H="2", I="B"), "starsB/3": dict(L="B", H="3", I="S")}
SHORT = 100  # volunteers with fewer tokens are left out (one: DC_24)


def volunteers():
    out = {}
    for k, ls in gibberish().items():
        if sum(map(len, ls)) >= SHORT:
            out[k] = ls
    return out


def shapes():
    return [[sum(map(len, l)) + len(l) for l in ls] for ls in volunteers().values()], [sum(map(len, ls)) for ls in volunteers().values()]


def pour(ws, most=38, own=None):
    """Greedy width filling of volunteers' lines, line widths scaled to this text's word length."""
    vol = volunteers(); mean = lambda x: sum(map(len, x)) / len(x) + 1
    scale = mean(ws[:20000]) / mean([w for ls in vol.values() for l in ls for w in l]); out, i = [], 0
    for ls in list(vol.values())[:most]:
        text = []
        for l in ls:
            room, line, used = scale * (sum(map(len, l)) + len(l)), [], 0
            while i < len(ws) and (not line or used + len(ws[i]) + 1 <= room + .5 * scale):
                line.append(ws[i]); used += len(ws[i]) + 1; i += 1
            if line: text.append(line)
        if i >= len(ws): break
        out.append(text)
    return out


def cut_lines(lines):
    """Successive runs of whole lines, each as long as the next volunteer's text."""
    size = shapes()[1]; out, now, k = [], [], 0
    for l in lines:
        now.append(l)
        if sum(map(len, now)) >= size[k % len(size)]:
            out.append(now); now = []; k += 1
    return out


def bowern():
    return {p.stem: p for p in sorted((RAW / "meaningful/texts").glob("*.txt"))}


def prose_names():
    return list(bowern()) + ["en_culpeper_herbal", "it_artusi_recipes", "la_apicius_recipes"]


def prose(name, most=38):
    raw = bowern()[name].read_text("utf-8", "replace") if name in bowern() else natural_text(name)
    return pour(tokens(raw), most)


def verse(name, most=38):
    rows = [tokens(x) for x in natural_text(name).splitlines()]
    return cut_lines([r for r in rows if 3 <= len(r) <= 14])[:most]


def manuscript(ed="ZL", half=None, lines=None):
    """{(stratum, sheet-run): [texts]}. Sheets alternate between halves 0 and 1 in codex order."""
    out = defaultdict(list)
    for s, w in STRATA.items():
        L = voynich(ed, **w) if lines is None else [x for x in lines if all(x.meta.get(k) == v for k, v in w.items())]
        sheets = list(dict.fromkeys((x.meta.get("Q"), x.meta.get("B")) for x in L))
        for h in (0, 1):
            if half is None or h == half:
                keep = set(sheets[h::2])
                for i, t in enumerate(cut_lines([x.words for x in L if (x.meta.get("Q"), x.meta.get("B")) in keep])):
                    out[s].append(t)
    return dict(out)


def plain(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def loagaeth_text():
    """Plain text of the downloaded page, one table cell or row per line."""
    import html
    t = (SRC / "loag1.html").read_text("latin1"); t = re.sub(r"(?s)<(script|style).*?</\1>", "", t)
    t = re.sub(r"(?i)</?(tr|br|p|h\d|table|div)[^>]*>", "\n", t); t = re.sub(r"(?i)</t[dh]>", "|", t)
    t = html.unescape(re.sub(r"<[^>]+>", "", t)); t = re.sub(r"[ \t\r]+", " ", t); return re.sub(r"\n\s*\n+", "\n", t)


def loagaeth():
    """Numbered rows (nominally 49 words) of the leaves written in words; footnotes and readings removed."""
    L = loagaeth_text().splitlines()
    start = L.index("[LEAF 1a]"); stop = L.index("[LEAF 2b]"); leaves, note, i = {}, False, start
    while i < stop:
        x = L[i]
        if x.startswith("[LEAF"): leaf = x.strip("[] "); leaves[leaf] = []; note = False
        elif x == "|": note = L[i + 1].startswith(" ")
        elif x.strip() == "|": note = False
        elif not note and not re.fullmatch(r"[\d\s.]*", x):
            m = re.match(r"(\d+)\. ?(.*)", x)
            if m or not leaves[leaf]: leaves[leaf].append([])
            y = re.sub(r"&\w*;|\d", "", (m.group(2) if m else x)).replace("-", "")
            leaves[leaf][-1] += tokens(plain(y))
        elif not note:
            m = re.match(r"(\d+)\.\s*$", x)
            if m: leaves[leaf].append([])
        i += 1
    return {k: [r for r in v if r] for k, v in leaves.items()}


def loagaeth_grid():
    """Leaves 2a on: 49 x 49 cells, one letter each, dots or commas between words. {leaf: rows of words}.

    A row end is taken as a word end. Leaves without word marks (under 100 marks) are left out."""
    L = loagaeth_text().splitlines(); leaves, leaf = {}, None
    for i, x in enumerate(L):
        if x.startswith("[LEAF"): leaf = x.strip("[] ").replace("LEAF ", ""); leaves[leaf] = []; continue
        if leaf is None or leaf in ("1a", "1b"): continue
        y = plain(x.replace("\u0301", "").lower()); y = re.sub(r"\d+\s*$", "", y)
        if len(re.findall(r"(?<![^\W\d_])[^\W\d_](?![^\W\d_])", y)) < 25: continue
        ws = [re.sub(r"[^a-z]", "", w) for w in re.split(r"[.,:;]", y)]
        leaves[leaf].append([w for w in ws if w])
    return {k: v for k, v in leaves.items() if sum(map(len, v)) >= 100 + len(v)}


def martian():
    t = (SRC / "flournoy.txt").read_text("utf-8").replace("\r", ""); t = t[t.index("\nII. THE MARTIAN TEXTS"):]
    mars, fr, last = [], [], 0
    for m in re.finditer(r"\n  (\d+)\. (=.*?)\n\n", t, re.S):
        if not last < int(m.group(1)) <= 40: continue
        last = int(m.group(1))
        a, b = [], []
        for line in m.group(2).split("\n"):
            if "=" in line: a += tokens(plain(line))
            else: b += tokens(plain(line))
        more = t[m.end():m.end() + 1500]
        for q in re.finditer(r"\A((?:\s*(?:=[^\n]*=|_[^\n]*_)[^\n]*\n+)+)", more):
            for line in q.group(1).split("\n"):
                if "=" in line: a += tokens(plain(line))
                elif "_" in line: b += tokens(plain(line))
        mars.append(a); fr.append(b)
    return mars, fr


if __name__ == "__main__":
    v = volunteers(); print("volunteers", len(v), sum(sum(map(len, x)) for x in v.values()))
    print("prose sources", len(prose_names()), {n[-24:]: len(prose(n)) for n in prose_names()[::9]})
    print("verse", {n: len(verse(n)) for n in ("it_dante", "fi_kalevala", "la_macer_herbal")})
    for h in (0, 1): print("manuscript half", h, {k: len(x) for k, x in manuscript(half=h).items()})
    l = loagaeth(); print("loagaeth", {k: (len(x), sum(map(len, x)), [len(r) for r in x][:12]) for k, x in l.items()}); print(l["LEAF 1a"][1][:20], l["LEAF 1b"][0][:20])
    g = loagaeth_grid(); n = {k: (len(v), sum(map(len, v))) for k, v in g.items()}; print("grid leaves", len(n), "words", sum(x[1] for x in n.values()), n)
    al = [w for v in g.values() for r in v for w in r]; print("types", len(set(al)), "mean length", np.mean([len(w) for w in al])); [print(" ", k, " ".join(g[k][3])) for k in list(g)[::9]]
    a, b = martian(); print("martian texts", len(a), "words", sum(map(len, a)), "french", sum(map(len, b))); print(a[1], b[1]); print(a[-1], b[-1])
