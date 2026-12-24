"""Joined contest, outside checks: two texts the family did not write, each with its own word book, tables and surrogates.

NAIBBE  carries a message (Greshko's cipher, Pliny NH 16; 1-2 letters a word). Poured into Currier B's own lines.
TIMM    carries none (Timm's self-citation program, run from its public jar with 2,400 lines, else its default settings).
        Its own lines and 29-line pages are kept; pages take over the sheet, leaf and section of Currier B's pages in order.
V12     carries none (this repository's fitted generator), on Currier B's own lines.
Same procedure as r3_contest_run (run it with ED=NAIBBE, ED=TIMM or ED=V12).
PREDICTIONS before the run: Naibbe is rejected by no message (it lacks sheet drift and copying but its two-part words give
an odd edge table), Timm passes or nearly passes no message. If Naibbe PASSES no message, the contest accepts 'no message'
for a real enciphered text, and its verdict 'compatible with no message' says nothing about meaning.
"""
import re

from investigation import common as c
from investigation.r1_prod_edges import segments
from investigation.r2_contest_lib import FRAMES
from investigation.r3_contest_lib import OUT


def outside(name):
    key = lambda x: (x.meta.get("H"), x.meta.get("L"), x.meta.get("I"))
    frame = [x for x in segments("ZL") if key(x) in FRAMES["B"] and x.words]
    if name == "NAIBBE":
        return c.wrap(c._generated("naibbe_pliny").split(), frame)
    if name == "V12":
        rows = iter(c._generated("v12").splitlines()); return [c.Line(x.page, x.para, w, x.start, x.end, {**x.meta, "edge": "end" if x.end else "break"}, x.clean)
                                                              for x, w in zip(c.voynich(), (r.split() for r in rows), strict=True) if key(x) in FRAMES["B"]]
    pages = {}
    for x in frame:
        pages.setdefault(x.page, x.meta)
    lines = [x.split() for x in (OUT / "timm/generate/generated_text.txt").read_text().splitlines() if x.strip() and not x.startswith("#")]
    out, para, new = [], 0, True
    for i, (p, m) in enumerate(pages.items()):
        rows = lines[i * 29:(i + 1) * 29]
        for j, w in enumerate(rows):
            end = len(" ".join(w)) < 42 or j == len(rows) - 1
            para += new; out.append(c.Line(p, para, w, True, True, {**m, "edge": "end" if end else "break"})); new = end
    return out


if __name__ == "__main__":
    from collections import Counter
    for n in ("NAIBBE", "TIMM", "V12"):
        s = outside(n); print(n, len(s), sum(len(x.words) for x in s), Counter((x.meta["H"], x.meta["I"]) for x in s for _ in x.words), Counter(x.meta["edge"] for x in s), s[0].words[:6])
