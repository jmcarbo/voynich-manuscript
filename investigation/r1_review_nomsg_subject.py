"""Adversarial check of seman-8 (Currier B herbal sheets by hands 3 and 5 are nearest to hand 2's
herbal: 'subject over scribe').

Confounds the original does not remove:
 1 QUIRE. Hand 5's herbal sheets (F1 f41/f48, H1 f57/f66v) sit inside quires F and H, among
   hand 2's herbal sheets (D-H). Nearness to hand 2's herbal is then also nearness in the
   book, i.e. in time of writing. Only hand 3's sheet Q2 (f94-f95) is clear of this.
 2 LAYOUT. Herbal pages are cut by drawings, and the word after a drawing gap is spelt like
   a line-first word (codex-3). The original 'inner' option drops line edges, not gap edges,
   so herbal layout itself can make all herbal pages look alike.
Check: drop paragraph-first lines and the first and last word of every SEGMENT (line edges
and drawing-gap edges), then rerun r1_seman_sections.nearest. Also report each sheet's share
of tokens that touch a drawing gap.
"""
from collections import Counter

from investigation.common import Line, save
from investigation.r1_prod_edges import segments
from investigation.r1_seman_sections import nearest


def interior(segs):
    first_row = {}
    out, gapshare = [], Counter()
    row = -1
    for x in segs:
        if x.start:
            row += 1
        first_row.setdefault(x.para, row)
        key = x.meta.get("Q", "?") + x.meta.get("B", "?") + " " + x.meta.get("I", "?") + x.meta.get("H", "?")
        gapshare[key, "n"] += len(x.words)
        gapshare[key, "gap"] += (x.meta["edge"] == "gap") + (not x.start)
        if row == first_row[x.para]:
            continue
        out.append(Line(x.page, x.para, x.words[1:-1], x.start, x.end, x.meta, x.clean))
    share = {k: round(gapshare[k, "gap"] / gapshare[k, "n"], 3) for k, t in gapshare if t == "n"}
    return out, share


if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        lines, share = interior(segments(ed))
        r = nearest(lines, False)
        res[ed] = {"nearest": r, "gap_touch_share": share}
        for a, b in r.items():
            if not a.startswith(("Bio", "Stars")) or "f115" in a:
                print(ed, a, b)
        print(ed, "share of tokens touching a drawing gap:", {k: v for k, v in share.items() if v > 0.01 or "S" in k[2:]})
    save("r1_review_nomsg_subject", res)
