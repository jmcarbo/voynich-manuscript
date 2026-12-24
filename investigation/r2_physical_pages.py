"""Round 2, physical: choose pages by rule, fetch them, build viewing sheets.

Rule fixed before any image was opened.
  Forced by the brief: f1r, f72r, f72v, f87r, f90r, f93r, f96r, f115r.
  Added: for each (hand, section) cell with at least four pages in the ZL
  header codes and no forced page of its own, the page whose word count is
  nearest the cell median, first page on a tie. f115r stands for no cell because its hand
  code is '@' (mixed).
Each viewing sheet shows the page at low resolution beside two native-size
crops placed by rule: the inked centre at 28% and at 72% of the page height.

What each account predicts for the eye (written before viewing)
  Meaning copied from a draft, or any fluent writing, message or not: even
    ductus, few corrections, re-inking mostly at word starts.
  Letter-by-letter encipherment done on the parchment: hesitation, blots,
    re-inking and spacing breaks inside words, visible repairs.
  Text fitted to drawings: lines start and stop at the outline, letters
    tighten in front of an obstacle.
  Change of writer or session where the vocabulary changes: slope, size,
    stroke width or ink colour changes at the same line.
Decision rule: the eye decides nothing about meaning unless an erasure,
correction or key is seen whose content depends on a reading. One viewer, not
blind, no palaeographic training: a visual note counts as description only.
"""

import json
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

from investigation.common import save, voynich
from investigation.common import SCRATCH

IMG = SCRATCH / "img"
FORCED = ["f1r", "f72r", "f72v", "f87r", "f90r", "f93r", "f96r", "f115r"]
CANVAS = {"f72r": ["71v and 72r"], "f72v": ["72v (part)"], "f90r": ["90r"], "fRos": ["85v and 86r (foldout)"]}


def cells():
    n, meta = Counter(), {}
    for x in voynich():
        n[x.page] += len(x.words)
        meta[x.page] = (x.meta.get("H"), x.meta.get("I"))
    out = defaultdict(list)
    for p, k in meta.items():
        out[k].append((p, n[p]))
    return out


def chosen():
    c = cells()
    picks = list(FORCED)
    owned = {k for k, v in c.items() if any(p[: len(f)] == f for p, _ in v for f in FORCED)}
    for k, v in sorted(c.items(), key=str):
        if len(v) < 4 or k in owned:
            continue
        mid = statistics.median(n for _, n in v)
        picks.append(min(v, key=lambda t: abs(t[1] - mid))[0])
    return picks


def canvases():
    m = json.loads((IMG / "manifest.json").read_text())
    out = []
    for c in m["items"]:
        label = list(c["label"].values())[0][0]
        body = c["items"][0]["items"][0]["body"]
        ident = str(body).split("/iiif/2/")[1].split("/")[0]
        out.append((label, ident, c["width"], c["height"]))
    return out


def fetch(ident, size="full"):
    path = IMG / f"y{ident}_{size.replace(',', '').replace('!', '')}.jpg"
    if not path.exists():
        url = f"https://collections.library.yale.edu/iiif/2/{ident}/full/{size}/0/default.jpg"
        subprocess.run(["curl", "-sSf", "-m", "110", "-o", path, url], check=True)
        time.sleep(0.3)
    return path


if __name__ == "__main__":
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = None
    table = canvases()
    result = {"rule": __doc__.split("\n\n")[1], "pages": {}}
    for page in chosen():
        want = CANVAS.get(page) or [page[1:]]
        hits = [t for t in table if t[0] in want]
        if not hits:  # foldouts: first canvas naming the leaf side
            stem = page[1:].rstrip("0123456789") if page[-1].isdigit() else page[1:]
            hits = [t for t in table if stem in t[0].replace("(part)", "").replace("and", " ").split()]
        label, ident, w, h = hits[0]
        path = fetch(ident)
        im = Image.open(path).convert("RGB")
        w, h = im.size
        result["pages"][page] = dict(label=label, id=ident, size=[w, h])
        side = ImageOps.contain(im, (1000, 1240))
        crops = [im.crop((int(w / 2 - 520), int(h * f - 310), int(w / 2 + 520), int(h * f + 310))) for f in (0.28, 0.72)]
        sheet = Image.new("RGB", (side.width + 1050, 1250), "white")
        sheet.paste(side, (0, 0))
        sheet.paste(crops[0], (side.width + 10, 0))
        sheet.paste(crops[1], (side.width + 10, 630))
        sheet.save(IMG / f"view_{page}.jpg", quality=88)
        print(page, label, ident, w, h, path.stat().st_size // 1024, "KB", sheet.size)
    save("r2_physical_pages", result)
