"""Round 2, physical: download the images used by r2_physical_ink. One request at a time.

Voynich: every page of hand 1 herbal A, hand 2 balneological and quire 20.
Controls chosen by shelfmark and catalogue date before any was opened: nine German
medical or natural-history books of c. 1440-1486 at Heidelberg (three canvases
each, at 30, 50 and 70% of the book) and Fontana's enciphered Bellicorum
instrumentorum liber at Munich (BSB Cod.icon. 242, eight evenly spaced canvases).
"""

import json
import subprocess
import time

from investigation.common import voynich
from investigation.r2_physical_pages import CANVAS, IMG, canvases, fetch

CPG = ["cpg545", "cpg583", "cpg226", "cpg300", "cpg311", "cpg620", "cpg549", "cpg638", "cpg558"]


def pages():
    """page -> canvas id, for pages that have a canvas of their own."""
    single = {"f" + t[0]: t[1] for t in canvases()}
    out = {}
    for x in voynich():
        k = (x.meta.get("H"), x.meta.get("I"))
        if (k in {("1", "H"), ("2", "B")} or x.meta.get("Q") == "T") and x.page in single:
            out[x.page] = single[x.page]
    return out


def get(url, path):
    if path.exists() and path.stat().st_size > 10000:
        return
    subprocess.run(["curl", "-sSfL", "-m", "110", "--retry", "2", "-o", path, url], check=False)
    time.sleep(0.4)


def controls():
    out = {}
    for s in CPG:
        m = IMG / f"m_{s}.json"
        get(f"https://digi.ub.uni-heidelberg.de/diglit/iiif/{s}/manifest.json", m)
        cs = json.loads(m.read_text())["sequences"][0]["canvases"]
        for f in (0.3, 0.5, 0.7):
            c = cs[int(len(cs) * f)]
            base = c["images"][0]["resource"]["service"]["@id"]
            out[f"{s}_{int(f * 100)}"] = f"{base}/full/full/0/default.jpg"
    for i in range(20, 149, 16):
        out[f"fontana_{i}"] = f"https://api.digitale-sammlungen.de/iiif/image/v2/bsb00013084_{i:05d}/full/full/0/default.jpg"
    return out


if __name__ == "__main__":
    for name, url in controls().items():
        get(url, IMG / f"ctl_{name}.jpg")
        p = IMG / f"ctl_{name}.jpg"
        print(name, p.stat().st_size // 1024 if p.exists() else "MISSING", flush=True)
    todo = pages()
    print(len(todo), "voynich pages", flush=True)
    for page, ident in todo.items():
        try:
            fetch(ident)
        except subprocess.CalledProcessError as e:
            print("FAILED", page, e, flush=True)
    print("done", flush=True)
