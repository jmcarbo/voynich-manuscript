"""Fetch page descriptions (voynich.nu, R. Zandbergen) and keep, per page, the drawing description and the listed drawing features.
Writes <VOYNICH_CONTROLS>/../vnu/pages.json for r2_topic_images. Nothing is redistributed. Run: python -m investigation.r2_topic_fetch
"""
import html
import json
import re
import subprocess
from pathlib import Path

from investigation.common import RAW

if __name__ == "__main__":
    d = Path(RAW).parent / "vnu"; d.mkdir(exist_ok=True); out = {}
    for q in "01 02 03 04 05 06 07 08 13 15 17 19 20".split():
        f = d / f"q{q}.html"
        if not f.exists():
            subprocess.run(["curl", "-sL", "-m", "40", "-o", str(f), f"https://www.voynich.nu/q{q}/index.html"], check=True)
        t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", f.read_bytes().decode("latin1")))); parts = re.split(r"\b(f\d+[rv]\d?) >>Link to 2014", t)
        for p, b in zip(parts[1::2], parts[2::2]):
            i = re.search(r"Illustration\(s\)(.*?)(Herbal drawing characterisation|Text This page)", b); g = re.search(r"characterisation \(Gheuens/Rapaport\):(.*?)Text This page", b)
            out[p] = dict(ill=i[1].strip() if i else "", feat=[x.strip() for x in re.split(r"(?=[αβ]:)", g[1]) if x.strip() and "none" not in x] if g else None)
    (d / "pages.json").write_text(json.dumps(out, ensure_ascii=False, indent=0)); print(len(out), "pages", sum(v["feat"] is not None for v in out.values()), "with a feature list")
