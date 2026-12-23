"""Extra controls for the linguistic tests, built from public code (no fitting to test results).

Message-free (S/T): Timm & Schinner's own program run with four other seeds / choosers,
and an unfitted three-hole table-and-grille generator after Rugg (2004).
Message-bearing (C): Greshko's Naibbe cipher applied to Dante, Macer (herbal) and Culpeper.
Text-derived controls keep TRUE entries: each recipe / plant is one paragraph.

Run once: python -m investigation.r1_ling_corpora   (writes build/r1_ling/*.txt)
"""
import importlib.util
import random
import re
import subprocess
import sys

from investigation.common import (GRESHKO, TIMM, DATA, Line, macer, natural_text, tokens, voynich, words, wrap)

OUT = DATA.parent / "build" / "r1_ling"
UNITS = ["cth", "ckh", "cph", "cfh", "ch", "sh"]
CODE = dict(zip(UNITS, "TKPFCS"))


def glyphs(w):
    """EVA string with benched gallows and ch/sh as single characters."""
    for u in UNITS:
        w = w.replace(u, CODE[u])
    return w


def timm_runs():
    conf = (TIMM / "executable/conf.properties").read_text("utf-8")
    for tag, seed, chooser in [("s7", 7, "page"), ("s101", 101, "page"), ("s55pos", 55, "position"), ("s8pos", 8, "position")]:
        d = OUT / f"timm_{tag}"
        (d / "generate").mkdir(parents=True, exist_ok=True)
        c = re.sub(r"(?m)^method.random.pseudo.seed=.*", f"method.random.pseudo.seed={seed}", conf)
        c = re.sub(r"(?m)^method.sourceChooser=.*", f"method.sourceChooser={chooser}", c)
        c = re.sub(r"(?m)^text.lines_to_create=.*", "text.lines_to_create=1500", c)
        (d / "conf.properties").write_text(c, "utf-8")
        r = subprocess.run(["java", "-jar", str(TIMM / "executable/text-generator.jar")], cwd=d, capture_output=True, text=True, timeout=300)
        files = list((d / "generate").glob("*.txt"))
        if not files:
            print(tag, r.stdout[-500:], r.stderr[-500:]); continue
        rows = [x for x in files[0].read_text("utf-8").splitlines() if not x.startswith("#")]
        (OUT / f"timm_{tag}.txt").write_text("\n".join(rows))


def grille(seed=1, n=12000):
    """Rugg-style: 40x3-column table of prefix/core/suffix cells; a 3-hole card slides along rows.

    Cell contents: affixes cut from manuscript words at the gallows/bench core. New card
    every 100-200 words, new table every 2,000.
    """
    r = random.Random(seed)
    pre, core, suf = [], [], []
    for w in words(voynich(L="B")):
        m = re.fullmatch(r"(q?o?|)((?:[ktpf]|c[ktpf]h|ch|sh)*e*)(.*)", w)
        pre.append(m[1]); core.append(m[2]); suf.append(m[3])
    out = []
    while len(out) < n:
        table = [[(r.choice(pre), r.choice(core), r.choice(suf)) for _ in range(13)] for _ in range(39)]
        for _ in range(14):
            off = [r.randrange(4) for _ in range(3)]
            y0, x0 = r.randrange(39), r.randrange(13)
            for k in range(r.randrange(100, 200)):
                x, y = (x0 + k) % 13, (y0 + (x0 + k) // 13) % 39
                w = "".join(table[(y + off[j]) % 39][x][j] for j in range(3))
                if w:
                    out.append(w)
    return out[:n]


def naibbe():
    sys.path.insert(0, str(GRESHKO))
    import csv
    import os
    import types
    # naibbe.py needs pandas only to read one two-column CSV: supply just that.
    def read_csv(path):
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        return {k: [x[k] for x in rows] for k in rows[0]}
    sys.modules.setdefault("pandas", types.SimpleNamespace(read_csv=read_csv))
    here = os.getcwd(); os.chdir(GRESHKO)
    try:
        spec = importlib.util.spec_from_file_location("naibbe_mod", GRESHKO / "naibbe.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally:
        os.chdir(here)
    dante = (GRESHKO / "input/examples/divina_commedia.txt").read_text("utf-8").splitlines()[3:2500]
    sources = {"dante": dante, "macer": "\n".join(macer().values()).splitlines(),
               "culpeper": natural_text("en_culpeper_herbal").splitlines()[200:2500]}
    for k, lines in sources.items():
        random.seed(11)
        rows = []
        for x in lines:
            c = m.clean_line(x)
            if c:
                rows.append(" ".join(m.encrypt_naibbe(c, m.naibbe_tables, m.placeholder_to_glyph, use_78=False)))
        (OUT / f"naibbe_{k}.txt").write_text("\n".join(rows))


def extra(name):
    return (OUT / f"{name}.txt").read_text("utf-8").split()


EXTRA_FREE = ["timm_s7", "timm_s101", "timm_s55pos", "timm_s8pos", "grille1", "grille2"]
EXTRA_MESSAGE = ["naibbe_dante", "naibbe_macer", "naibbe_culpeper"]


def entries(name):
    """List of token lists: one per plant / recipe in the source's own order."""
    if name == "la_macer":
        return [tokens(v) for v in macer().values()]
    t = natural_text({"it_artusi": "it_artusi_recipes", "en_culpeper": "en_culpeper_herbal", "la_apicius": "la_apicius_recipes"}[name])
    if name == "it_artusi":
        parts = re.split(r"\n\s*\d{1,3}\. [A-Z][^\n]*\n", t)
    elif name == "en_culpeper":
        parts = re.split(r"\n\s*\n    +[A-Z][A-Z ,\-]+\.\s*\n", t)
    else:
        parts = re.split(r"\+\d*\+? ?\(\d+\)|\n\+\d+\+", t)
    return [w for w in map(tokens, parts) if len(w) >= 15]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    timm_runs()
    for s in (1, 2):
        (OUT / f"grille{s}.txt").write_text(" ".join(grille(s)))
    naibbe()
    for k in EXTRA_FREE + EXTRA_MESSAGE:
        try:
            w = extra(k); print(k, len(w), len(set(w)), w[200:212])
        except FileNotFoundError:
            print(k, "missing")
    for k in ("la_macer", "it_artusi", "en_culpeper", "la_apicius"):
        e = entries(k); print(k, len(e), sum(map(len, e)) / len(e), e[5][:8])
