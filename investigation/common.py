"""Shared loaders: the manuscript and every control, in one line-structured form.

Each corpus is a list of Line records. Controls are wrapped into the manuscript's
own page, paragraph and line geometry, so that any effect of layout alone also
appears in the controls. Third-party texts are not redistributed here. Point the
three environment variables below at local copies (see investigation/README.md).
"""

import html
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from corpus import DATA, parse, verified


@dataclass
class Line:
    page: str
    para: int  # paragraph counter, unique in the corpus
    words: list
    start: bool  # first line of its paragraph
    end: bool  # last line of its paragraph
    meta: dict = field(default_factory=dict)  # Q quire, B bifolium, L Currier, H hand, I section
    clean: bool = True  # no gap, no unreadable token: safe for adjacency tests


@lru_cache(None)
def _voynich(edition):
    name = {"ZL": "ZL3b-n.txt", "IT": "IT2a-n.txt"}[edition]
    meta, rows = parse(verified(DATA / name))
    out, para, previous = [], 0, None
    for r in rows:
        if not r.words:
            continue
        if previous is None or r.start or previous.end or previous.page != r.page:
            para += 1
            if out:
                out[-1].end = True
            first = True
        else:
            first = False
        out.append(Line(r.page, para, r.words, first, r.end, meta[r.page], r.usable))
        previous = r
    out[-1].end = True
    return out


def voynich(edition="ZL", **where):
    """Paragraph text. Filter by header codes, e.g. voynich(L="B", I="S", H="3")."""
    return [
        x for x in _voynich(edition) if all(x.meta.get(k) == v for k, v in where.items())
    ]


def wrap(words, frame=None, scale=None):
    """Pour a token stream into the manuscript's geometry by greedy line filling.

    Widths are the EVA character widths of the frame, scaled so the stream's
    mean token width equals the frame's. A paragraph's last line keeps its own
    width. Stops when words or frame run out.
    """
    frame = frame or voynich()
    if scale is None:
        mean = lambda ws: sum(map(len, ws)) / len(ws)
        scale = (mean(words[:40000]) + 1) / (mean([w for x in frame for w in x.words]) + 1)
    out, i = [], 0
    for x in frame:
        width = scale * (sum(map(len, x.words)) + len(x.words))
        line, used = [], 0
        while i < len(words) and (not line or used + len(words[i]) + 1 <= width + 0.5 * scale):
            line.append(words[i])
            used += len(words[i]) + 1
            i += 1
        if not line:
            break
        out.append(Line(x.page, x.para, line, x.start, x.end, x.meta))
    return out


def tokens(text):
    """Lowercased maximal letter runs. Combining marks and apostrophes are dropped."""
    text = re.sub(r"[\u0300-\u036f\u0591-\u05c7\u064b-\u0652'’ʼ]", "", text.lower())
    return re.findall(r"[^\W\d_]+", text)


RAW = Path(os.environ.get("VOYNICH_CONTROLS", "/nonexistent"))  # downloaded texts, read in place
GRESHKO = Path(os.environ.get("NAIBBE_CLONE", "/nonexistent"))  # greshko/naibbe-cipher
TIMM = Path(os.environ.get("TIMM_CLONE", "/nonexistent"))  # TorstenTimm/SelfCitationTextgenerator
SCRATCH = Path(os.environ.get("VOYNICH_SCRATCH", "build/investigation")).absolute()  # large intermediate files

BOWERN = {  # texts distributed with Gaskell and Bowern (2022)
    "la_vulgate_nt": "Historical - Latin - Literary - NT (Vulgate)",
    "la_pliny": "Historical - Latin - Technical - Pliny's Natural History",
    "la_abbrev_pliny": "Historical - Latin (Abbreviated) - Technical - Pliny's Natural History",
    "de_herbarium": "Historical - German - Technical - German Herbarium",
    "de_luther_nt": "Historical - German - Literary - NT - Luther",
    "it_pittura": "Historical - Italian - Technical - Della Pittura",
    "nl_cruydeboeck": "Historical - Flemish - Technical - Cruydeboeck",
    "ar_avicenna": "Historical - Arabic - Technical - Avicenna",
    "ar_quran": "Historical - Arabic - Literary - Quran",
    "he_nt": "Modern - Hebrew - Literary - NT",
    "zh_pinyin_matthew": "Modern - Chinese (Pinyin) - Literary - NT - Matthew",
    "tr_nt": "Modern - Turkish - Literary - NT",
    "cu_marianus": "Historical - Russian - Literary - NT - Codex Marianus",
    "nah_nican": "Historical - Nahuatl - Literary - Nican Mopohua",
    "cak_annals": "Historical - Mayan (Kaqchikel) - Literary - Annals of the Cakchiquels",
    "mi_nt": "Modern - Maori - Literary - NT",
    "tl_nt": "Modern - Tagalog - Literary - NT - Ang Dating Biblia",
}
GUTENBERG = {"en_culpeper_herbal": "en_culpeper", "it_dante": "it_dante",
             "la_apicius_recipes": "la_apicius", "it_artusi_recipes": "it_artusi",
             "fi_kalevala": "fi_kalevala"}


def macer():
    """Macer Floridus, De viribus herbarum: {plant heading: text}. A medieval herbal."""
    text = (RAW / "la_macer.html").read_text("utf-8")
    text = re.sub(r"(?s)<(script|style).*?</\1>", "", text)
    text = html.unescape(re.sub(r"<[^>]+>", "\n", text[text.find("mw-parser-output"):]))
    parts = re.split(r"\n\s*[IVXLC]+\.\s+([A-Z][^\n]*)\n", text)
    return {
        title.strip(): "\n".join(
            x.strip() for x in body.splitlines()
            if re.search("[a-z]", x) and x.strip() != "recensere"
        )
        for title, body in zip(parts[1::2], parts[2::2])
    }


def natural_text(name):
    if name == "la_macer_herbal":
        return "\n".join(macer().values())
    if name in BOWERN:
        return (RAW / "meaningful/texts" / f"{BOWERN[name]}.txt").read_text("utf-8", "replace")
    raw = (RAW / f"{GUTENBERG[name]}.txt").read_text("utf-8")
    body = re.split(r"\*\*\* ?(?:START|END) OF[^\n]*", raw)[1]
    return body[len(body) // 50:]


def natural(name, start=0):
    """Natural-language control poured into the manuscript's geometry."""
    return wrap(tokens(natural_text(name))[start:])


def natural_names():
    return sorted([*BOWERN, *GUTENBERG, "la_macer_herbal"])


@lru_cache(None)
def _generated(name):
    if name == "naibbe_pliny":  # has a message: Pliny, Natural History 16
        text = (GRESHKO / "encrypted/nathist_output_ciphertext.txt").read_text("utf-8")
    elif name == "timm":  # no message: self-citation, 10,902 words
        text = (TIMM / "executable/generate/generated_text.txt").read_text("utf-8")
        text = "\n".join(x for x in text.splitlines() if not x.startswith("#"))
    else:  # no message: this repository's fitted generators
        cache = DATA.parent / "build" / f"{name}.txt"
        if not cache.exists():
            from model import continuous, replay

            rows = replay.generate() if name == "v13" else continuous.generate(20261202)
            cache.parent.mkdir(exist_ok=True)
            cache.write_text("\n".join(
                " ".join(x["tokens"]) for x in rows if x["line_type"] in ("start", "body", "end")
            ))
        text = cache.read_text("utf-8")
    return text


def generated(name):
    """Voynich-like streams. timm, v12, v13 carry no message; naibbe_pliny does.

    v12 and v13 were fitted to the manuscript's own layout and keep their lines.
    """
    text = _generated(name)
    if name in ("v12", "v13"):
        rows = [x.split() for x in text.splitlines()]
        return [Line(x.page, x.para, w, x.start, x.end, x.meta) for x, w in zip(voynich(), rows, strict=True)]
    return wrap(text.split())


def generated_names():
    return ["naibbe_pliny", "timm", "v12", "v13"]


def gibberish():
    """Gaskell and Bowern (2022): one raw text per volunteer, own line breaks kept."""
    return {
        p.stem.replace("Gibberish - ", ""): [
            tokens(x) for x in p.read_text("utf-8", "replace").splitlines() if tokens(x)
        ]
        for p in sorted((RAW / "gib").glob("**/*.txt")) if "MACOSX" not in str(p)
    }


def words(lines):
    return [w for x in lines for w in x.words]


def save(name, result):
    path = Path(__file__).parent / "results" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
