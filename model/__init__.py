"""Fixed-parameter replay of two layout-conditioned text generators."""

import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).parent


def layout() -> list[dict]:
    """Return a fresh copy of the input fields shared by both generators."""
    return json.loads((HERE / "layout.json").read_text(encoding="utf-8"))


def digest(records: list[dict]) -> str:
    """SHA-256 over JSON lines in original key order, each terminated by LF."""
    return sha256("".join(json.dumps(r) + "\n" for r in records).encode()).hexdigest()


MERGE_GLYPHS = (
    "cth",
    "ckh",
    "cph",
    "cfh",
    "iiin",
    "iin",
    "in",
    "ch",
    "sh",
    "qo",
    "ee",
    "ai",
)


def tokenize_merged_glyphs(word: str) -> list[str]:
    out: list[str] = []
    i = 0
    n = len(word)
    while i < n:
        matched = False
        for g in MERGE_GLYPHS:
            lg = len(g)
            if i + lg <= n and word[i : i + lg] == g:
                out.append(g)
                i += lg
                matched = True
                break
        if not matched:
            out.append(word[i])
            i += 1
    return out
