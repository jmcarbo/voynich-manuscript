"""Narrow IVTFF 2.0 reader for the two unwrapped, single-reading files below."""

import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

SOURCES = {
    "ZL3b-n.txt": "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc",
    "IT2a-n.txt": "7f27a8b0feed8f6de0a99900df6bf912dd1d295c38e5f830bac8b41c3f536fb5",
}
DATA = Path(__file__).parent / "data"


def checked(name, raw):
    if sha256(raw).hexdigest() != SOURCES[name]:
        raise ValueError(
            f"{name} differs from the studied edition. Check the source before proceeding."
        )
    return raw.decode("utf-8")


def verified(path):
    return checked(path.name, path.read_bytes())


def fetch():
    DATA.mkdir(exist_ok=True)
    for name in SOURCES:
        path = DATA / name
        if not path.exists():
            request = Request(
                "https://www.voynich.nu/data/" + name,
                headers={
                    "User-Agent": "VoynichManuscriptStudy/1.0 (+https://github.com/jmcarbo/voynich-manuscript)"
                },
            )
            with urlopen(request, timeout=45) as response:
                raw = response.read()
            checked(name, raw)
            with path.open("xb") as file:
                file.write(raw)
        verified(path)
        print(f"Verified {name}")


@dataclass
class Row:
    page: str
    locus: str
    index: int
    start: bool
    end: bool
    parts: list[list[str]]
    dropped: int
    ambiguous: bool

    @property
    def words(self):
        return [w for part in self.parts for w in part]

    @property
    def usable(self):
        return len(self.parts) == 1 and bool(self.words) and not self.dropped


def segments(text):
    """Keep gap boundaries even when the neighboring reading is empty."""
    text = re.sub(r"<[!@][^>]*>|<[%$]>", "", text)
    parts, dropped = [], 0
    for part in re.split(r"<[~-]>", text):
        while True:
            part, n = re.subn(r"\[([^:\[\]]+):[^\[\]]*\]", r"\1", part)
            if not n:
                break
        words = []
        for raw in re.split(r"[.,\s]+", part.replace("{", "").replace("}", "")):
            word = raw.lower().strip("'-!;:")
            if re.fullmatch("[a-z]+", word):
                words.append(word)
            elif word:
                dropped += 1
        parts.append(words)
    return parts, dropped


def parse(text):
    metadata, rows = {}, []
    index = 0
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if header := re.match(r"^<(f[^.>]+)>\s+<!(.*?)>", line):
            metadata[header[1]] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", header[2]))
            continue
        record = re.fullmatch(r"<([^.>]+)\.([^,>]+),([^>]+)>\s*(.*)", line)
        if not record or record[1] not in metadata:
            raise ValueError(f"Unexpected IVTFF record: {line[:30]}")
        index += 1
        page, locus, tag, raw = record.groups()
        if tag[1] == "P":
            raw = re.sub(r"<![^>]*>", "", raw)
            parts, dropped = segments(raw)
            rows.append(
                Row(
                    page,
                    locus,
                    index,
                    tag[0] in "@*" or "<%>" in raw,
                    "<$>" in raw,
                    parts,
                    dropped,
                    "," in raw or "[" in raw,
                )
            )
    return metadata, rows


if __name__ == "__main__":
    fetch()
