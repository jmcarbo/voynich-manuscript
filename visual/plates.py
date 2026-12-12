"""Fetch only the six cited IIIF regions from the Beinecke Library."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

BASE = "https://collections.library.yale.edu/iiif/2/"
REGIONS = {
    "1006109/830,2480,1780,1180/!1000,1000/0": "6f56e764d206e19227ebe9334a26342a9f6dd0bb9845f231db571fd342edc377",
    "1006251/5220,2470,1610,980/!1000,1000/0": "2a043e95a1f3f914f1956ad7213e178063e9e3d8cd35663c926c59b36d581c58",
    "1006203/630,1920,530,425/full/143": "a01ad7517394575796a742cfa0d8b9fe18931a24ccd93bd8554afca8d24f877a",
    "1006203/3580,510,560,550/full/310": "6f96d52621b8949c083dc590ac20f3e2b505d7b7f954a8bf887314714402dc80",
    "1006222/full/600,/0": "01b7c55a661ac43c7b2b0f7f6cb247cc31f79ef34aed829e02837f433a14198f",
    "1006223/full/600,/0": "9ba5c8fd91c3fe75ddab4f8adacc6763d4b17b35302ef2133685ccf1c84e1b56",
}


def check(raw, digest):
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Yale image bytes changed. Check the region before reuse.")


def fetch():
    folder = Path("build/plates")
    folder.mkdir(exist_ok=True, parents=True)
    for region, digest in REGIONS.items():
        page, _, _, angle = region.split("/")
        path = folder / f"{page}-{angle}.jpg"
        if path.exists():
            check(path.read_bytes(), digest)
        else:
            with urlopen(f"{BASE}{region}/default.jpg", timeout=60) as response:
                raw = response.read()
            check(raw, digest)
            with path.open("xb") as out:
                out.write(raw)


if __name__ == "__main__":
    fetch()
