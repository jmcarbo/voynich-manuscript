"""Generate article table bodies and guard key statements against input drift."""

import json
from pathlib import Path

from retrieval import study


def row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def profile_row(title, counts):
    if counts[0] != sum(counts[1:]):
        raise ValueError("inconsistent profile")
    return row(title, *counts)


def command(name, rows):
    print("\\newcommand{\\" + name + "}{%")
    print("\n".join(rows))
    print("}")


def main():
    report = study()
    legacy = json.loads(Path("grounding-results.json").read_text())
    z, i = report["editions"].values()
    j = report["joint"]
    if any(sum(map(sum, d[m])) for d in (z, i) for m in ("matrix", "alt_matrix")):
        raise ValueError("nonzero anchor matrix")
    command(
        "Coverage",
        [
            profile_row(name, counts)
            for name, counts in [
                ("ZL", z["counts"]),
                ("IT", i["counts"]),
                ("Common targets", j["counts"]),
                ("Same words only", j["same_words"]),
            ]
        ],
    )
    anchors = []
    for n, (k, (num, p)) in enumerate(report["anchors"].items()):
        if n == 5:
            anchors.append(r"\midrule")
        words = " / ".join(dict.fromkeys(" ".join(d["words"][k]) for d in (z, i)))
        anchors.append(
            row(
                num,
                k,
                p,
                r"\texttt{" + words + "}",
                len(z["hits"][k]),
                len(i["hits"][k]),
            )
        )
    command("Anchors", anchors)
    pools = []
    for n, (name, v) in enumerate(legacy["basins"].items()):
        if n == 2:
            pools.append(r"\midrule")
        pools.append(
            row(
                name,
                *(f"{v[k] * 100:.0f}\\%" for k in ("vocabulary", "length")),
                f"{v['tail_count']}/60",
                *(f"${v[p]['change']:+.6f}$" for p in ("f82r", "f82v")),
            )
        )
    command("Pools", pools)
    rings = legacy["rings"]
    ranks = []
    for name, key, pair in [
        ("Bulls", "consensus", "Taurus"),
        ("Bulls, token removed", "without_candidate", "Taurus"),
        ("Rams", "consensus", "Aries"),
        ("Bulls, ZL only", "ZL", "Taurus"),
        ("Bulls, IT only", "IT", "Taurus"),
    ]:
        d = rings[key][pair]
        ranks.append(
            row(
                name,
                f"{d['common']}/{d['union']}",
                f"{d['at_least']}/66",
                f"{d['adjacent_at_least']}/11",
            )
        )
    command("Rings", ranks)


if __name__ == "__main__":
    main()
