"""Generate TeX rows and numerical macros from the checked results file."""

import json
from pathlib import Path


def odds(table):
    a, b, c, d = table
    return a * d / (b * c)


def render(data):
    out = []

    def define(name, value):
        out.append(rf"\newcommand{{\{name}}}{{{value}}}")

    def row(*values):
        return (
            " & ".join(f"{v:,}" if isinstance(v, int) else str(v) for v in values)
            + r" \\"
        )

    counts, cells, orders, swaps, sheets, models = [], [], [], [], [], []

    def model_row(label, r, match):
        return row(
            label,
            r["tokens"],
            r["types"],
            f"{100 * r['final_m'] / r['lines']:.2f}",
            f"{100 * r['other_m'] / (r['tokens'] - r['lines']):.2f}",
            f"{odds(r['within']):.2f}",
            f"{1000 * match['excess']:.3f}",
        )

    for name in ["ZL", "IT"]:
        record = data[name]
        r = record["positions"]
        define(name + "Bits", f"{record['log2_floor']:,}")
        counts.append(
            row(
                name,
                record["records"],
                record["tokens"],
                record["types"],
                record["interrupted"],
                record["dropped"],
                r["lines"],
                r["tokens"],
            )
        )
        for key in ["within", "across"]:
            cells.append(row(name + " " + key, *r[key], f"{odds(r[key]):.2f}"))
        for subset in ["primary", "strict"]:
            if subset == "strict" and name == "IT":
                continue
            label = name if subset == "primary" else "ZL strict"
            line = record[subset]
            for k, title in [("shuffle", "All"), ("fixed_endpoints", "Interior")]:
                stat = line[k]
                orders.append(
                    row(
                        label,
                        title,
                        line["lines"],
                        line["observed"],
                        f"{stat['expected_decimal']:,.2f}",
                        stat["sum_range_squared"],
                        "${:.3f}$".format(stat["log10_upper"]),
                    )
                )
            s = line["swaps"]
            base, exp = f"{s['tail']:.2e}".split("e")
            swaps.append(
                row(
                    label,
                    s["pairs"],
                    s["wins"],
                    s["losses"],
                    s["pairs"] - s["wins"] - s["losses"],
                    rf"${base}\times 10^{{{int(exp)}}}$",
                )
            )
        for key in ["match", "affinity"]:
            score = record["sheets"][key]
            sheets.append(
                row(
                    name,
                    key,
                    *(f"{score[k]:.7f}" for k in ["observed", "expected", "excess"]),
                    score["at_least"],
                    f"{score['p']:.7f}",
                )
            )
        models.append(model_row(name, r, record["sheets"]["match"]))
    models.append(r"\midrule")
    for seed, r in sorted(data["V12"].items()):
        models.append(model_row("V12 / " + seed, r, r["sheet_match"]))
    models.append(model_row("V13", data["V13"], data["V13"]["sheet_match"]))
    for label, rows in zip(
        ("Corpus", "Cells", "Order", "Swaps", "Sheets", "Models"),
        (counts, cells, orders, swaps, sheets, models),
        strict=True,
    ):
        define(label + "Rows", "\n".join(rows))
    return "\n".join(out)


if __name__ == "__main__":
    print(render(json.loads((Path(__file__).parents[1] / "results.json").read_text())))
