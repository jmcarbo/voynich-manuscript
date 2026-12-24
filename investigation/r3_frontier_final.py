"""Assembles r3_frontier_sweep, _extra, _read and _ngram into the frontier: words a key-holding reader recovers
(other-author letter model, no word boundaries) against held-out two-sided misfit, per plaintext language.
Writes investigation/results/r3_frontier.json and a static SVG (scratchpad r3_frontier/frontier.svg).
'Passes everything' = all 9 two-sided statistics inside their control-set bands on held-out sheets AND, where it was
tested, higher-order compatible (r3_frontier_ngram). Readability is the fold's (r3_frontier_read); hybrids read 100%.
Run: python -m investigation.r3_frontier_final
"""
import json
import math

import numpy as np

from investigation.common import save
from investigation.r3_frontier_sweep import KEYS, LANGS, SCR

LG = {"la_pliny": "la", "it_dante": "it", "de_herbarium": "de", "en_culpeper_herbal": "en"}
NAME = {"la": "Latin (Pliny)", "it": "Italian (Dante)", "de": "German (herbal)", "en": "English (Culpeper)"}
COL = {"reading order, one key": "#257de0", "with nulls": "#f47230", "sheet keys or page transposition": "#00b894"}


def family(var):
    if var.startswith("nulls"):
        return "with nulls"
    if var in ("sheetkeys", "transposed"):
        return "sheet keys or page transposition"
    return "reading order, one key"


def svg(rows):
    W, H, pw, ph, ml, mt = 980, 300, 210, 190, 50, 40
    x = lambda m: ml + pw * (math.log10(min(max(m, 0.5), 30)) - math.log10(0.5)) / (math.log10(30) - math.log10(0.5))
    y = lambda r: mt + ph * (1 - r)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H + 60}" font-family="sans-serif" font-size="11" fill="#191919">',
           f'<rect width="{W}" height="{H + 60}" fill="#ffffff"/>',
           '<text x="10" y="18" font-size="13">Edge ciphers on held-out sheets: share of plaintext words a key-holding reader recovers (no word spaces) against two-sided misfit</text>']
    for p, lg in enumerate(("la", "it", "de", "en")):
        ox = p * 235
        g = f'<g transform="translate({ox},0)">'
        g += f'<text x="{ml}" y="{mt - 8}" font-size="12">{NAME[lg]}</text>'
        g += f'<rect x="{ml}" y="{mt}" width="{x(1) - ml}" height="{ph}" fill="#f2f2f2"/>'
        for m in (0.5, 1, 3, 10, 30):
            g += f'<line x1="{x(m)}" x2="{x(m)}" y1="{mt + ph}" y2="{mt + ph + 4}" stroke="#666666"/><text x="{x(m)}" y="{mt + ph + 15}" text-anchor="middle" fill="#666666">{m:g}</text>'
        for r in (0, 0.5, 0.8, 1):
            g += f'<line x1="{ml - 4}" x2="{ml + pw}" y1="{y(r)}" y2="{y(r)}" stroke="{"#666666" if r == 0.8 else "#dddddd"}" stroke-dasharray="{"3,3" if r == 0.8 else ""}"/>'
            if p == 0:
                g += f'<text x="{ml - 6}" y="{y(r) + 4}" text-anchor="end" fill="#666666">{int(100 * r)}%</text>'
        g += f'<line x1="{x(1)}" x2="{x(1)}" y1="{mt}" y2="{mt + ph}" stroke="#666666"/>'
        for r in rows:
            if r["lang"] != lg:
                continue
            if r["family"] == "hybrid":
                g += f'<rect x="{x(r["misfit"]) - 4}" y="{y(1.0) - 4}" width="8" height="8" fill="none" stroke="#191919" stroke-width="1.5"/>'
            else:
                g += f'<circle cx="{x(r["misfit"])}" cy="{y(r["words"])}" r="4" fill="{COL[r["family"]]}" stroke="#ffffff" stroke-width="1.5"/>'
        g += f'<text x="{ml + pw / 2}" y="{mt + ph + 30}" text-anchor="middle" fill="#666666">misfit (1 = edge of band; log scale)</text></g>'
        out.append(g)
    lx = 50
    for k, c in COL.items():
        out.append(f'<circle cx="{lx}" cy="{H + 25}" r="4" fill="{c}"/><text x="{lx + 8}" y="{H + 29}">{k}</text>')
        lx += 10 + 7 * len(k) + 30
    out.append(f'<rect x="{lx - 4}" y="{H + 21}" width="8" height="8" fill="none" stroke="#191919" stroke-width="1.5"/><text x="{lx + 8}" y="{H + 29}">hybrid (middle carries the rest)</text>')
    out.append(f'<text x="50" y="{H + 50}" fill="#666666">Shaded: passes all 9 statistics. Dashed: 80% of words (readable). Y axis: words recovered, other-author 6-gram reader.</text></svg>')
    return "\n".join(out)


if __name__ == "__main__":
    base = json.loads((SCR / "sweep_base.json").read_text())
    read = json.loads((SCR / "read.json").read_text())
    extra = json.loads((SCR / "extra.json").read_text())
    ng = json.loads((SCR / "ngram.json").read_text()).get("summary", {})
    ms, bd = base["ms_held"], base["bands"]
    rows = []

    def add(lang, key, r, fam=None, judge="judge"):
        fold, var = key.split(":")
        ho = ng.get(f"{lang}:{key.replace(':', '_')}")
        j = r[judge]
        wr = 1.0 if fam == "hybrid" else read[LG[lang]][fold]["words"]
        h = r.get("held", {})
        zc = {k: round((h[k] - bd[k]["ctrl_mean"]) / (math.sqrt(2) * max(bd[k]["ctrl_sd"], 1e-9)), 1) for k in KEYS if k in h and fam != "hybrid"}
        rows.append({"lang": LG[lang], "construction": key + ("+hybrid" if fam == "hybrid" else ""), "family": fam or family(var),
                     "rate_bits": r["rate_bits"], "misfit": j["misfit"], "fails": j["fails"], "strict_fails": j["strict_fails"],
                     "words": wr, "HO": None if ho is None else {"compatible": ho["compatible"], "disfavoured": ho["disfavoured"],
                                                               "z_held": ho["held"]["z_vs_ZL"], "z_swap": ho["swap"]["z_vs_ZL"]},
                     "z_vs_control": zc, "pass": j["pass"] and (ho is None or ho["compatible"])})

    for lang in LANGS:
        sw = json.loads((SCR / f"sweep_{lang}.json").read_text())
        for key, r in sw.items():
            add(lang, key, r)
            if "hybrid_judge" in r:
                add(lang, key, r, "hybrid", "hybrid_judge")
        for k, r in extra["nulls"].items():
            l2, key = k.split("|")
            if l2 == lang:
                add(lang, key, r)
    best = {}
    for lg in ("la", "it", "de", "en"):
        ok = [r for r in rows if r["lang"] == lg and r["pass"]]
        b = max(ok, key=lambda r: (r["words"], r["rate_bits"]))
        best[lg] = {k: b[k] for k in ("construction", "rate_bits", "words", "misfit", "HO")}
        best[lg]["HO_tested"] = b["HO"] is not None
    n_scored = len([r for r in rows])
    out = {"manuscript_held": {k: ms[k] for k in KEYS + ["F1s", "O1", "TTR"]}, "rule2_raw_reading_order_obs_exp": ms["raw_reading_order"],
           "IT_held": {k: base["IT_held"][k] for k in KEYS}, "IT_judge": base["IT_judge"]["misfit_by_stat"],
           "bands": bd, "control_judges": [(j["misfit"], j["strict_fails"]) for j in base["ctrl_judge"]],
           "control_without_first_to_first": {"held": {k: base["ctrl_noB"][k] for k in KEYS}, "fails": base["ctrl_noB_judge"]["fails"]},
           "frontier": rows, "most_readable_passing": best, "readability": read, "hybrid_rho": extra["hybrid_rho"],
           "free_choice_bits_per_token": extra["bits"], "higher_order": ng,
           "tests": {"constructions_scored": n_scored, "statistics_each": len(KEYS), "ngram_texts": len(ng)}}
    for r in rows:  # keep the file under 60 KB
        z = r.pop("z_vs_control", None)
        if r["pass"] and any(r["construction"] == best[r["lang"]]["construction"] for _ in [0]):
            best[r["lang"]]["z_vs_control"] = z
        if r["HO"] is None or r["family"] == "hybrid":  # a hybrid's edges are its edge cipher's: HO is on that row
            r.pop("HO")
        r.pop("strict_fails") if r["family"] == "hybrid" else None
    out["readability"] = {lg: {k: ({kk: vv for kk, vv in v.items() if kk not in ("sample", "by_passage")} if isinstance(v, dict) else v)
                               for k, v in d.items()} for lg, d in read.items()}
    out["higher_order"] = ng
    save("r3_frontier", out)
    (SCR / "frontier.svg").write_text(svg(rows))
    print("most readable passing", json.dumps(best, indent=0))
    for r in sorted(rows, key=lambda r: (r["lang"], -r["words"], r["misfit"])):
        print(r["lang"], f"{r['construction']:24s} rate {r['rate_bits']:4.2f} words {r['words']:.2f} misfit {r['misfit']:5.2f} pass {r['pass']!s:5s} fails {r['fails']} HO {r['HO']}")
    print("size", len(json.dumps(out)))
