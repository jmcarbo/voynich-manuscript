"""Reviewer (statistics lens): re-run an expert script with save() replaced by a comparison
against the stored result, so nobody's file is overwritten.
Usage: python -m investigation.r1_review_stats_rerun module [args...]"""
import json
import runpy
import sys
from pathlib import Path

import investigation.common as C

HERE = Path(__file__).parent / "results"


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from leaves(v, path + (str(i),))
    else:
        yield path, x


def compare(name, result):
    f = HERE / f"{name}.json"
    new = dict(leaves(json.loads(json.dumps(result))))
    old = dict(leaves(json.loads(f.read_text()))) if f.exists() else {}
    both = [k for k in new if k in old]
    num = [(k, old[k], new[k]) for k in both if isinstance(new[k], (int, float)) and isinstance(old[k], (int, float))]
    bad = [(k, a, b) for k, a, b in num if abs(a - b) > 1e-6 * max(1, abs(a))]
    print(f"@@ {name}: numeric leaves compared {len(num)}, differing {len(bad)}, new keys {len(new) - len(both)}, missing {len(old) - len(both)}", flush=True)
    for k, a, b in sorted(bad, key=lambda t: -abs(t[1] - t[2]))[:8]:
        print("   @@", "/".join(k), a, "->", b)


if __name__ == "__main__":
    C.save = compare
    mod, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_module(f"investigation.{mod}", run_name="__main__", alter_sys=False)
