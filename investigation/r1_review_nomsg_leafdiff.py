"""Follow-up to r1_review_nomsg_pagejump: is the leaf-boundary excess real?
Difference (other leaf minus same leaf) of the page-jump ratio with a paired page bootstrap,
and the split of 'other leaf' into the next folio (n+1) and a skip (pages missing or of another
hand/section between). Also Bio (hand 2) and Stars (hand 3) pages, where every side is not a new
picture subject in the herbal sense.
"""
import re
import numpy as np
from investigation.common import save, voynich
from investigation import r1_review_nomsg_pagejump as J

def kind3(a, b):
    fa, fb = int(re.match(r"f(\d+)", a)[1]), int(re.match(r"f(\d+)", b)[1])
    return 0 if fa == fb else (1 if fb == fa + 1 else 2)

def run(lines, boot=400):
    names, U = J.units(lines)
    orig, oc = J.kind, J.CLASSES; J.kind = lambda a, b: kind3(a, b); J.CLASSES = (("same leaf", 0), ("next folio", 1), ("skip", 2))
    try:
        out = J.jump(names, U, boot=boot)
    finally:
        J.kind, J.CLASSES = orig, oc
    return out

if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        for tag, w in (("HerbalA", dict(L="A", H="1", I="H")), ("Bio", dict(L="B", H="2", I="B")), ("Stars", dict(L="B", H="3", I="S"))):
            names, U = J.units(voynich(ed, **w))
            cls = np.array([kind3(names[i], names[i + 1]) for i in range(len(U) - 1)])
            r = run(voynich(ed, **w))
            res[f"{ed} {tag}"] = r
            print(ed, tag, {t: (v["cuts"], {k: v[k] for k in ("all", "near", "nearrare")}) for t, v in r.items()}, flush=True)
    save("r1_review_nomsg_leafdiff", res)
