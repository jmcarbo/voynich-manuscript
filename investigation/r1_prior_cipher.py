"""Follow-up to both claims: can ANY fixed letter-by-letter cipher pass page-level vocabulary
through, or is Greshko's Naibbe cipher a special case? And does a message-free process with no
fitted page effects reach Montemurro & Zanette's score?

Cipher family: spaces dropped, letters regrouped at random into ones (17/36) and twos (as in
Naibbe), each letter written by one of h strings drawn at random (h = 1, 2, 6), so a token is
the string for a one or a two. h = 1 is a plain respaced verbose cipher. Every text gets its
own page-sized windows. A second version keeps word spaces and enciphers whole words (h = 1),
which equals the plaintext as far as word counts go.
  C with random choices: phi_TOP and page contrast P near 0 / 1, whatever the plaintext.
  C with page-dependent choice of strings: could reach the manuscript. That part of the
  variation would then carry no message.
  N, K: as the plaintext.  S: high.
Pure copying: each word is, with chance q, a word already on the page, else a draw from fixed
overall frequencies (Voynich words, no order, no page effects). No message.
"""

import sys

import numpy as np

from investigation.common import Line, natural_names, natural_text, save, tokens, voynich, words, wrap
from investigation.r1_prior_copying import analyse
from investigation.r1_prior_topics import STRATA, delta_i, profile


def encipher(ws, h, seed, need):
    rng = np.random.default_rng(seed)
    s, out, i = "".join(ws), [], 0
    while i < len(s) and len(out) < need:
        k = 1 if rng.random() < 17 / 36 else 2
        # zero-padded so that every token names its letters and the string chosen for each
        out.append("".join(f"{c}{rng.integers(h)}" for c in s[i:i + k]))
        i += k
    return out


def copier(lines, q, seed):
    rng = np.random.default_rng(seed)
    ws = np.array(words(lines))
    out, page, seen = [], None, []
    for x in lines:
        if x.page != page:
            page, seen = x.page, []
        row = [seen[rng.integers(len(seen))] if seen and rng.random() < q else str(ws[rng.integers(len(ws))])
               for _ in x.words]
        seen += row
        out.append(Line(x.page, x.para, row, x.start, x.end, x.meta))
    return out


def main():
    res = {"docstring": __doc__}
    frame = voynich()
    for k, where in STRATA.items():
        fr = voynich(**where)
        need = int(1.15 * len(words(fr)))
        v = profile(fr)
        for h in (1, 2, 6):
            rows = []
            for j, n in enumerate(natural_names()):
                e = encipher(tokens(natural_text(n)), h, j, need)
                if len(e) >= need:
                    lines = wrap(e, fr)
                    r = profile(lines)
                    rows.append((r["top"], r["mid"], analyse(lines, 2)["P_same"][0], n))
            a = np.array([r[:3] for r in rows])
            res[f"cipher/{k}/{h}"] = [list(r) for r in rows]
            print(k, "h=%d" % h, "texts", len(rows), "phi_top median %.3f max %.3f (%s)" % (np.median(a[:, 0]), a[:, 0].max(), rows[a[:, 0].argmax()][3]),
                  "| phi_mid %.3f max %.3f" % (np.median(a[:, 1]), a[:, 1].max()),
                  "| P_same %.3f max %.3f" % (np.median(a[:, 2]), a[:, 2].max()),
                  "| VOYNICH %.3f (%.3f) %.3f" % (v["top"], v["top_se"], v["mid"]), flush=True)
    for q in (0, .2, .3, .4, .6):
        r = np.array([[delta_i(words(copier(frame, q, s))[:cap], sc, 5) for cap in (10300, 32000) for sc in (200, 800)] for s in range(4)])
        res[f"copier/{q}"] = r.tolist()
        print("pure copier q=%.1f dI at 10300/200, 10300/800, 32000/200, 32000/800" % q, r.mean(0).round(3), "sd", r.std(0).round(3), flush=True)
    save("r1_prior_cipher", res)


if __name__ == "__main__":
    sys.exit(main())
