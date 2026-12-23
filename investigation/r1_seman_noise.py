"""How much free variation would hide a readable herbal's page topics as well as Herbal A does?

N or C survives the rare-pair result only if one word is written in several ways. Each token of a
readable text is altered in one random letter with probability p, then R2 and Rnear are measured on
the 95 Herbal A pages. Prediction: R2 falls with p while Rnear stays high, because variants of a page
word remain on the page. The manuscript's pair (R2, Rnear) shows which p would be needed, if any.
A second treatment draws each word's written form from m fixed homophones of the same shape-less kind.
"""
from investigation.r1_seman_rarepairs import *

if __name__ == "__main__":
    fr = voynich("ZL", L="A", H="1", I="H"); res = {}
    for ed in ("ZL", "IT"): r = R(pages(voynich(ed, L="A", H="1", I="H")), 200); res[ed] = [float(r["R2"]), r["R2_ci"], float(r["Rnear"]), r["Rnear_ci"]]; print(ed, res[ed])
    for n in ("la_macer_herbal", "de_herbarium", "nl_cruydeboeck", "en_culpeper_herbal", "la_pliny", "la_abbrev_pliny", "ar_avicenna"):
        ws = tokens(natural_text(n))[:12000]; al = list("".join(ws)); out = {}
        for p in (0, .25, .5, .75, .9):
            x = []
            for _ in range(5):
                v = []
                for w in ws:
                    if rng.random() < p: k = rng.integers(len(w)); w = w[:k] + al[rng.integers(len(al))] + w[k + 1:]
                    v.append(w)
                r = R(pages(wrap(v, fr)), 2); x.append((r["R2"] or 0, r["Rnear"] or 0))
            out[f"vary {p}"] = np.mean(x, 0).round(2).tolist()
        for m in (3, 10):
            x = []
            for _ in range(5): r = R(pages(wrap([w + "abcdefghij"[rng.integers(m)] * 3 for w in ws], fr)), 2); x.append((r["R2"] or 0, r["Rnear"] or 0))
            out[f"homophones {m}"] = np.mean(x, 0).round(2).tolist()
        res[n] = out; print(n, out)
    save("r1_seman_noise", res)
