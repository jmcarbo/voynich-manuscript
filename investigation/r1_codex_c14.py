"""Recalibrate the four published parchment measurements (fraction modern, sigma; as listed by Zandbergen,
voynich.nu/extra/carbon.html, from Hodgins) with IntCal20. Usage: python -m investigation.r1_codex_c14 intcal20.14c
Predictions: old stock from several periods, or a modern assembly of mixed leaves, may give scattered ages
(large chi-square). One purchase in the early 1400s gives agreement. Dates skin, never ink or text.
"""
import sys
import numpy as np
from scipy.stats import chi2
from investigation.common import save
D = {"f8": (.9409, .0044), "f26": (.9380, .0041), "f47": (.9389, .0041), "f68": (.9338, .0041)}
c = np.array([[float(x) for x in l.split(",")[:3]] for l in open(sys.argv[1]) if l[0] != "#" and l.strip()]); c = c[::-1]
yr = np.arange(1200, 1700); bp = 1950 - yr; mu = np.interp(bp, c[:, 0], c[:, 1]); sg = np.interp(bp, c[:, 0], c[:, 2])
def post(items):
    L = np.zeros(len(yr)); f = np.exp(-mu / 8033); sf = f * sg / 8033
    for x, s in items: L += -.5 * ((x - f) ** 2 / (s ** 2 + sf ** 2)) - .5 * np.log(s ** 2 + sf ** 2)
    p = np.exp(L - L.max()); return p / p.sum()
def hpd(p, m=.954):
    i = np.argsort(-p); k = i[:np.searchsorted(np.cumsum(p[i]), m) + 1]; y = np.sort(yr[k]); cut = np.where(np.diff(y) > 1)[0]
    return [[int(a[0]), int(a[-1])] for a in np.split(y, cut + 1)]
x = np.array(list(D.values())); w = 1 / x[:, 1] ** 2; m = (w * x[:, 0]).sum() / w.sum(); X = float((w * (x[:, 0] - m) ** 2).sum())
r = {"chi2_df3": round(X, 2), "p_same_age": round(float(chi2.sf(X, 3)), 2), "all_four_95": hpd(post(D.values())), "p_after_1450_uniform_1200_1700": float(f"{post(D.values())[yr > 1450].sum():.2g}")}
r |= {f"{k}_95": hpd(post([v])) for k, v in D.items()} | {f"without_{k}": hpd(post([v for j, v in D.items() if j != k])) for k in D}
print(r); save("r1_codex_c14", r)
