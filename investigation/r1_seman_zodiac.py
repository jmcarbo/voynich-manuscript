"""Do the ~30 labels of each zodiac panel behave like a calendar or degree list?

 Z1 a series repeated in every sign (day numbers, degrees) needs ~30 types used ~12 times each,
    and the same order in every sign (up to starting point and direction): N,C(monoalphabetic),K.
 Z2 a list of names (saints, stars) needs distinct labels inside a panel and between panels.
 Z3 copying with changes (S) makes NEIGHBOURING labels alike; a list of names does not.
    Statistic: mean similarity (difflib ratio) of ring neighbours, labels permuted within ring.
 Z4 a weekly letter cycle needs similarity at lag 7. All lags 1-10 are reported.
 Z5 same-panel labels alike beyond panel exchange (near_dup), restricted to non-neighbours.
Controls: real calendar and name lists with the same ring sizes: Latin ordinals 1-30 in every sign;
Macer names; and labels dealt from the Voynich label pool (built-in null).
"""
from difflib import SequenceMatcher

from investigation.r1_seman_labels import *


def rings(edition):
    """labels in transcription order, split where the ring changes (new @Lz)"""
    text = verified(DATA / NAMES[edition]); out = []
    for line in text.splitlines():
        r = re.fullmatch(r"<([^.>]+)\.([^,>]+),([^>]+)>\s*(.*)", line)
        if not r or r[3][1:] != "Lz": continue
        ws = [w for p in segments(re.sub(r"<![^>]*>", "", r[4]))[0] for w in p]
        if r[3][0] == "@" or not out or out[-1][0] != r[1]: out.append((r[1], []))
        out[-1][1].append("".join(ws))
    return [(p, [w for w in x if w]) for p, x in out]


def simmat(ws):
    ix = {w: i for i, w in enumerate(sorted(set(ws)))}; v = list(ix); S = np.eye(len(v))
    for i in range(len(v)):
        for j in range(i): S[i, j] = S[j, i] = SequenceMatcher(None, v[i], v[j], autojunk=False).ratio()
    k = np.array([ix[w] for w in ws]); return S[np.ix_(k, k)]


def study(R, reps=1000):
    ws = [w for _, r in R for w in r]; S = simmat(ws); page = np.repeat([p for p, _ in R], [len(r) for _, r in R]); ring = np.repeat(np.arange(len(R)), [len(r) for _, r in R])
    idx = [np.where(ring == i)[0] for i in range(len(R)) if (ring == i).sum() >= 4]; out = {"labels": len(ws), "types": len(set(ws)), "rings": len(idx)}
    def lag(order, L): return np.concatenate([S[order[i][:-L], order[i][L:]] for i in range(len(order)) if len(order[i]) > L]).mean()
    nul = [[rng.permutation(i) for i in idx] for _ in range(reps)]
    for L in range(1, 11):
        o = lag(idx, L); n = np.array([lag(x, L) for x in nul]); out[f"lag{L}"] = [round(float((o - n.mean()) / n.std()), 2), round(float((1 + (n >= o).sum()) / (1 + reps)), 3)]
    out["lag1_mean_vs_null"] = [round(float(lag(idx, 1)), 3), round(float(np.mean([lag(x, 1) for x in nul])), 3)]
    # panel cohesion: same panel vs different panel, whole-label exchange null
    pid = np.unique(page, return_inverse=True)[1]; same = pid[:, None] == pid[None]; d = abs(np.subtract.outer(np.arange(len(ws)), np.arange(len(ws)))); far = d > 3
    def coh(q): s = (q[:, None] == q[None]) & far; return S[s].mean() - S[~(q[:, None] == q[None])].mean()
    o = coh(pid); n = np.array([coh(rng.permutation(pid)) for _ in range(300)]); out["panel_cohesion_nonneighbours"] = [round(float(o), 4), "z=%.1f" % ((o - n.mean()) / n.std()), round(float((1 + (n >= o).sum()) / 301), 3)]
    # cross-sign alignment: best rotation/direction match of label similarity, panels as single cycles
    P = [np.where(pid == i)[0] for i in range(pid.max() + 1)]
    def align(PP):
        t = []
        for a in range(len(PP)):
            for b in range(a):
                m = min(len(PP[a]), len(PP[b])); X = S[np.ix_(PP[a][:m], PP[b][:m])]
                t.append(max(np.trace(np.roll(Y, k, 1)) / m for Y in (X, X[:, ::-1]) for k in range(m)))
        return np.mean(t)
    o = align(P); n = np.array([align([rng.permutation(p) for p in P]) for _ in range(60)]); out["cross_sign_alignment"] = [round(float(o), 3), round(float(n.mean()), 3), "z=%.1f" % ((o - n.mean()) / n.std()), round(float((1 + (n >= o).sum()) / 61), 3)]
    # adjacent panels in book order alike?
    C = np.array([[S[np.ix_(a, b)].mean() for b in P] for a in P]); out["dup"] = dup([[ws[i] for i in p] for p in P])
    return out


if __name__ == "__main__":
    res = {}
    for ed in ("ZL", "IT"):
        R = rings(ed); order = []
        for p, _ in R: order.append(p)
        res[f"{ed} zodiac"] = study(R); print(ed, [(p, len(r)) for p, r in R]); print(res[f"{ed} zodiac"], flush=True)
    R = rings("ZL"); sizes = [(p, len(r)) for p, r in R]
    tens = ["", "decima", "vicesima", "tricesima"]; ones = ["", "prima", "secunda", "tertia", "quarta", "quinta", "sexta", "septima", "octava", "nona"]
    o30 = [(tens[k // 10] + ones[k % 10]) for k in range(1, 31)]; out, seen = [], Counter()
    for p, n in sizes: out.append((p, [o30[(seen[p] + i) % 30] for i in range(n)])); seen[p] += n
    res["MSG Latin ordinals 1-30 in every sign"] = study(out, 300)
    V = tokens(natural_text("la_vulgate_nt")); names = [w for w, c in Counter(V).items()]
    pool = [w for w in tokens(natural_text("la_macer_herbal"))]; heads = [tokens(t)[0] for t in macer()]
    caps = [w.lower() for w in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{3,}", natural_text("la_vulgate_nt"))]; caps = list(OrderedDict.fromkeys(caps))
    i, out = 0, []
    for p, n in sizes: out.append((p, caps[i:i + n])); i += n
    res[f"MSG proper names in Vulgate order ({len(caps)} available)"] = study([x for x in out if len(x[1])], 300)
    text = words(voynich("ZL", H="1", L="A", I="P")); i, out = 0, []
    for p, n in sizes: out.append((p, text[i:i + n])); i += n
    res["Voynich pharma running text as labels"] = study(out, 300)
    t = words(generated("timm")); i, out = 0, []
    for p, n in sizes: out.append((p, t[i * 3:i * 3 + n])); i += n
    res["NONE timm running text as labels"] = study(out, 300)
    for k, v in res.items():
        print(k); print("   ", v)
    save("r1_seman_zodiac", res)
