"""Shared code for r3_frontier_*: a writer who obeys the manuscript's edge habits inside whatever freedom a
cipher leaves, and the two-sided statistics that judge the result.

Edge abstraction as in r2_edge_lib: a token is (F, L), 17 first-glyph and 9 last-glyph codes (the 16 and 8
commonest in ZL, plus 'other'); 153 joint states. Frame: ZL lines of hand blocks A1, B2, B3, own line breaks;
sheets split once into a tuning half (0) and a held-out half (1) by r2_edge_lib.sheet_half.

HABIT FIELD (the no-message writer). Per hand block, a chain random field along each line over the 153 states:
  unary  U(F,L) interior tokens, Us(F,L) the line's first token, Ue(F,L) its last token (line habits);
  pairs  A[L_i, F_i+1]  Rule 1 (touching glyphs)
         B[F_i, F_i+1]  first-to-first, which contains Rule 2 (sh- then q-)
         C[L_i, L_i+1]  last-to-last.
  No coupling across line breaks. Tables are fitted by iterative proportional fitting on sampled texts so the
  field reproduces the tuning half's counts (clean lines only), and nothing else.
CIPHER WRITER: the same field with each token restricted to the glyph states of its cipher class (first glyph in
  class cF, last glyph in class cL); sampled exactly by forward filtering and backward sampling, i.e. the writer
  picks homophones with look-ahead to obey the habits as far as the class sequence allows. Five strength scalars
  (beta on A, gamma on B, delta on C, lamS and lamE on the line-edge terms) are refitted for EVERY construction,
  the no-message control included, on the tuning half, so all get the same help.
WORDS: a token's word is drawn from the tuning-half words of its block with the same (F, L), by frequency
  (middle carries nothing). HYBRID: the middle carries the letter's index inside its class: the words of each
  (F, L) cell are dealt into G groups balanced by frequency, the writer takes a word of the group named by the
  index; an empty group forces a coined word (one fixed new word per block, cell and group, reused).
"""
from collections import Counter

import numpy as np

from investigation import r1_crypt_lib as lib
from investigation import r2_edge_lib as E
from investigation.common import voynich
from investigation.r2_edge_frontier import H as entropy
from investigation.r2_edge_frontier import stats as edge_stats

NF1, NL1 = E.NF + 1, E.NL + 1
S = NF1 * NL1
SF, SL = np.repeat(np.arange(NF1), NL1), np.tile(np.arange(NL1), NF1)
BLOCKS = list(E.BLOCK)


def draw(W, rng):
    c = np.cumsum(W, 1)
    return np.minimum((c < rng.random(len(c))[:, None] * c[:, -1:]).sum(1), W.shape[1] - 1)


def bc(a, b, na, nb):
    return np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float)


class Frame:
    def __init__(self, edition="ZL"):
        self.t = t = E.Text(voynich(edition))
        self.half = E.sheet_half(t)
        self.words = np.full(t.shape, "", object)
        for r, x in enumerate(t.lines):
            self.words[r, :len(x.words)] = x.words
        j = np.arange(t.shape[1])
        n = t.n[:, None]
        self.pos = np.where(j == 0, 1, np.where(j == n - 1, 2, 0))  # 1 start, 2 end, 0 interior
        self.tok_sheet, self.tok_page = np.repeat(t.sheet, t.n), np.repeat(t.page, t.n)


def counts(F, L, n, clean):
    """Habit counts on clean lines: A, B, C pair tables, unary U, Us, Ue."""
    R, W = F.shape
    j = np.arange(W)
    pair = (j[None, :-1] < (n - 1)[:, None]) & clean[:, None]
    a, b = F[:, :-1][pair], F[:, 1:][pair]
    la, lb = L[:, :-1][pair], L[:, 1:][pair]
    s = F * NL1 + L
    live = (j[None, :] < n[:, None]) & clean[:, None]
    st = live & (j[None, :] == 0)
    en = live & (j[None, :] == (n - 1)[:, None]) & (n[:, None] >= 2)
    mid = live & ~st & ~en
    u = lambda m: np.bincount(s[m], minlength=S).astype(float)
    return [bc(la, b, NL1, NF1), bc(a, b, NF1, NF1), bc(la, lb, NL1, NL1), u(mid), u(st), u(en)]


class Field:
    """Habit tables of one block. x = (beta, gamma, delta, lamS, lamE)."""

    def __init__(self, tabs):
        self.A, self.B, self.C, self.U, self.Us, self.Ue = tabs

    def psi(self, x):
        b, g, d = x[:3]
        lp = b * self.A[np.ix_(SL, SF)] + g * self.B[np.ix_(SF, SF)] + d * self.C[np.ix_(SL, SL)]
        return np.exp(lp - lp.max())

    def unary(self, x):
        U = np.stack([self.U, self.U + x[3] * (self.Us - self.U), self.U + x[4] * (self.Ue - self.U)])
        return np.exp(U - U.max(1, keepdims=True))

    def sample(self, x, pos, n, allowed, rng):
        """pos (R,W) codes; allowed (R,W,S) bool or None. Returns states (R,W)."""
        Psi, Un = self.psi(x), self.unary(x)
        phi = Un[pos]
        if allowed is not None:
            phi = phi * allowed
        R, W, _ = phi.shape
        al = np.zeros_like(phi)
        a = phi[:, 0]
        al[:, 0] = a / a.sum(1, keepdims=True)
        for j in range(1, W):
            act = n > j
            if not act.any():
                break
            a = (al[act, j - 1] @ Psi) * phi[act, j]
            al[act, j] = a / np.maximum(a.sum(1, keepdims=True), 1e-300)
        out = np.zeros((R, W), int)
        for j in range(W - 1, -1, -1):
            last = n - 1 == j
            if last.any():
                out[last, j] = draw(al[last, j], rng)
            mid = n - 1 > j
            if mid.any():
                out[mid, j] = draw(al[mid, j] * Psi[:, out[mid, j + 1]].T, rng)
        return out


def fit_fields(fr, rows, rng, rounds=30):
    """IPF of one Field per block on the given rows (counts on clean lines)."""
    t, out = fr.t, {}
    for blk in BLOCKS:
        r = np.nonzero(rows & (t.block == blk))[0]
        n, clean, pos = t.n[r], t.clean[r], fr.pos[r]
        obs = counts(t.F[r], t.L[r], n, clean)
        tabs = [np.log(o + 1.0) * 0 for o in obs]
        f = Field(tabs)
        for k in range(rounds):
            m = 1 if k < rounds - 10 else 3
            got = [np.zeros_like(o) for o in obs]
            for _ in range(m):
                s = f.sample(np.ones(5), pos, n, None, rng)
                for g, c in zip(got, counts(s // NL1, s % NL1, n, clean)):
                    g += c / m
            eta = 0.25 if k < rounds - 10 else 0.12  # simultaneous updates oscillate above about 0.4
            for tab, o, g in zip(tabs, obs, got):
                tab += eta * np.log((o + 1.0) / (g + 1.0))
        out[blk] = f
    return out


# ---------------------------------------------------------------- cipher classes

def glyph_classes(fr, k, which, assign, rows):
    """glyph -> class. 'rank': frequency rank mod k. 'spread': glyphs sorted by their line-edge lift on the tuning
    half and dealt round robin, so every class holds line-start (or line-end) glyphs and ordinary ones."""
    n = NF1 if which == "F" else NL1
    if assign == "rank":
        return np.arange(n) % k
    t = fr.t
    X = t.F if which == "F" else t.L
    p = 1 if which == "F" else 2
    m = rows[:, None] & t.mask
    a = np.bincount(X[m & (fr.pos == p)], minlength=n) + 1.0
    b = np.bincount(X[m & (fr.pos == 0)], minlength=n) + 1.0
    lift = np.log(a / a.sum()) - np.log(b / b.sum())
    out = np.zeros(n, int)
    out[np.argsort(-lift)] = np.arange(n) % k
    return out


class Plain:
    """Plaintext letters (r1 latin_letters: 23 letters) in frame order, as letter pairs per message token."""

    def __init__(self, fr, text):
        letters = lib.latin_letters(text)
        rank = {x: i for i, (x, _) in enumerate(Counter(letters).most_common())}
        self.nlet = len(rank)
        self.letters = np.array([rank[x] for x in letters])
        self.fr = fr

    def classes(self, kF, kL, q, sheet, trans, seed):
        """Per token: class cF, cL (-1 null) and within-class index iF, iL (letter's key value // k)."""
        fr, rng = self.fr, np.random.default_rng(seed)
        n = len(fr.tok_sheet)
        null = rng.random(n) < q
        slot = np.nonzero(~null)[0]
        a = self.letters[:2 * len(slot)].reshape(-1, 2).copy()
        if trans:
            for p in np.unique(fr.tok_page[slot]):
                k = np.nonzero(fr.tok_page[slot] == p)[0]
                a[k] = a[rng.permutation(k)]
        key = np.tile(np.arange(64), (fr.tok_sheet.max() + 1, 1))
        if sheet:
            key = np.array([rng.permutation(64) for _ in range(fr.tok_sheet.max() + 1)])
        c = np.full((4, n), -1)
        vF, vL = key[fr.tok_sheet[slot], a[:, 0]], key[fr.tok_sheet[slot], a[:, 1]]
        c[0, slot], c[1, slot], c[2, slot], c[3, slot] = vF % kF, vL % kL, vF // kF, vL // kL
        rate = (1 - null.mean()) * entropy(Counter(zip(c[0, slot], c[1, slot])))
        return c, rate


def allowed(fr, rows, cls, gF, gL):
    """(R,W,S) mask for the given rows: state allowed if its F glyph is in class cF and L glyph in class cL."""
    t = fr.t
    cF, cL = np.full(t.shape, -1), np.full(t.shape, -1)
    cF[t.mask], cL[t.mask] = cls[0], cls[1]
    cF, cL = cF[rows], cL[rows]
    okF = (gF[SF][None, None, :] == cF[:, :, None]) | (cF[:, :, None] < 0)
    okL = (gL[SL][None, None, :] == cL[:, :, None]) | (cL[:, :, None] < 0)
    return okF & okL


def generate(fr, fields, xs, rows, rng, cls=None, gF=None, gL=None):
    """Full-size F, L arrays; rows outside `rows` keep zeros. xs: {block: 5 scalars}."""
    t = fr.t
    F, L = np.zeros(t.shape, int), np.zeros(t.shape, int)
    for blk in BLOCKS:
        r = np.nonzero(rows & (t.block == blk))[0]
        if not len(r):
            continue
        al = None if cls is None else allowed(fr, np.isin(np.arange(len(t.n)), r), cls, gF, gL)
        s = fields[blk].sample(np.asarray(xs[blk], float), fr.pos[r], t.n[r], al, rng)
        F[r], L[r] = s // NL1, s % NL1
    return F, L


# ---------------------------------------------------------------- statistics

def raw(F, L, fr, rows):
    """Plug-in values used for fitting strengths (mbit), per block: T, F1, L1, ST, EN."""
    t, out = fr.t, {}
    j = np.arange(t.shape[1])
    for blk in BLOCKS:
        m = rows & (t.block == blk) & t.clean
        pair = (j[None, :-1] < (t.n - 1)[:, None]) & m[:, None]
        F0, F1, L0, L1 = F[:, :-1][pair], F[:, 1:][pair], L[:, :-1][pair], L[:, 1:][pair]
        live = (j[None, :] < t.n[:, None]) & m[:, None] & (t.n[:, None] >= 3)
        if not pair.any():
            out[blk] = np.zeros(5)
            continue
        st, en = (fr.pos == 1)[live].astype(int), (fr.pos == 2)[live].astype(int)
        out[blk] = np.array([E.mi(L0, F1, 0 * L0), E.mi(F1, F0, L0), E.mi(L1, L0, F1),
                             E.mi(F[live], st, 0 * st), E.mi(L[live], en, 0 * en)])
    return out


def rule2(F, L, fr, rows, detail=False):
    """Rule 2 in reading order. E(a->b) = sum over pairs with F_i = a of P(F_i+1 = b | L_i), P from the same pairs.
    S2 = ln[(O/E)(sh->q) / (O/E)(ch->q)];  S2rev = ln[(O/E)(q->sh) / (O/E)(q->ch)]. Pooled over blocks."""
    t = fr.t
    j = np.arange(t.shape[1])
    q, ch, sh = (t.Fn.index(g) for g in ("q", "ch", "sh"))
    O, Ex = np.zeros((NF1, NF1)), np.zeros((NF1, NF1))
    for blk in BLOCKS:
        m = rows & (t.block == blk) & t.clean
        pair = (j[None, :-1] < (t.n - 1)[:, None]) & m[:, None]
        F0, F1, L0 = F[:, :-1][pair], F[:, 1:][pair], L[:, :-1][pair]
        P = bc(L0, F1, NL1, NF1)
        P /= np.maximum(P.sum(1, keepdims=True), 1)
        O += bc(F0, F1, NF1, NF1)
        Ex += bc(F0, L0, NF1, NL1) @ P
    r = lambda a, b: (O[a, b] + 0.5) / (Ex[a, b] + 0.5)
    out = {"S2": float(np.log(r(sh, q) / r(ch, q))), "S2rev": float(np.log(r(q, sh) / r(q, ch)))}
    if detail:
        out["raw_reading_order"] = {f"{x}->{y}": [int(O[a, b]), round(float(Ex[a, b]), 1)]
                                    for x, a in (("sh", sh), ("ch", ch), ("q", q)) for y, b in (("q", q), ("sh", sh), ("ch", ch))}
    return out


def lexicon(fr, rows):
    """Per block and (F, L) cell: word types and counts on the given rows."""
    t, lex = fr.t, {}
    for blk in BLOCKS:
        m = (rows & (t.block == blk))[:, None] & t.mask
        c = Counter(zip(t.F[m].tolist(), t.L[m].tolist(), fr.words[m].tolist()))
        cell = {}
        for (f, l, w), k in c.items():
            cell.setdefault((f, l), []).append((w, k))
        lex[blk] = {k: sorted(v, key=lambda z: -z[1]) for k, v in cell.items()}
    return lex


def realise(fr, lex, F, L, rows, rng, idx=None, G=None, fresh=False, rho=0.0):
    """Word per token on `rows`. idx: per-token group index (hybrid) with G groups per cell. Returns (words, coined share)."""
    t = fr.t
    Wd = np.full(t.shape, "", object)
    coined, total = 0, 0
    for blk in BLOCKS:
        m = (rows & (t.block == blk))[:, None] & t.mask
        rr, cc = np.nonzero(m)
        f, l = F[rr, cc], L[rr, cc]
        g = None if idx is None else idx[rr, cc]
        for (a, b) in set(zip(f.tolist(), l.tolist())):
            k = np.nonzero((f == a) & (l == b))[0]
            items = lex[blk].get((a, b), [])
            if g is None:
                if not items:
                    Wd[rr[k], cc[k]] = f"*{blk}.{a}.{b}"
                    coined += len(k)
                    continue
                w = np.array([x[0] for x in items], object)
                p = np.array([x[1] for x in items], float)
                Wd[rr[k], cc[k]] = w[rng.choice(len(w), len(k), p=p / p.sum())]
            else:
                groups = [[] for _ in range(G)]
                mass = np.zeros(G)
                for w, c in items:
                    h = int(np.argmin(mass))
                    groups[h].append((w, c))
                    mass[h] += c
                for h in np.unique(g[k]):
                    kk = k[g[k] == h]
                    if not groups[h]:
                        Wd[rr[kk], cc[kk]] = [f"*{blk}.{a}.{b}.{h}" + (f".{z}" if fresh else "") for z in range(len(kk))]
                        coined += len(kk)
                        continue
                    w = np.array([x[0] for x in groups[h]], object)
                    p = np.array([x[1] for x in groups[h]], float)
                    Wd[rr[kk], cc[kk]] = w[rng.choice(len(w), len(kk), p=p / p.sum())]
                    if rho > 0:  # the writer spells a brand-new word for this index with probability rho
                        z = kk[rng.random(len(kk)) < rho]
                        Wd[rr[z], cc[z]] = [f"+{blk}.{a}.{b}.{h}.{rng.integers(1 << 40)}" for _ in z]
                        coined += len(z)
            total += len(k)
    return Wd, coined / max(total, 1)


def word_stats(fr, Wd, F, L, rows, rng, reps=10):
    """PAIR: coincidences of adjacent word pairs (sum c(c-1)/2 over bigram types, clean lines) divided by the
    mean under permutation of words within page among tokens with the same (F, L) (edges fixed), pooled over
    blocks. HAP: share of tokens whose type occurs once in its block on these rows. TTR: types per token."""
    t = fr.t
    j = np.arange(t.shape[1])
    X, N, hap, ttr, tok = 0.0, np.zeros(reps), 0, 0, 0
    for blk in BLOCKS:
        m = rows & (t.block == blk)
        live = (j[None, :] < t.n[:, None]) & m[:, None]
        ids = np.unique(Wd[live], return_inverse=True)[1]
        c = np.bincount(ids)
        hap += int((c == 1).sum())
        ttr += len(c)
        tok += len(ids)
        mc = m & t.clean
        lv = (j[None, :] < t.n[:, None]) & mc[:, None]
        wid = np.full(t.shape, -1)
        wid[lv] = np.unique(Wd[lv], return_inverse=True)[1]
        pair = (j[None, :-1] < (t.n - 1)[:, None]) & mc[:, None]
        V = wid.max() + 1

        def coinc(w):
            k = np.bincount((w[:, :-1][pair] * V + w[:, 1:][pair]))
            return float((k * (k - 1) / 2).sum())

        X += coinc(wid)
        grp = (np.repeat(np.arange(t.shape[0])[:, None], t.shape[1], 1) * 0 + t.page[:, None]) * 10000 + F * 100 + L
        for i in range(reps):
            w2 = wid.copy()
            p = E.page_shuffle(grp[lv], rng)
            w2[lv] = wid[lv][p]
            N[i] += coinc(w2)
    return {"PAIR": X / N.mean(), "PAIR_sd": float(X * N.std(ddof=1) / N.mean() ** 2), "HAP": hap / tok, "TTR": ttr / tok}


def all_stats(fr, F, L, rows, rng, Wd=None):
    t = E.from_codes(fr.t, F, L)
    s = {k: v[0] for k, v in edge_stats(t, rows, rng).items()}
    s.update(rule2(F, L, fr, rows))
    rw = E.by_block(fr.t, lambda r: np.zeros(5))  # weights only
    v = raw(F, L, fr, rows)
    w = np.array([int((rows & (fr.t.block == b))[:, None].__and__(fr.t.mask).sum()) for b in BLOCKS], float)
    st = sum(wi * v[b] for wi, b in zip(w / w.sum(), BLOCKS))
    s["ST"], s["EN"] = float(st[3]), float(st[4])
    if Wd is not None:
        s.update(word_stats(fr, Wd, F, L, rows, rng))
    del rw
    return s


def fit_strength(fr, fields, rows, rng, cls=None, gF=None, gL=None, iters=6, fix=None):
    """Five scalars per block, multiplicative moment matching of raw T, F1, L1, ST, EN on `rows`.
    fix: dict index -> value held fixed (e.g. {1: 0.0} removes the first-to-first habit)."""
    target = raw(fr.t.F, fr.t.L, fr, rows)
    xs = {b: np.ones(5) for b in BLOCKS}
    for b in BLOCKS:
        for i, v in (fix or {}).items():
            xs[b][i] = v
    for _ in range(iters):
        F, L = generate(fr, fields, xs, rows, rng, cls, gF, gL)
        got = raw(F, L, fr, rows)
        for b in BLOCKS:
            ratio = np.clip((target[b] + 1.0) / (got[b] + 1.0), 0.25, 4.0)
            xs[b] = np.clip(xs[b] * ratio ** 0.5, 0.0, 8.0)
            for i, v in (fix or {}).items():
                xs[b][i] = v
    F, L = generate(fr, fields, xs, rows, rng, cls, gF, gL)
    got = raw(F, L, fr, rows)
    resid = float(np.mean([np.abs(np.log((got[b] + 1) / (target[b] + 1))).max() for b in BLOCKS]))
    return xs, resid
