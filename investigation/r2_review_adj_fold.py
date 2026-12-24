"""Adjudicator check: can the folded edge channel of edge-2 be read? The fitted ciphers fold the plaintext letter
stream (frequency rank r) into classes r % kF (odd letters) and r % kL (even letters), as in r2_edge_fitted.Coder
with the identity key. Optimistic reader: word boundaries KNOWN (the cipher drops them), lexicon and word
frequencies taken from the same text (an oracle), MAP decoding by unigram and by bigram context (Viterbi).
Reported: token accuracy and the share of tokens whose folded form is unique in the lexicon.
Run: python -m investigation.r2_review_adj_fold"""
from collections import Counter, defaultdict
import math
import numpy as np
from investigation import r1_crypt_lib as lib
from investigation.common import natural_text, tokens

for lang in ["la_pliny", "it_dante", "de_herbarium", "en_culpeper_herbal", "fi_kalevala"]:
    text = natural_text(lang)
    letters = lib.latin_letters(text)
    rank = {x: i for i, (x, _) in enumerate(Counter(letters).most_common())}
    words = [w for w in tokens(text) if all(c in rank for c in w)][:60000]
    out = []
    for kF, kL in ((16, 8), (8, 4), (4, 4), (4, 2)):
        # global letter parity, as in the cipher (pairs run across word boundaries)
        sig, pos = [], 0
        for w in words:
            sig.append(tuple(rank[c] % (kF if (pos + j) % 2 == 0 else kL) for j, c in enumerate(w)) + ((pos % 2),))
            pos += len(w)
        h = len(words) // 2  # lexicon and bigrams from the first half; scored on the second half
        uni = Counter(words[:h]); by = defaultdict(Counter)
        for s, w in zip(sig[:h], words[:h]): by[s][w] += 1
        for s, w in zip(sig[h:], words[h:]): by[s][w] += 0  # oracle: unseen words still listed as candidates
        uni.update({w: 0.5 for w in set(words[h:]) - set(uni)})
        acc1 = np.mean([max(by[s], key=lambda v: uni[v]) == w for s, w in zip(sig[h:], words[h:])])
        uniq = np.mean([len(by[s]) == 1 for s in sig[h:]])
        # bigram Viterbi with add-0.1 smoothing over candidates
        big = Counter(zip(words[:h], words[1:h])); V = len(uni)
        lp = lambda a, b: math.log((big[(a, b)] + 2.0 * uni[b] / h) / (uni[a] + 2.0))
        n = min(8000, len(words) - h); ws = words[h:h + n]; ss = sig[h:h + n]
        prev = {"<s>": (0.0, None)}; back = []
        cands_prev = None; best_path = []
        # simple Viterbi on first n tokens
        cand = [sorted(by[s], key=lambda v: -uni[v])[:60] for s in ss]
        score = {w: math.log(uni[w]) for w in cand[0]}; bp = []
        for i in range(1, n):
            new, b = {}, {}
            for w in cand[i]:
                k, v = max(((p, sc + lp(p, w)) for p, sc in score.items()), key=lambda z: z[1])
                new[w], b[w] = v, k
            bp.append(b); score = new
        w = max(score, key=score.get); path = [w]
        for b in reversed(bp): w = b[w]; path.append(w)
        path.reverse(); acc2 = np.mean([a == c for a, c in zip(path, ws)])
        out.append(f"{kF}x{kL}: unique {uniq:.2f} unigram-MAP {acc1:.2f} bigram-Viterbi {acc2:.2f}")
    print(lang, " | ".join(out), flush=True)
