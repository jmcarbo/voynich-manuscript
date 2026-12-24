import random, numpy as np
from investigation.common import voynich, words, save
from investigation.r1_review_nomsg_pagejump import jump, units
from investigation.r1_seman_rarepairs import R
from investigation.common import SCRATCH
names, U = units(voynich("ZL", L="A", H="1", I="H")); sizes=[len(u) for u in U]
pool = words(voynich("ZL", L="A", H="1", I="H")); glyphs=[g for w in pool for g in w]
def edit(w, rng):
    k = rng.randrange(len(w)+1); op = rng.random()
    if op < .5 and k < len(w): return w[:k]+rng.choice(glyphs)+w[k+1:]
    if op < .75 or len(w) < 3: return w[:k]+rng.choice(glyphs)+w[k:]
    return w[:k]+w[k+1:] if k < len(w) else w[:-1]
def gen(f, K, seed):
    rng = random.Random(seed); stream=[]; out=[]
    for n in sizes:
        page=[]
        for _ in range(n):
            src = (page if K == 0 else stream[-K:])
            if not src or rng.random() < f: w = rng.choice(pool)
            else: w = edit(rng.choice(src), rng)
            page.append(w); stream.append(w)
        out.append(page)
    return out
res={}
for f, K in [(0.9,0),(0.95,0),(0.98,0),(0.5,300),(0.5,1500),(0.7,300),(0.5,100)]:
    rows=[]
    for s in range(4):
        P = gen(f, K, s); r = R(P, 2); j = jump(names, P, boot=20)
        rows.append([r["R2"], r["Rnear"], j["all cuts"]["all"][0], j["all cuts"]["near"][0], j["all cuts"]["nearrare"][0], j["same leaf"]["nearrare"][0], j["other leaf"]["nearrare"][0]])
    m=np.array(rows,float); key=f"f={f} source={'page' if K==0 else 'last %d tokens'%K}"
    res[key]=dict(R2=m[:,0].round(2).tolist(), Rnear=m[:,1].round(2).tolist(), jump_all_near_nearrare=m[:,2:5].mean(0).round(2).tolist(), nearrare_sameleaf_otherleaf=m[:,5:7].mean(0).round(2).tolist())
    print(key, res[key], flush=True)
import json; open(SCRATCH / 'altercopy2.json','w').write(json.dumps(res))
