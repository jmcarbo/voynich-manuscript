"""Raw counts in reading order, conditional odds ratios and sheet-bootstrap intervals for Rule 2 by kind of boundary
(within a line, drawing gap, line break, paragraph break), ZL and IT. Run: python -m investigation.r3_breaks_raw"""
from investigation.common import save
out = []
_p = print
def print(*a):
    out.append(" ".join(map(str, a))); _p(*a)
from investigation.r3_breaks_lib import *
from collections import Counter
rng=np.random.default_rng(1)
REST=[c for c in CLASSES if c not in('sh','q')]
for ed in ("ZL","IT"):
    ps=pairs(rows(ed))
    for k in KINDS:
        q=[p for p in ps if p.kind==k]; c=Counter((cls(p.a),cls(p.b)) for p in q); A=Counter(cls(p.a) for p in q)
        print(ed,k,'| raw: sh then q %d of %d; ch then q %d of %d; other(not sh,q) then q %d of %d; q then sh %d of %d'%(c['sh','q'],A['sh'],c['ch','q'],A['ch'],sum(c[u,'q'] for u in REST),sum(A[u] for u in REST),c['q','sh'],A['q']))
        st=lambda p:(p.block,last(p.a))
        for nm,kw in (('sh vs rest',dict(two=REST)),('sh vs ch',{}),('q then sh vs rest',dict(one=('q',),two=REST,target='sh'))):
            T=tables(q,st,**kw); m=mh(T); by=defaultdict(list)
            for p in q: by[p.sheet].append(p)
            K=list(by); bs=[mh(tables([p for j in rng.integers(len(K),size=len(K)) for p in by[K[j]]],st,**kw))['OR'] for _ in range(100 if k=='within' else 400)]
            print('    ',nm,'cond OR',cond(T),'MH %.2f sheet-boot [%.2f, %.2f] obs %d exp %.1f z %.1f'%(m['OR'],*np.percentile(bs,[2.5,97.5]),m['obs'],m['exp'],m['z']))
        T=tables(q,lambda p:(p.block,re.sub('^(sh|ch)','',p.a))); m=mh(T); print('      same remainder sh vs ch cond OR',cond(T),'obs %d exp %.1f z %.1f'%(m['obs'],m['exp'],m['z']))
        if k in('within','break'):
            for b in ("A1","B2","B3"): 
                T=tables([p for p in q if p.block==b],st,two=REST); m=mh(T); print('      block',b,'sh vs rest',cond(T),'obs %d exp %.1f'%(m['obs'],m['exp']))
save("r3_breaks_raw", out)
