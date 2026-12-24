"""Equal-complexity contest, part 1: one parametric family of hand-workable generators.

Every token is a word type w = (first glyph A, middle M, last glyph Z) from a word book built on the
FIT half of the sheets (its own words plus new ones from a glyph-trigram model). One procedure writes
every variant. For each place in the real layout:
  with prob c_exact / c_alt look back k ~ geometric(rho) tokens and reuse that word / a one-edit
  neighbour, if it suits the place; otherwise pick a fresh word with weight
     p(w) * exp(sheet and leaf drift) * edge(last glyph before, A)^beta * line/paragraph/gap factors.
Seven free parameters in EVERY variant: beta, s_sheet, s_leaf, c_exact, c_alt, rho, nu (share of new words).
Message variants add one constraint, for a share r of tokens (r is FIXED per cell, not fitted): the word
must belong to the class of the next plaintext symbol. All other steps stay the same, so the writer keeps
every freedom the class leaves. Classes are sized to the symbol frequencies, the best camouflage we know.
  L  one letter -> a class over the whole word book            (1 letter per message token)
  N  two letters -> a class over the whole word book            (2 letters)
  W  one word -> a class over the whole word book               (about 5 letters: code book, homophones)
  M  one letter -> a class of MIDDLES, both edges left free     (1 letter)
  P  two letters -> first glyph and last glyph, middle free     (2 letters: the reviewer's edge cipher)
Key scope: h = one key per hand, s = a new key on every folded sheet.
The other message-free tokens (1-r) are nulls placed at random, unmarked.

15 statistics per half, all from round 1, each averaged over strata (hand and section) by size:
 edge last->first glyph information less re-pairing inside a leaf | brk the same across line breaks
 chain first->first and last->last information given the touching glyph | J repeated word pairs with the
 outer two glyphs on each side fixed | Js the same inside one sheet | Jm repeated middle pairs
 rep identical neighbours / page | like1 one-edit neighbours / page | like23 the same 2-3 places apart
 R2 words used twice on one page / chance | phiT, phiM page unevenness of top 15 and ranks 40-150
 sheet likeness of two leaves of one sheet over other leaves | ttr | ledge line-start and line-end effects
"""
import ctypes
import os
import re
import subprocess
import tempfile
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from investigation.common import natural_text, tokens

SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef uint64_t u64; typedef int32_t i32; typedef float f32;
static u64 S[4];
static inline u64 rotl(u64 x,int k){return (x<<k)|(x>>(64-k));}
static inline u64 nx(void){u64 r=rotl(S[1]*5,7)*9,t=S[1]<<17;S[2]^=S[0];S[3]^=S[1];S[1]^=S[2];S[0]^=S[3];S[2]^=t;S[3]=rotl(S[3],45);return r;}
static inline double U(void){return (nx()>>11)*0x1.0p-53;}
static inline u64 R(u64 n){return (u64)(((unsigned __int128)nx()*n)>>64);}
static void seed(u64 s){for(int i=0;i<4;i++){s+=0x9e3779b97f4a7c15ULL;u64 z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;S[i]=z^(z>>31);}}
#define NT (1<<20)
static f32 *G=0;
static void normals(void){if(G)return;G=malloc(sizeof(f32)*(NT+65536));for(int i=0;i<NT+65536;i++){double a=sqrt(-2*log(U()+1e-300)),b=6.283185307179586*U();G[i]=a*cos(b);}}
typedef struct{int V,NA,NZ,NM,NC,NS,NH; i32*A,*Z,*M,*C2; i32*nbp,*nb;} Lex;
typedef struct{int N,nleaf,nsheet,npage; i32*page,*leaf,*sheet,*str,*hand,*half,*st,*en,*seg,*line,*clean;} Fr;
static int cmpf(const void*a,const void*b){f32 x=((f32*)a)[0],y=((f32*)b)[0];return x<y?1:x>y?-1:0;}
typedef struct{f32 d;i32 s;} HE;
static void sift(HE*h,int n,int i){HE x=h[i];for(;;){int c=2*i+1;if(c>=n)break;if(c+1<n&&h[c+1].d>h[c].d)c++;if(h[c].d<=x.d)break;h[i]=h[c];i=c;}h[i]=x;}
/* assign units (already sorted by mass, order ord) to symbols so that class mass follows q */
static void greedy(int nu,const i32*ord,const f32*mass,int ns,const f32*q,i32*out,double jit){
  HE*h=malloc(sizeof(HE)*ns);int n=0;for(int s=0;s<ns;s++)if(q[s]>0){h[n].d=q[s]*expf(jit*G[R(NT)]);h[n++].s=s;}
  for(int i=n/2;i>=0;i--)sift(h,n,i);
  for(int j=0;j<nu;j++){int u=ord[j];if(mass[u]<=0){out[u]=-1;continue;}out[u]=h[0].s;h[0].d-=mass[u];sift(h,n,0);}
  free(h);}
/* carrier: 0 none,1 whole-word class (L,N,W),2 middle class,3 edges. scope 0 hand,1 sheet */
void generate(u64 sd,const Lex*L,const Fr*F,const f32*pe,const f32*pt,const f32*E,const f32*LS,const f32*LE,
  const double*th,int carrier,int scope,double r,const i32*sym,int nsym,int S0,i32*out,i32*carried){
  seed(sd);normals();int V=L->V,NA=L->NA,NZ=L->NZ;
  double beta=th[0],ss=th[1],sl=th[2],ce=th[3],ca=th[4],rho=th[5],nu=th[6];
  f32*p0=malloc(4*V*L->NS);for(int k=0;k<V*L->NS;k++)p0[k]=(1-nu)*pe[k]+nu*pt[k];
  /* key material */
  int nk=scope?F->nsheet:L->NH;i32*cls=0,**mem=0,**mp=0;i32*gA=0,*gZ=0;f32*q=0;int nc=S0;
  i32*khand=malloc(4*F->nsheet),*kstr=malloc(4*F->nsheet);
  for(int i=0;i<F->N;i++){khand[F->sheet[i]]=F->hand[i];kstr[F->sheet[i]]=F->str[i];}
  if(carrier){
    q=calloc(S0,4);for(int i=0;i<nsym;i++)q[sym[i]]+=1.0f/nsym;
    if(carrier==3)nc=NA*NZ;
    cls=malloc(4*(size_t)V*nk);mem=malloc(sizeof(i32*)*nk);mp=malloc(sizeof(i32*)*nk);
    f32*m=malloc(4*V);i32*ord=malloc(4*V);f32*tmp=malloc(8*V);int last=-1;
    int nu_=carrier==2?L->NM:V;i32*uo=malloc(4*(V+1));
    f32 qa[4096],qb[4096];if(carrier==3){memset(qa,0,sizeof qa);memset(qb,0,sizeof qb);for(int s=0;s<S0;s++){qa[s/64]+=q[s];qb[s%64]+=q[s];}gA=malloc(4*64*nk);gZ=malloc(4*64*nk);}
    for(int k=0;k<nk;k++){
      int id=scope?kstr[k]:1000+k;
      if(id!=last){last=id;memset(m,0,4*V);
        if(scope)for(int w=0;w<V;w++){int u=carrier==2?L->M[w]:w;m[u]+=p0[kstr[k]*V+w];}
        else{int seen[64]={0},n=0;for(int s=0;s<F->nsheet;s++)if(khand[s]==k&&!seen[kstr[s]]){seen[kstr[s]]=1;n++;}
          for(int g=0;g<L->NS;g++)if(seen[g])for(int w=0;w<V;w++){int u=carrier==2?L->M[w]:w;m[u]+=p0[g*V+w]/n;}}
        for(int u=0;u<nu_;u++){tmp[2*u]=m[u]*expf(0.3f*G[R(NT)]);((i32*)tmp)[2*u+1]=u;}
        qsort(tmp,nu_,8,cmpf);for(int u=0;u<nu_;u++)ord[u]=((i32*)tmp)[2*u+1];}
      i32*c=cls+(size_t)k*V;
      if(carrier==3){/* letters -> glyphs, folding letters onto the glyphs that need them */
        f32 a[64]={0},z[64]={0};for(int w=0;w<V;w++){a[L->A[w]]+=m[w];z[L->Z[w]]+=m[w];c[w]=m[w]>0?L->A[w]*NZ+L->Z[w]:-1;}
        for(int side=0;side<2;side++){f32*qq=side?qb:qa;i32 o[64];f32 t2[128];for(int j=0;j<64;j++){t2[2*j]=qq[j]*expf(0.2f*G[R(NT)]);((i32*)t2)[2*j+1]=j;}qsort(t2,64,8,cmpf);for(int j=0;j<64;j++)o[j]=((i32*)t2)[2*j+1];
          f32 mm[64];for(int j=0;j<64;j++)mm[j]=qq[j]>0?qq[j]:1e-9f;greedy(64,o,mm,side?NZ:NA,side?z:a,(side?gZ:gA)+64*k,0.2);}
      }else{greedy(nu_,ord,m,S0,q,uo,scope?0.3:0.1);for(int w=0;w<V;w++)c[w]=uo[carrier==2?L->M[w]:w];if(carrier==2)for(int w=0;w<V;w++)if((scope?p0[kstr[k]*V+w]:1.0f)<=0)c[w]=-1;}
      mp[k]=calloc(nc+1,4);mem[k]=malloc(4*V);for(int w=0;w<V;w++)if(c[w]>=0)mp[k][c[w]+1]++;for(int s=0;s<nc;s++)mp[k][s+1]+=mp[k][s];
      i32*fill=calloc(nc,4);for(int w=0;w<V;w++)if(c[w]>=0)mem[k][mp[k][c[w]]+fill[c[w]]++]=w;free(fill);
    }free(m);free(ord);free(tmp);free(uo);}
  /* words ordered by first glyph for free picks */
  i32*oa=malloc(4*V),*as=calloc(NA+1,4);for(int w=0;w<V;w++)as[L->A[w]+1]++;for(int a=0;a<NA;a++)as[a+1]+=as[a];{i32*f=calloc(NA,4);for(int w=0;w<V;w++)oa[as[L->A[w]]+f[L->A[w]]++]=w;free(f);}
  f32*p=malloc(4*V),*ds=malloc(4*V),*cum=malloc(4*(V+1)),*wt=malloc(4*V);double*cc=malloc(8*(V+1));int ck=-1;int cl=-1,cs=-1,s0=0,js=0;
  f32 dA[64],dZ[64],lA[64],lZ[64];f32*dM=malloc(4*L->NM),*lM=malloc(4*L->NM);
  for(int i=0;i<F->N;i++){int g=F->str[i];
    if(F->sheet[i]!=cs){cs=F->sheet[i];s0=i;f32*x=G+R(NT);for(int a=0;a<64;a++)dA[a]=G[R(NT)];for(int z=0;z<64;z++)dZ[z]=G[R(NT)];f32*y=G+R(NT);memcpy(dM,y,4*L->NM);
      f32 k=ss*0.5f;for(int w=0;w<V;w++)ds[w]=k*(dA[L->A[w]]+dZ[L->Z[w]]+dM[L->M[w]]+x[w]);}
    if(F->leaf[i]!=cl){cl=F->leaf[i];f32*x=G+R(NT);for(int a=0;a<64;a++)lA[a]=G[R(NT)];for(int z=0;z<64;z++)lZ[z]=G[R(NT)];memcpy(lM,G+R(NT),4*L->NM);
      f32 k=sl*0.5f;const f32*b=p0+g*V;for(int w=0;w<V;w++)wt[w]=ds[w]+k*(lA[L->A[w]]+lZ[L->Z[w]]+lM[L->M[w]]+x[w]);
      for(int w=0;w<V;w++)p[w]=b[w]*expf(wt[w]);
      double c=0;for(int j=0;j<V;j++){cum[j]=c;c+=p[oa[j]];}cum[V]=c;}
    f32 fa[64],fz[64],mz=0;int st=F->st[i],en=F->en[i];
    if(st==0&&i>0){const f32*e=E+(g*NZ+L->Z[out[i-1]])*NA;for(int a=0;a<NA;a++)fa[a]=expf(beta*e[a]);}
    else{const f32*e=LS+(g*4+st)*NA;for(int a=0;a<NA;a++)fa[a]=e[a];}
    {const f32*e=LE+(g*4+en)*NZ;for(int z=0;z<NZ;z++){fz[z]=e[z];if(fz[z]>mz)mz=fz[z];}}
    int k=scope?F->sheet[i]:F->hand[i];int msg=carrier&&U()<r;int s=-1;
    if(msg){s=sym[js++%nsym];if(carrier==3){int a=gA[64*k+s/64],z=gZ[64*k+s%64];s=a*NZ+z;}
      if(mp[k][s+1]==mp[k][s]){/* empty class: same first glyph (P) or any class */
        if(carrier==3){int a=s/NZ,best=-1,bn=0;for(int z=0;z<NZ;z++){int n=mp[k][a*NZ+z+1]-mp[k][a*NZ+z];if(n>bn){bn=n;best=a*NZ+z;}}s=best;}
        else{int w;do w=mem[k][R(mp[k][nc])];while(0);s=cls[(size_t)k*V+w];}}
      if(s<0)msg=0;}
    int w=-1;double u=U();
    if(u<ce+ca){int lag=1+(int)(log(U()+1e-300)/log(1-rho));
      if(i-lag>=s0){int src=out[i-lag];
        if(u<ce){double f=fa[L->A[src]]*fz[L->Z[src]];if((!msg||cls[(size_t)k*V+src]==s)&&U()<f)w=src;}
        else{double c=0;int a=L->nbp[src],b=L->nbp[src+1];for(int j=a;j<b;j++){int v=L->nb[j];if(!msg||cls[(size_t)k*V+v]==s)c+=p[v]*fa[L->A[v]]*fz[L->Z[v]];}
          if(c>0){double t=U()*c;for(int j=a;j<b;j++){int v=L->nb[j];if(!msg||cls[(size_t)k*V+v]==s){t-=p[v]*fa[L->A[v]]*fz[L->Z[v]];if(t<=0){w=v;break;}}}}}}}
    if(w<0&&msg&&carrier==3){/* one first and one last glyph: rules cannot act, weight is p alone */
      int a=mp[k][s],b=mp[k][s+1];double c=0;for(int j=a;j<b;j++)c+=p[mem[k][j]];double t=U()*c;for(int j=a;j<b;j++){t-=p[mem[k][j]];if(t<=0||j==b-1){w=mem[k][j];break;}}}
    if(w<0&&msg&&mp[k][s+1]-mp[k][s]>40){/* rejection from the leaf's own cumulative weights */
      if(ck!=cl){ck=cl;double c=0;for(int j=0;j<mp[k][nc];j++){cc[j]=c;c+=p[mem[k][j]];}cc[mp[k][nc]]=c;}
      int a=mp[k][s],b=mp[k][s+1];double ma=0;for(int q_=0;q_<NA;q_++)if(fa[q_]>ma)ma=fa[q_];
      for(int tr=0;tr<40;tr++){double y=cc[a]+U()*(cc[b]-cc[a]);int lo=a,hi=b-1;while(lo<hi){int md=(lo+hi+1)/2;if(cc[md]<=y)lo=md;else hi=md-1;}
        int v=mem[k][lo];if(p[v]>0&&U()*ma*mz<=fa[L->A[v]]*fz[L->Z[v]]){w=v;break;}}}
    if(w<0&&msg){int a=mp[k][s],b=mp[k][s+1];double c=0;for(int j=a;j<b;j++){int v=mem[k][j];c+=p[v]*fa[L->A[v]]*fz[L->Z[v]];}
      if(c>0){double t=U()*c;for(int j=a;j<b;j++){int v=mem[k][j];t-=p[v]*fa[L->A[v]]*fz[L->Z[v]];if(t<=0||j==b-1){w=v;break;}}}
      else w=mem[k][a+R(b-a)];}
    if(w<0){double c=0,m[64];for(int a=0;a<NA;a++){m[a]=(cum[as[a+1]]-cum[as[a]])*fa[a];if(m[a]<0)m[a]=0;c+=m[a];}
      for(int tr=0;tr<60;tr++){double t=U()*c;int a=0;while(a<NA-1&&(t-=m[a])>0)a++;
        double y=cum[as[a]]+U()*(cum[as[a+1]]-cum[as[a]]);int lo=as[a],hi=as[a+1]-1;if(hi<lo)continue;while(lo<hi){int md=(lo+hi+1)/2;if(cum[md]<=y)lo=md;else hi=md-1;}
        w=oa[lo];if(p[w]>0&&U()*mz<=fz[L->Z[w]])break;}}
    out[i]=w;carried[i]=msg;}
  free(p0);free(oa);free(as);free(p);free(ds);free(cum);free(wt);free(cc);free(dM);free(lM);free(khand);free(kstr);
  if(carrier){for(int k=0;k<nk;k++){free(mem[k]);free(mp[k]);}free(mem);free(mp);free(cls);free(q);if(gA){free(gA);free(gZ);}}}
/* ---------- statistics ---------- */
static inline int near_(const Lex*L,int a,int b){int lo=L->nbp[a],hi=L->nbp[a+1];while(lo<hi){int m=(lo+hi)/2;if(L->nb[m]<b)lo=m+1;else hi=m;}return lo<L->nbp[a+1]&&L->nb[lo]==b;}
static double mi(const i32*x,const i32*y,int n,int nx_,int ny){static double T[4096],r[64],c[64];memset(T,0,8*nx_*ny);memset(r,0,8*nx_);memset(c,0,8*ny);
  for(int i=0;i<n;i++){T[x[i]*ny+y[i]]++;r[x[i]]++;c[y[i]]++;}double s=0;for(int a=0;a<nx_;a++)for(int b=0;b<ny;b++){double t=T[a*ny+b];if(t>0)s+=t*log2(t*n/(r[a]*c[b]));}return n?s/n:0;}
static double cmi(const i32*g,const i32*x,const i32*y,int n,int ng,int nx_,int ny){double*T=calloc(ng*nx_*ny,8),*a=calloc(ng*nx_,8),*b=calloc(ng*ny,8),*c=calloc(ng,8);
  for(int i=0;i<n;i++){T[(g[i]*nx_+x[i])*ny+y[i]]++;a[g[i]*nx_+x[i]]++;b[g[i]*ny+y[i]]++;c[g[i]]++;}double s=0;
  for(int k=0;k<ng;k++)if(c[k]>0)for(int i=0;i<nx_;i++)if(a[k*nx_+i]>0)for(int j=0;j<ny;j++){double t=T[(k*nx_+i)*ny+j];if(t>0)s+=t*log2(t*c[k]/(a[k*nx_+i]*b[k*ny+j]));}
  free(T);free(a);free(b);free(c);return n?s/n:0;}
typedef struct{u64 k;i32 i;} KI;static int cmpk(const void*a,const void*b){u64 x=((KI*)a)->k,y=((KI*)b)->k;return x<y?-1:x>y;}
/* shuffle v inside equal keys; idx sorted by key */
static void shuf(const KI*o,int n,i32*v){for(int a=0;a<n;){int b=a;while(b<n&&o[b].k==o[a].k)b++;for(int j=b-1;j>a;j--){int k=a+R(j-a+1);i32 t=v[o[j].i];v[o[j].i]=v[o[k].i];v[o[k].i]=t;}a=b;}}
#define HS 65536
static u64 HK[HS];static i32 HC[HS];static i32 HU[HS];
static double coll(const u64*k,int n){int m=0;double c=0;for(int i=0;i<n;i++){u64 h=(k[i]*0x9e3779b97f4a7c15ULL)>>48;while(HC[h]&&HK[h]!=k[i])h=(h+1)&(HS-1);if(!HC[h]){HK[h]=k[i];HU[m++]=h;}c+=HC[h]++;}for(int i=0;i<m;i++)HC[HU[i]]=0;return c;}
#define K 15
#define B 6
void stats(u64 sd,const Lex*L,const Fr*F,const i32*w,int half,double*res){
  seed(sd);int N=F->N,V=L->V;double W=0;for(int k=0;k<K;k++)res[k]=0;
  i32*id=malloc(4*N),*x=malloc(4*N),*y=malloc(4*N),*g=malloc(4*N),*l=malloc(4*N),*t=malloc(4*N),*z=malloc(4*N);KI*o=malloc(sizeof(KI)*N);u64*key=malloc(8*N);i32*cnt=calloc(V,4),*pc=calloc(V,4);
  for(int s=0;s<L->NS;s++){int n=0;for(int i=0;i<N;i++)if(F->str[i]==s&&(half<0||F->half[i]==half))id[n++]=i;if(n<50)continue;double q[K]={0};
    /* pairs in a segment */int m=0;for(int j=0;j<n;j++){int i=id[j];if(i+1<N&&F->seg[i]==F->seg[i+1]&&F->clean[i])id[N-1-(m)]=id[N-1-m],l[m++]=i;}
    for(int j=0;j<m;j++){x[j]=L->Z[w[l[j]]];y[j]=L->A[w[l[j]+1]];o[j].k=F->leaf[l[j]];o[j].i=j;}
    qsort(o,m,sizeof(KI),cmpk);double e=mi(x,y,m,L->NZ,L->NA),b=0;for(int r=0;r<B;r++){shuf(o,m,y);b+=mi(x,y,m,L->NZ,L->NA);}q[0]=1000*(e-b/B);
    /* across breaks inside a paragraph: st==1 */int nb=0;for(int j=0;j<n;j++){int i=id[j];if(i>0&&F->st[i]==1&&F->clean[i]&&F->clean[i-1]&&F->page[i]==F->page[i-1]){x[nb]=L->Z[w[i-1]];y[nb]=L->A[w[i]];o[nb].k=F->sheet[i];o[nb].i=nb;nb++;}}
    qsort(o,nb,sizeof(KI),cmpk);e=mi(x,y,nb,L->NZ,L->NA);b=0;for(int r=0;r<B;r++){shuf(o,nb,y);b+=mi(x,y,nb,L->NZ,L->NA);}q[1]=1000*(e-b/B);
    /* chain */for(int j=0;j<m;j++){g[j]=L->Z[w[l[j]]];x[j]=L->A[w[l[j]]];y[j]=L->A[w[l[j]+1]];o[j].k=(u64)F->sheet[l[j]]*64+g[j];o[j].i=j;}
    qsort(o,m,sizeof(KI),cmpk);e=cmi(g,x,y,m,L->NZ,L->NA,L->NA);b=0;for(int r=0;r<3;r++){shuf(o,m,y);b+=cmi(g,x,y,m,L->NZ,L->NA,L->NA);}q[2]=1000*(e-b/3);
    for(int j=0;j<m;j++){g[j]=L->A[w[l[j]+1]];x[j]=L->Z[w[l[j]]];y[j]=L->Z[w[l[j]+1]];o[j].k=(u64)F->sheet[l[j]]*64+g[j];o[j].i=j;}
    qsort(o,m,sizeof(KI),cmpk);e=cmi(g,x,y,m,L->NA,L->NZ,L->NZ);b=0;for(int r=0;r<3;r++){shuf(o,m,y);b+=cmi(g,x,y,m,L->NA,L->NZ,L->NZ);}q[2]+=1000*(e-b/3);
    /* J, Js, Jm */memcpy(t,w,4*N);for(int j=0;j<n;j++){int i=id[j];int ps=F->st[i]?1:F->en[i]?2:0;o[j].k=((u64)F->sheet[i]*4+ps)*100000+L->C2[w[i]];o[j].i=i;}qsort(o,n,sizeof(KI),cmpk);
    double c0[3],c1[3]={0};for(int r=0;r<=B;r++){int a=0;for(int j=0;j<m;j++){int u=t[l[j]],v=t[l[j]+1];if(u!=v&&!near_(L,u,v)){key[a]=(u64)u*V+v;z[a++]=l[j];}}
      double c[3];c[0]=coll(key,a);for(int j=0;j<a;j++)key[j]+=((u64)F->sheet[z[j]]+1)*V*V;c[1]=coll(key,a);
      for(int j=0;j<a;j++)key[j]=(u64)L->M[t[z[j]]]*L->NM+L->M[t[z[j]+1]];c[2]=coll(key,a);
      if(r==0)memcpy(c0,c,sizeof c);else for(int h=0;h<3;h++)c1[h]+=c[h]/B;if(r<B)shuf(o,n,t);}
    for(int h=0;h<3;h++)q[3+h]=log((c0[h]+2)/(c1[h]+2));
    /* page-bag expectations; R2; phi */double eI=0,eN=0,oI=0,oN=0,e23=0,o23=0,ch=0;int np=0;
    int maxp=F->npage;double*sz=calloc(maxp,8);for(int j=0;j<n;j++){cnt[w[id[j]]]++;sz[F->page[id[j]]]++;}
    int types=0;for(int j=0;j<n;j++){int v=w[id[j]];if(cnt[v]>0&&!pc[v]){types++;pc[v]=1;}}for(int j=0;j<n;j++)pc[w[id[j]]]=0;
    double same2=0,two=0;double pT=0,wT=0,pM=0,wM=0;
    /* rank types */KI*rk=malloc(sizeof(KI)*types);int a=0;for(int j=0;j<n;j++){int v=w[id[j]];if(!pc[v]){pc[v]=1;rk[a].k=((u64)(1000000-cnt[v])<<32)+v;rk[a++].i=v;}}for(int j=0;j<n;j++)pc[w[id[j]]]=0;qsort(rk,types,sizeof(KI),cmpk);
    i32*rank=x;/* reuse: rank by type via map */i32*rm=malloc(4*V);for(int j=0;j<types;j++)rm[rk[j].i]=j;
    double*chi=calloc(150,8);double sp2=0;
    for(int j=0;j<n;){int pg=F->page[id[j]],k=j;while(k<n&&F->page[id[k]]==pg)k++;double nn=k-j;np++;ch+=nn*(nn-1);
      for(int i=j;i<k;i++)pc[w[id[i]]]++;double I=0,NN=0;for(int i=j;i<k;i++){int v=w[id[i]];I+=pc[v]-1;for(int h=L->nbp[v];h<L->nbp[v+1];h++)NN+=pc[L->nb[h]];}
      if(nn>1){I/=nn*(nn-1);NN/=nn*(nn-1);}
      for(int i=j;i<k;i++){int c=id[i];if(!F->clean[c])continue;for(int d=1;d<=3;d++)if(c+d<N&&F->seg[c+d]==F->seg[c]){int u=w[c],v=w[c+d];int s_=u==v,n_=!s_&&near_(L,u,v);if(d==1){oI+=s_;oN+=n_;eI+=I;eN+=NN;}else{o23+=s_+n_;e23+=I+NN;}}}
      double pp=nn/n;sp2+=pp*pp;
      for(int i=j;i<k;i++){int v=w[id[i]];if(!pc[v])continue;if(cnt[v]==2){two+=pc[v];if(pc[v]==2)same2++;}int r=rm[v];if(r<150){double ex=cnt[v]*pp,df=pc[v]-ex;chi[r]+=df*df-ex*ex;}pc[v]=0;}
      j=k;}
    /* chi[r] now lacks the pages without the word: sum e^2 over all pages = cnt^2 sp2 */
    for(int r=0;r<150&&r<types;r++)if(r<15||r>=39){double c=cnt[rk[r].i];if(c<2)continue;double e2=c*c*sp2,ph=(chi[r]+e2-c*(1-sp2))/e2*c/(c-1);if(r<15){pT+=ph*c;wT+=c;}else{pM+=ph*c;wM+=c;}}
    two/=2;double p2=ch/((double)n*(n-1));q[6]=log((oI+1)/(eI+1));q[7]=log((oN+2)/(eN+2));q[8]=log((o23+2)/(e23+2));q[9]=log((same2+1)/(two*p2+1));
    q[10]=wT?pT/wT:0;q[11]=wM?pM/wM:0;q[13]=log((double)types/n);
    /* sheet */{int nl=0,T=types<100?types:100;i32*li=malloc(4*F->nleaf);for(int i=0;i<F->nleaf;i++)li[i]=-1;i32 sh[512];double nlv[512];double*X=calloc(512*100,8);
      for(int j=0;j<n;j++){int f=F->leaf[id[j]];if(li[f]<0){li[f]=nl;sh[nl]=F->sheet[id[j]];nlv[nl]=0;nl++;}nlv[li[f]]++;int r=rm[w[id[j]]];if(r<T)X[li[f]*100+r]++;}
      for(int f=0;f<nl;f++)for(int r=0;r<T;r++){double ex=nlv[f]*cnt[rk[r].i]/n;X[f*100+r]=(X[f*100+r]-ex)/sqrt(ex)/sqrt(nlv[f]);}
      double sa=0,na=0,di=0,nd=0;for(int f=0;f<nl;f++)for(int h=f+1;h<nl;h++){double d=0;for(int r=0;r<T;r++)d+=X[f*100+r]*X[h*100+r];if(sh[f]==sh[h]){sa+=d;na++;}else{di+=d;nd++;}}
      q[12]=100*((na?sa/na:0)-(nd?di/nd:0));free(X);free(li);}
    /* line edges */{int k=0;for(int j=0;j<n;j++){int i=id[j];x[k]=(F->st[i]==1||F->st[i]==2);y[k]=L->A[w[i]];z[k]=(F->en[i]==1||F->en[i]==3);g[k]=L->Z[w[i]];k++;}q[14]=1000*(mi(x,y,k,2,L->NA)+mi(z,g,k,2,L->NZ));}
    for(int j=0;j<n;j++)cnt[w[id[j]]]=0;free(sz);free(rk);free(rm);free(chi);
    for(int k=0;k<K;k++)res[k]+=n*q[k];W+=n;}
  for(int k=0;k<K;k++)res[k]/=W;
  free(id);free(x);free(y);free(g);free(l);free(t);free(z);free(o);free(key);free(cnt);free(pc);}
"""
NAMES = "edge brk chain J Js Jm rep like1 like23 R2 phiT phiM sheet ttr ledge".split()
PARAMS = "beta s_sheet s_leaf c_exact c_alt rho nu".split()
LOW = np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.02, 0.05])
HIGH = np.array([2.5, 1.6, 1.2, 0.2, 0.5, 0.7, 0.95])
U = re.compile(r"c[tkpf]h|[cs]h|.")
FRAMES = {"A": [("1", "A", "H")], "B": [("2", "B", "B"), ("2", "B", "H"), ("3", "B", "S")]}
SOURCES = ["la_pliny", "de_herbarium", "it_pittura", "la_macer_herbal", "en_culpeper_herbal", "la_apicius_recipes"]
UNSEEN = ["it_dante", "nl_cruydeboeck", "la_vulgate_nt"]  # plaintexts used only to test recovery
CODE = dict(L=1, N=1, W=1, M=2, P=3)
LETTERS = dict(L=1, N=2, W=None, M=1, P=2)
_lib = None


def lib():
    global _lib
    if _lib is None:
        d = Path(tempfile.gettempdir() if "VOYNICH_CONTROLS" not in os.environ else Path(os.environ["VOYNICH_CONTROLS"]).parent)
        c, so = d / "r2_contest.c", d / "r2_contest.so"
        if not so.exists() or not c.exists() or c.read_text() != SRC:
            c.write_text(SRC)
            subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-w", "-o", str(so), str(c), "-lm"], check=True)
        _lib = ctypes.CDLL(str(so))
    return _lib


class Lex(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in "V NA NZ NM NC NS NH".split()] + [(k, ctypes.c_void_p) for k in "A Z M C2 nbp nb".split()]


class Fr(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in "N nleaf nsheet npage".split()] + [(k, ctypes.c_void_p) for k in "page leaf sheet str hand half st en seg line clean".split()]


def leaf(page):
    return re.match(r"f\d+", page)[0]


class Corpus:
    """Layout, word book and rule tables. Everything learned comes from the fit half only."""

    def __init__(self, segs, frame, fit=0, new=40000, seed=3):
        strata = FRAMES[frame]
        key = lambda x: (x.meta.get("H"), x.meta.get("L"), x.meta.get("I"))
        segs = [x for x in segs if key(x) in strata and x.words]
        # sheet by sheet inside each stratum, so that memory runs over one sheet
        order = OrderedDict()
        for x in segs:
            order.setdefault((strata.index(key(x)), x.meta["Q"], x.meta["B"]), []).append(x)
        rows, half, seen = defaultdict(list), {}, Counter()
        words, para, line, seg = [], None, -1, -1
        ids = [dict() for _ in range(3)]
        num = lambda d, k: d.setdefault(k, len(d))
        for sh in sorted(order, key=lambda k: k[0]):
            half[sh] = seen[sh[0]] % 2; seen[sh[0]] += 1
            for x in order[sh]:
                seg += 1; line += x.start; n = len(x.words)
                st = 2 if x.start and x.para != para else 1 if x.start else 3
                para = x.para
                en = {"gap": 2, "break": 1, "end": 3}[x.meta["edge"]]
                for j, w in enumerate(x.words):
                    words.append(w)
                    for k, v in dict(page=num(ids[0], x.page), leaf=num(ids[1], (sh, leaf(x.page))), sheet=num(ids[2], sh), str=sh[0],
                                     hand=sorted({h for h, *_ in strata}).index(strata[sh[0]][0]), half=half[sh] ^ fit,
                                     st=st if j == 0 else 0, en=en if j == n - 1 else 0, seg=seg, line=line, clean=int(x.clean)).items():
                        rows[k].append(v)
        self.f = {k: np.array(v, np.int32) for k, v in rows.items()}
        self.raw, NS = words, len(strata)
        rng = np.random.default_rng(seed)
        fitw = [[w for w, s, h in zip(words, self.f["str"], self.f["half"]) if s == g and h == 0] for g in range(NS)]
        novel = [self.trigram(ws, new, rng) for ws in fitw]
        types = sorted(set(words) | {w for v in novel for w in v})
        ix = {w: i for i, w in enumerate(types)}
        self.types, self.ids, V = types, np.array([ix[w] for w in words], np.int32), len(types)
        g = [U.findall(w) for w in types]
        code = lambda v: np.unique(v, return_inverse=True)
        self.uA, A = code([x[0] for x in g]); self.uZ, Z = code([x[-1] for x in g])
        self.uM, M = code(["".join(x[1:-1]) for x in g]); C2 = code(["".join(x[:2]) + "|" + "".join(x[-2:]) for x in g])[1]
        self.a = {k: np.ascontiguousarray(v, np.int32) for k, v in dict(A=A, Z=Z, M=M, C2=C2).items()}
        gone = defaultdict(list)  # one-edit neighbours over glyph units
        for i, x in enumerate(g):
            for k in range(len(x)):
                gone[(tuple(x[:k]), tuple(x[k + 1:]))].append(i)
        nb = [set() for _ in types]
        tup = {tuple(x): i for i, x in enumerate(g)}
        for (p, q), v in gone.items():
            for i in v:
                nb[i].update(v)
            if (j := tup.get(p + q)) is not None:
                for i in v:
                    nb[i].add(j); nb[j].add(i)
        nb = [sorted(s - {i}) for i, s in enumerate(nb)]
        self.a["nbp"] = np.r_[0, np.cumsum([len(x) for x in nb])].astype(np.int32)
        self.a["nb"] = np.array([y for x in nb for y in x], np.int32)
        NA, NZ = len(self.uA), len(self.uZ)
        self.pe, self.pt = np.zeros((NS, V), np.float32), np.zeros((NS, V), np.float32)
        for s in range(NS):
            for tab, ws in ((self.pe, fitw[s]), (self.pt, sorted(set(novel[s])))):  # new words: every distinct form equally
                np.add.at(tab[s], [ix[w] for w in ws], 1.0 / len(ws))
        # rule tables, fit half only
        f, t = self.f, self.ids
        E, LS, LE = np.zeros((NS, NZ, NA), np.float32), np.ones((NS, 4, NA), np.float32), np.ones((NS, 4, NZ), np.float32)
        N = len(t); i = np.arange(N - 1); i = i[(f["seg"][i] == f["seg"][i + 1]) & (f["clean"][i] == 1) & (f["half"][i] == 0)]
        inner = (f["half"] == 0) & (f["clean"] == 1)
        for s in range(NS):
            j = i[f["str"][i] == s]; T = np.zeros((NZ, NA)); np.add.at(T, (Z[t[j]], A[t[j + 1]]), 1)
            e = T.sum(1, keepdims=True) * T.sum(0, keepdims=True) / T.sum()
            E[s] = np.log((T + 1) / (e + 1))
            mid = inner & (f["str"] == s)
            pa = np.bincount(A[t[mid & (f["st"] == 0)]], minlength=NA) + 0.5; pz = np.bincount(Z[t[mid & (f["en"] == 0)]], minlength=NZ) + 0.5
            for k in (1, 2, 3):
                qa = np.bincount(A[t[mid & (f["st"] == k)]], minlength=NA); qz = np.bincount(Z[t[mid & (f["en"] == k)]], minlength=NZ)
                LS[s, k] = (qa + 5 * pa / pa.sum()) / (qa.sum() + 5) / (pa / pa.sum()); LE[s, k] = (qz + 5 * pz / pz.sum()) / (qz.sum() + 5) / (pz / pz.sum())
        self.E, self.LS, self.LE = (np.ascontiguousarray(x, np.float32) for x in (E, LS, LE))
        ptr = lambda x: x.ctypes.data
        self.L = Lex(V, NA, NZ, len(self.uM), 0, NS, len({h for h, *_ in strata}), *(ptr(self.a[k]) for k in "A Z M C2 nbp nb".split()))
        self.F = Fr(N, f["leaf"].max() + 1, f["sheet"].max() + 1, f["page"].max() + 1, *(ptr(f[k]) for k in "page leaf sheet str hand half st en seg line clean".split()))
        self.N = N

    @staticmethod
    def trigram(ws, n, rng):
        nxt = defaultdict(Counter)
        for w in ws:
            g = ["^", "^", *U.findall(w), "$"]
            for a, b, c in zip(g, g[1:], g[2:]):
                nxt[a, b][c] += 1
        tab = {k: (list(v), np.cumsum(np.array(list(v.values()), float) / sum(v.values()))) for k, v in nxt.items()}
        out = []
        while len(out) < n:
            a, b, w = "^", "^", ""
            while len(w) < 16:
                ks, p = tab[a, b]
                c = ks[min(np.searchsorted(p, rng.random()), len(ks) - 1)]
                if c == "$":
                    break
                w += c; a, b = b, c
            out.append(w)
        return out

    def generate(self, theta, cell, rate, seed, source=None):
        out, car = np.empty(self.N, np.int32), np.zeros(self.N, np.int32)
        rng = np.random.default_rng(seed)
        kind, scope = (cell[0], cell[1]) if cell else (None, "h")
        if kind:
            sym, S = symbols(source or SOURCES[rng.integers(len(SOURCES))], kind)
            need = int(self.N * rate) + 200
            k = rng.integers(0, max(1, len(sym) - need)); sym = np.ascontiguousarray(sym[k:k + need])
        else:
            sym, S = np.zeros(1, np.int32), 1
        th = np.ascontiguousarray(theta, np.float64)
        p = lambda x: ctypes.c_void_p(x.ctypes.data)
        lib().generate(ctypes.c_uint64(int(rng.integers(1 << 62))), ctypes.byref(self.L), ctypes.byref(self.F), p(self.pe), p(self.pt), p(self.E), p(self.LS), p(self.LE),
                       p(th), CODE.get(kind, 0), int(scope == "s"), ctypes.c_double(rate), p(sym), len(sym), S, p(out), p(car))
        return out, car

    def stats(self, ids, half, seed=1):
        res = np.zeros(15); ids = np.ascontiguousarray(ids, np.int32)
        lib().stats(ctypes.c_uint64(seed), ctypes.byref(self.L), ctypes.byref(self.F), ctypes.c_void_p(ids.ctypes.data), half, ctypes.c_void_p(res.ctypes.data))
        return res

    def simulate(self, theta, cell, rate, seed, source=None):
        w = self.generate(theta, cell, rate, seed, source)[0]
        return np.r_[self.stats(w, 0, seed + 1), self.stats(w, 1, seed + 2)]


_sym = {}


def symbols(source, kind):
    if (source, kind) not in _sym:
        text = natural_text(source).lower()
        if kind == "W":
            v = tokens(text)[:60000]
            _sym[source, kind] = (np.unique(v, return_inverse=True)[1].astype(np.int32), len(set(v)))
        else:
            import unicodedata
            s = [c for c in unicodedata.normalize("NFD", text) if "a" <= c <= "z"][:160000]
            a = np.unique(s, return_inverse=True)[1].astype(np.int32)
            if kind in "NP":
                b = a[: len(a) // 2 * 2].reshape(-1, 2); a = b[:, 0] * 64 + b[:, 1]
                if kind == "N":
                    a = np.unique(a, return_inverse=True)[1]
                    _sym[source, kind] = (a.astype(np.int32), int(a.max()) + 1)
                else:
                    _sym[source, kind] = (a.astype(np.int32), 4096)
            else:
                _sym[source, kind] = (a, int(a.max()) + 1)
    return _sym[source, kind]


CELLS = [(None, 0.0)] + [((k, s), r) for k in "LNWMP" for s in "hs" for r in (0.25, 0.5, 0.75, 1.0)]
