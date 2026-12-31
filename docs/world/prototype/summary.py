"""Turns final.jsonl / long.jsonl / opening.jsonl into the numbers of DESIGN.md. Paired seeds, 95% t intervals."""
import json,sys,numpy as np
from go import ci,load
D=load('final.jsonl')
def z(st,arm,S,D=D,k='food'): g=lambda a,k_='food':np.array([D[st,a,s][k_] for s in S]); return (g(arm,k)-g('random'))/(g('oracle')-g('random'))
def have(st,arm,D=D): return sorted(s for (a,b,s) in D if a==st and b==arm)
for st in ('base','store','far','kin'):
    S=have(st,'oracle'); 
    if not S: continue
    print(f'\n== {st} seeds {S[0]}-{S[-1]} ({len(S)})'); arms=sorted({b for a,b,_ in D if a==st})
    for a in arms:
        s=have(st,a); s=[q for q in s if q in S]
        if len(s)>2: v=z(st,a,s); print(f'{a:14s} n={len(s):2d} {ci(v)}  min {v.min():.2f} max {v.max():.2f} pop {np.mean([D[st,a,q]["pop"] for q in s]):.0f} pots {np.mean([D[st,a,q]["pots"] for q in s]):.0f} cpu/1000 {np.mean([D[st,a,q].get("cpu",0) for q in s])/10:.1f} max {np.max([D[st,a,q].get("cpu",0) for q in s])/10:.1f}  thirds {[round(float(np.mean([(D[st,a,q]["win"][j]-D[st,"random",q]["win"][j])/(D[st,"oracle",q]["win"][j]-D[st,"random",q]["win"][j]) for q in s])),3) for j in range(3)]} worn {np.mean([D[st,a,q]["worn"] for q in s]):.2f} write-read time {np.mean([(k[5]*6+k[6])/(k[0]+5*k[1]+k[2]+k[3]+k[4]+6*k[5]+k[6]) for k in (D[st,a,q]["kinds"] for q in s)]):.3f}')
    def d(a,b):
        s=sorted(set(have(st,a))&set(have(st,b)))
        if len(s)>2: x=z(st,a,s)-z(st,b,s); print(f'{a}-{b} n={len(s)} {ci(x)} sd {x.std(ddof=1):.3f}')
    for a,b in (('alone','rule'),('watch','alone'),('imitator','alone'),('watch','imitator'),('tablets','alone'),('both','watch'),('table','watch'),('table','tablets'),('net','watch'),('net','table'),('net2','net'),('told_prior','table'),('told_prior','watch'),('told_prior','net'),('told_pooled','net2'),('told_pooled','net'),('told_pooled','told_prior'),('watch_told','watch'),('village15000','told_prior'),('random15000','village15000'),('village15000','watch'),('life150','rule')): d(a,b)
    if have(st,'hermits'):
        s=have(st,'hermits'); lo=np.array([D[st,'random',q]['food'] for q in s]); hi=np.array([D[st,'oracle',q]['food'] for q in s]); A=np.array([D[st,'hermits',q]['agesum'] for q in s]); H=np.array([D[st,'hermits',q]['hermit'] for q in s])
        a=A[:,0]/np.maximum(A[:,1],1); h=H[:,0]/np.maximum(H[:,1],1); nz=lambda x:(x-lo[:,None])/(hi-lo)[:,None]
        print('hermits by age band (200 ticks)',np.nanmean(nz(h),0).round(3),'person-ticks',H[:,1].sum(0)); print('neighbours by age          ',np.nanmean(nz(a),0).round(3)); b=int(np.nanmean(nz(h),0)[:6].argmax()); all_=A[:,0].sum(1)/A[:,1].sum(1); ok=H[:,1,b]>200
        print('best hermit band',b,'village (all ages) minus hermits at best band',ci(((all_-h[:,b])/(hi-lo))[ok]),'same age',ci(((a[:,b]-h[:,b])/(hi-lo))[ok]),'n',ok.sum())
for st in sorted({k[0] for k in D if '=' in k[0]}):
    S=have(st,'oracle'); print('\n==',st,len(S),{a:ci(z(st,a,S)) for a in ('rule','alone','watch','table','net') if len(have(st,a))==len(S)}); print('   G2',ci(z(st,'alone',S)-z(st,'rule',S)) if have(st,'alone') else '', 'G3',ci(z(st,'watch',S)-z(st,'alone',S)) if have(st,'alone') else '')
import os
if os.path.exists('long.jsonl'):
    E=load('long.jsonl'); S=[k[2] for k in E if k[1]=='oracle']; print('\n== 20,000 ticks',len(S)); [print(a,ci(z('base',a,s:=[q for q in S if ('base',a,q) in E],E)),z('base',a,s,E).round(2)) for a in ('watch','net','net2') if any(k[1]==a for k in E)]
