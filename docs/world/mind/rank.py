# ruff: noqa: F403, F405
"""A legal chooser of trials: ridge regression over own news, with or without the shelf of the last 100 dead. And the watcher given the same shelf.
Tuning seeds only. python rank.py SEEDS"""
import sys,json,time,os
import numpy as np
import agents
from arms import *
CF=Cfg(**STAGE['base']); z=np.load(HERE+'/instinct.npz'); agents._I=(z['grid'],z['rec'],z['y']); agents.TAG='base_'
Q=np.array([-1.6,-1.,-.6,-.3,0,.3,.6,1.,1.6])
class Shelf:
    """Only a person's own pots are left at death; a newborn may read what the last n dead left."""
    last=0; H=0.; miss=.12; tried=0; cooked=0
    def setup(s): super().setup(); s.own=[{} for _ in range(50)]; s.shelf=[]
    def learn(s,ev):
        super().learn(ev)
        if ev[1]=='ate': q=s.own[ev[0]].setdefault((int(ev[4]),code(ev[5])),[0,0.,ev[5].copy(),ev[3].copy()]); q[0]+=1; q[1]+=ev[6]
    def leave(s,i):
        o=s.own[i]; s.own[i]={}
        if o:
            w=np.array([min(q[0],8) for q in o.values()],float); F=np.concatenate([phi(q[2],q[3]) for q in o.values()]); y=np.sqrt([q[1]/q[0] for q in o.values()])
            s.shelf=(s.shelf+[(o,(F*w[:,None]).T@F,F.T@(w*y))])[-s.last:]
    def born(s,i,p): super().born(i,p); s.last and (s.leave(i),s.read(i))
class WatchShelf(Shelf,Learner):
    def read(s,i):                                   # as memory: at most ten pots' weight per recipe; of closed pits only the ten best recipes
        D={}
        for o,_,_ in s.shelf:
            for k,q in o.items(): d=D.setdefault(k,[0,0.,q[2],q[3]]); d[0]+=q[0]; d[1]+=q[1]
        P={}
        for k,d in D.items(): P.setdefault(k[0],[]).append((d[1]/(d[0]+1),k,d))
        for p,L_ in P.items():
            if p not in s.w.pit_id: L_=sorted(L_,key=lambda a:-a[0])[:10]
            for _,k,d in L_: s.m[i].add(d[3],p,d[2],d[1]/d[0],min(d[0],10.))
class Rank(Shelf,Table):
    def read(s,i):
        A,b=np.eye(NF)/s.reg,np.zeros(NF)
        for _,x,y in s.shelf: A=A+x; b=b+y
        s.P[i]=np.linalg.inv(A); s.b[i]=b
    def explore(s,i,best):
        if not s.H: return super().explore(i,best)
        k=min(int(s.g.exponential(s.wide)),len(best)-1); v0,p,r=best[k]; C=[]
        for _ in range(s.ncand):
            z=mutate(r,s.g); C.append(mutate(z,s.g) if s.g.random()<.4 else z)
        F=phi(np.array(C),s.w.look[p]); m=F@(s.P[i]@s.b[i]); u=np.sqrt(s.miss**2+.09*np.maximum(((F@s.P[i])*F).sum(1),0)); t=6+np.array([nstep(z) for z in C])
        rate=np.maximum(m[:,None]+u[:,None]*Q,0)**2/t[:,None]; w=np.exp(-Q*Q/2); w/=w.sum(); gain=np.maximum(rate-v0,0)@w; v=s.H*gain-np.maximum(v0-rate@w,0); j=int(v.argmax()); s.tried+=1
        if v[j]<=0: return best[0][1],best[0][2]
        s.cooked+=1; return p,C[j]
A=dict(random=(Random,{}),oracle=(Oracle,{}),watch=(Learner,W),rank=(Rank,W),watch_shelf=(WatchShelf,dict(W,last=100)),rank_shelf=(Rank,dict(W,last=100)),rank_when=(Rank,dict(W,H=20.)),rank_shelf_when=(Rank,dict(W,last=100,H=20.)))
f='rank.jsonl'; done={(r['arm'],r['seed']):r for r in map(json.loads,open(f))} if os.path.exists(f) else {}
for sd in eval(sys.argv[1]):
    for a,(c,k) in A.items():
        if (a,sd) in done: continue
        t=time.process_time(); r=run(lambda w,s:c(w,s,**k),sd,c=CF); done[a,sd]=r=dict(arm=a,seed=sd,food=r['food'],cpu=round(time.process_time()-t,1)); open(f,'a').write(json.dumps(r)+'\n')
    g=lambda a:done[a,sd]['food']; print(sd,{a:(round((g(a)-g('random'))/(g('oracle')-g('random')),3),done[a,sd]['cpu']) for a in A},flush=True)
