"""The best rule without learning: for each look of a root, the recipe with the most food per tick averaged over many
tuning valleys (seeds 0-39). This is the strongest hand rule: it knows what treatments do in general."""
import numpy as np
from agents import *
import sys
c=Cfg(**eval(sys.argv[1])) if len(sys.argv)>1 else Cfg(); S=[(sd,n) for sd in range(40) for n in range(30)]; phs=[Physics(sd,c) for sd in range(40)]
X=[phs[a].pit(n) for a,n in S]; look=np.array([v for _,v in X]); x0=np.array([x for x,_ in X]); g=np.random.default_rng(0)
def table(recs): # pits x recipes
    recs=np.array(recs); out=np.empty((len(S),len(recs)),'f4')
    for a in range(40):
        f=lambda k: phs[a].cook(np.broadcast_to(x0[a*30:a*30+30,None],(30,len(recs),DIM)),np.broadcast_to(recs,(30,)+recs.shape),k)
        out[a*30:a*30+30]=f(None) if c.kinds==1 else sum(f(k) for k in range(c.kinds))/c.kinds      # instinct cannot know the constitution
    return out,(recs>=0).sum(1)
mean=Physics(0,Cfg(**{**c.__dict__,'phys':0.})); C={code([-1]*L):tidy([])}
for v in [(a,b) for a in np.linspace(0,2.6,5) for b in np.linspace(-2.4,.2,5)]:
    r=best_recipe(mean,c.raw*np.array([*v,.9,-.8],'f4'))[0]; C[code(r)]=r
for _ in range(1500): r=tidy(g.integers(0,NA,g.integers(1,L+1))); C[code(r)]=r
grid=np.array([(a,b) for a in np.linspace(-.5,3.5,9) for b in np.linspace(-3.5,.7,9)]); W=np.exp(-((grid[:,None]-look[None])**2).sum(-1)/(2*.35**2)); W/=W.sum(1,keepdims=True)
recs=list(C.values()); Y,n=table(recs); best=None
for it in range(14):
    V=W@Y; R=V/(c.t_gather+1+n); keep=np.unique(np.argsort(-R,1)[:,:4]); new={}
    print(it,'mean rate',R.max(1).mean().round(4),len(keep),flush=True)
    for k in keep:
        for _ in range(12): r=mutate(recs[k],g); new[code(r)]=r
    recs=[recs[k] for k in keep]+[r for q,r in new.items()]; Y2,n2=table([r for r in new.values()]); Y=np.concatenate([Y[:,keep],Y2],1); n=np.concatenate([n[keep],n2])
R=(W@Y)/(c.t_gather+1+n); b=R.argmax(1); np.savez(HERE+f'/instinct{sys.argv[2] if len(sys.argv)>2 else TAG}.npz',grid=grid,rec=np.array(recs)[b],y=(W@Y)[np.arange(len(grid)),b])
