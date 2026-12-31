# ruff: noqa: F403, F405
"""Can principles be carried by a shelf of the dead's own pots? Tuning seeds only. The fitter is told the form.
Each dead person leaves a table of its OWN pots. A newborn takes the parent's principles as a starting point, not as evidence, and does
150 gradient steps on what the last n dead left. Principles are then judged in the ordinary stack of the ceiling study (compiled)."""
import sys,json
import fast
from fast import *
from grad import loss_grad
sd_=[np.full((K,DIM),.84),np.full((K,DIM),.84),np.full((K,DIM),.84),np.full(K,.6)]; commons=lambda:[np.asarray(z,'f4').copy() for z in (B0,B1,G0,H0)]
M0=1.8*np.array([1.3,-1.1,.9,-.8]); STAT={}
class Watchers(Learner): pass
def collect(make,seed,T):
    """The wills of a village: (tick of death, [(pit,code)->[n,sum of food,recipe]], looks)"""
    w=Craft(seed,CF); a=make(w,seed); own=[{} for _ in range(50)]; wills=[]; looks={}; was=w.alive.copy()
    for t in range(T):
        for q,p in enumerate(w.pit_id): looks[int(p)]=w.look[q].copy()
        k,g,n=a.act(); was=w.alive.copy(); nw,born=w.step(k,g,n); a.after(nw,born)
        for e in nw:
            if e[1]=='ate': z=own[e[0]].setdefault((int(e[4]),code(e[5])),[0,0.,e[5].copy()]); z[0]+=1; z[1]+=e[6]
        for i in np.flatnonzero(was&~w.alive): wills.append((t,own[i])); own[i]={}
    return wills,looks
def table(wills,looks):
    R=[(p,z[2],z[1]/z[0],z[0]) for _,o in wills for (p,c),z in o.items()]; pits=sorted({r[0] for r in R}); ix={p:j for j,p in enumerate(pits)}
    lk=np.array([looks[p] for p in pits]); m=np.concatenate([(lk*.25+M0[:2]*.0625)/.3125,np.repeat(M0[None,2:],len(pits),0)],1).astype('f4')
    return np.array([ix[r[0]] for r in R]),np.array([r[1] for r in R]),np.sqrt(np.maximum([r[2] for r in R],1e-3)).astype('f4'),np.array([r[3] for r in R],float),m
def learn(p,tab,steps,g,lr=.05,batch=300):
    pi,rec,y,n,m=tab; N=len(y); w=(1/(.12**2/n+.05**2)).astype('f4'); p=[z.copy() for z in p]; X=m.copy(); c0=commons(); ps=np.array([.24,.24,.5,.5]); V=p+[X]; a=[np.zeros_like(z) for z in V]; b=[np.zeros_like(z) for z in V]
    for t in range(steps):
        q=g.integers(0,N,min(batch,N)); _,gp,gX=loss_grad(p,X,pi[q],rec[q],y[q],w[q]*.5)
        G=[u+(v-c)/s**2/N for u,v,c,s in zip(gp,p,c0,sd_)]+[gX+(X-m)/ps**2/N]; r=.003+(lr-.003)*.5*(1+np.cos(np.pi*t/steps))
        for v,u,a_,b_ in zip(V,G,a,b): a_*=.9; a_+=.1*u; b_*=.999; b_+=.001*u*u; v-=(r*a_/(1-.9**(t+1))/(np.sqrt(b_/(1-.999**(t+1)))+1e-8)).astype(v.dtype)
    p[2]/=np.linalg.norm(p[2],axis=1,keepdims=True); return p
def phys(p,sd): ph=Physics(sd,CF); ph.B,ph.B2,ph.G,ph.H=[z.astype('f4') for z in p]; return ph
MADE={}; old=fast.principles; fast.principles=lambda h,sd: MADE[h,sd] if (h,sd) in MADE else old(h,sd)
O={'corr':3.,'tr':0.,'pit':'own','search':'var'}
for sd in eval(sys.argv[1]):
    g=np.random.default_rng([sd,5]); wills,looks=collect(lambda w,s:Learner(w,s,**W),sd,3700); pots_=[sum(z[0] for z in o.values()) for _,o in wills]
    info=dict(dead=len(wills),pots_per_dead=round(np.mean(pots_[-100:]),1),rows_per_dead=round(np.mean([len(o) for _,o in wills[-100:]]),1),pits_per_dead=round(np.mean([len({k[0] for k in o}) for _,o in wills[-100:]]),1),
              by1500=sum(n for (t,_),n in zip(wills,pots_) if t<1500))
    for n in (40,100):
        p=commons()
        for T in (1500,2200,2900,3600):
            S=[x for x in wills if x[0]<T][-n:]; p=learn(p,table(S,looks),150,g)
            if n==100 and T in (1500,2200): MADE[f'shelf100@{T}',sd]=phys(p,sd)
        MADE[f'shelf{n}',sd]=phys(p,sd); info[f'shelf{n}_pots']=sum(sum(z[0] for z in o.values()) for _,o in S)
        MADE[f'once{n}',sd]=phys(learn(commons(),table(S,looks),150,g),sd)
    q=p                                             # now the diet of people who hold these principles
    for r in (1,2):
        ph=phys(q,sd); W2,lk=collect(lambda w,s:Layers(w,s,head=ph,pit='own',search='var',corr=3.,tr=0.),sd,3000); S=W2[-100:]; q=learn(q,table(S,lk),150,g); MADE[f'diet{r}',sd]=phys(q,sd)
        q0=learn(commons(),table(S,lk),600,g); MADE[f'diet{r}_fresh',sd]=phys(q0,sd)
    v=fast.Valley(sd); F={}
    for a,(kw,k) in {**OTHER,'watch':({},3)}.items(): F[a]=np.mean([v.go(kw,r,k)['food'] for r in (0,1)])
    for h in ['life','v5000','village']+[h for h,s in MADE if s==sd]: F[h]=np.mean([v.go({**O,'head':h},r)['food'] for r in (0,1)])
    print(json.dumps(dict(seed=sd,**info,**{a:round((f-F['random'])/(F['oracle']-F['random']),3) for a,f in F.items()})),flush=True)
