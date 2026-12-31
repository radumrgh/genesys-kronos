"""Controllers for CRAFT. Every learner starts from the same instinct (the best rule without learning, tuned on other valleys)."""
import numpy as np,os
from world import *
HERE=os.path.dirname(os.path.abspath(__file__)); TAG=os.environ.get('CRAFT_TAG',''); PW=(1+NA)**np.arange(L)
_P=[int(z) for z in PW]
def code(r): return sum((int(a)+1)*p for a,p in zip(r,_P))
def nstep(r): return sum(1 for a in r if a>=0)
def tidy(r): r=[a for a in r if a>=0][:L]; return np.array(r+[-1]*(L-len(r)))
def mutate(r,g):
    r=[a for a in r if a>=0]; u=g.random()
    if r and u<.35: j=g.integers(len(r)); r[j]=r[j]//D*D+(r[j]%D+g.integers(1,D))%D       # another strength
    elif r and u<.6: r[g.integers(len(r))]=g.integers(NA)                                  # another treatment
    elif r and u<.7 and len(r)>1: j=g.integers(len(r)-1); r[j],r[j+1]=r[j+1],r[j]          # another order
    elif u<.9 and len(r)<L: r.insert(g.integers(len(r)+1),g.integers(NA))
    elif r: r.pop(g.integers(len(r)))
    return tidy(r)
class Eyes:
    """What a controller may see. Hidden state (condition of roots and pots, physics, stock, kind) raises AttributeError."""
    OK={'c','t','alive','busy','age','e','look','pit_id','last_src','tab','walk','near','near_tab'}
    def __init__(s,w): s.__dict__['_w']=w
    def __getattr__(s,k):
        if k not in Eyes.OK: raise AttributeError('hidden from controllers: '+k)
        return {'on':s._w.tab['on']} if k=='tab' else getattr(s._w,k)
STAY=20.                                             # a walk is weighed against about this many pots at the new place
class Base:
    share=False; pwatch=0.; sees_all=False
    def __init__(s,w,seed,**k):
        s.w=w if (s.sees_all or k.pop('sees_all',False)) else Eyes(w); s.seed=seed; s.g=np.random.default_rng([seed,9]); s.q=[[] for _ in range(w.c.N)]; s.rate=lambda y,n:y/(w.c.t_gather+1+n)
        for a,b in k.items(): setattr(s,a,b)
        s.setup()
    def setup(s): pass
    def born(s,i,p): pass
    def learn(s,ev): pass
    def act(s):
        w=s.w; kind=np.zeros(w.c.N,int); arg=np.zeros(w.c.N,int); note={}
        for i in np.flatnonzero(w.alive&(w.busy==0)):
            if not s.q[i]: s.q[i]=s.decide(i)
            a=s.q[i].pop(0); kind[i],arg[i]=a[0],a[1]
            if a[0]==WRITE: note[i]=a[2]
        return kind,arg,note
    def make(s,pit,rec): return [(GATHER,pit)]+[(WORK,int(a)) for a in rec if a>=0]+[(FINISH,0)]
    def after(s,news,born):
        for i,p in born: s.q[i]=[]; s.born(i,p)
        for ev in news: s.learn(ev)
class Random(Base):
    def decide(s,i): return s.make(s.g.integers(s.w.c.S),tidy(s.g.integers(0,NA,s.g.integers(0,L+1))))
class Oracle(Base):
    sees_all=True
    def setup(s): s.b={}; s.f=f'{HERE}/cache/o{TAG}{s.w.ph.seed}.npz'; s.new=False; s.b=dict(np.load(s.f)) if os.path.exists(s.f) else {}
    def get(s,i,n):
        kd=int(s.w.kind[i]) if s.w.c.kinds>1 else None; n=str(n) if kd is None else f'{n}_{kd}'
        if n not in s.b: b=best_recipe(s.w.ph,s.w.ph.pit(int(n.split('_')[0]))[0],kind=kd); s.b[n]=np.append(b[0],b[2]); s.new=True
        return s.b[n]
    def decide(s,i):
        o=[s.get(i,n) for n in s.w.pit_id]; v=np.array([z[-1] for z in o])
        if s.w.c.side: m=np.array([s.w.c.t_gather+1+nstep(z[:L]) for z in o]); v=v*m/(m+s.w.walk(i)/STAY)
        k=int(np.argmax(v)); return s.make(k,o[k][:L].astype(int))
    def close(s):
        if s.new: os.makedirs(HERE+'/cache',exist_ok=True); np.savez(s.f,**s.b)
_I=None
def instinct():                                      # look -> (recipe, food expected): made by make_instinct.py on tuning valleys
    global _I
    if _I is None: z=np.load(HERE+f'/instinct{TAG}.npz'); _I=(z['grid'],z['rec'],z['y'])
    return _I
_C={}
def inst3(look):                                     # recipe, food expected, code, steps
    k=(float(look[0]),float(look[1]))
    if k not in _C:
        g,r,y=instinct(); j=((g-look)**2).sum(1).argmin(); _C[k]=(r[j],float(y[j]),code(r[j]),nstep(r[j]))
    return _C[k]
def inst(look): return inst3(look)[:2]
class Rule(Base):                                    # G1: no memory, no learning
    def decide(s,i):
        o=[inst(v) for v in s.w.look]; k=int(np.argmax([s.rate(y,nstep(r)+a/STAY) for (r,y),a in zip(o,s.w.walk(i))])); return s.make(k,o[k][0])
class Mem:                                           # a person's memory: one row per (pit, recipe)
    def __init__(s): s.key={}; s.cid={}; s.n=0; m=64; s.pit=np.zeros(m,int); s.look=np.zeros((m,2)); s.c=np.zeros(m,int); s.sw=np.zeros(m); s.sy=np.zeros(m); s.recs=[]; s.len=np.zeros(m)
    def add(s,look,pit,rec,y,w):
        c=code(rec); k=(pit,c)
        if k not in s.key:
            if s.n==len(s.pit):
                for a in ('pit','look','c','sw','sy','len'): z=getattr(s,a); setattr(s,a,np.concatenate([z,np.zeros_like(z)]))
            if c not in s.cid: s.cid[c]=len(s.recs); s.recs.append(np.array(rec)); s.len[len(s.recs)-1]=nstep(rec)
            s.key[k]=s.n; s.pit[s.n]=pit; s.look[s.n]=look; s.c[s.n]=s.cid[c]; s.n+=1
        j=s.key[k]; s.sw[j]+=w; s.sy[j]+=w*y
class Learner(Base):
    """Remember what each recipe gave at each pit, trust it less at pits that look different, repeat the best, vary it a little."""
    eps=.12; e0=.5; half=20.; wide=.1; linst=1.; lam=.2; tau=.5; far=.35; wsaw=.6; pooled=False; fresh=True; epit=None; ywatch=0.; yread=0.; young=150; pwatch=0.; pread=0.; pwrite=0.; trust=None; hermits=0
    # trust: None = believe everyone alike; 'agree' = believe those whose pots turned out as they said when I cooked the same; 'told' = given the kinds (not a legal rival)
    def setup(s):
        N=s.w.c.N; one=Mem(); s.m=[one if s.pooled else Mem() for _ in range(N)]
        if s.trust: s.llr=np.zeros((N,N)); s.heard=[{} for _ in range(N)]
        if s.trust=='told' and s.pooled: s.by=[Mem() for _ in range(s.w.c.kinds)]; s.m=[s.by[k] for k in s.w.kind]
    def born(s,i,p):
        if not s.pooled: s.m[i]=Mem()
        if s.trust: s.llr[i]=0; s.llr[:,i]=0; s.heard[i]={}
        if s.trust=='told' and s.pooled: s.m[i]=s.by[s.w.kind[i]]
    def weigh(s,i,how,j,pit,rec,y):                   # how much what I saw at j's door counts for my own body
        if how=='read' or not s.trust: return s.wsaw
        if s.trust=='told': return s.wsaw if s.w.kind[i]==s.w.kind[j] else 0.
        s.heard[i].setdefault((pit,code(rec)),[]).append((j,y)); return s.wsaw/(1+np.exp(-s.llr[i,j]))
    def check(s,i,pit,rec,y):                         # my own pot tests everyone who showed me the same one
        for j,z in s.heard[i].get((pit,code(rec)),()):
            d=np.log(y/z); s.llr[i,j]=np.clip(s.llr[i,j]-d*d/2*(1/.45**2-1/.9**2)+np.log(2.),-4,4)
    def learn(s,ev):
        i,how,j,look,pit,rec,y=ev
        if s.trust=='agree' and how=='ate': s.check(i,pit,rec,y)
        if how=='read':
            if (rec==-2).any(): rec=tidy([s.g.integers(NA) if a==-2 else a for a in rec])   # a worn mark must be guessed
            else: rec=tidy(rec)
        v=1. if how=='ate' else s.weigh(i,how,j,pit,rec,y)
        if v>.02: s.m[i].add(look,pit,rec,y,v)
    def value(s,i):                                   # S x recipes table of expected food
        m=s.m[i]; w=s.w; n=m.n; R=len(m.recs)
        if not n: s.W=s.Y=None; return np.zeros((w.c.S,0)),[]
        d=((w.look[:,None]-m.look[None,:n])**2).sum(-1); k=np.where(w.pit_id[:,None]==m.pit[None,:n],1.,s.far*np.exp(-d/(2*s.tau**2)))
        A=k*m.sw[:n]; B=k*m.sy[:n]; c=m.c[:n]; idx=(c+R*np.arange(w.c.S)[:,None]).ravel()
        W=np.bincount(idx,A.ravel(),R*w.c.S).reshape(-1,R); Y=np.bincount(idx,B.ravel(),R*w.c.S).reshape(-1,R)
        s.W,s.Y=W,Y; return (Y+s.lam*.06)/(W+s.lam),m.recs
    def pick(s,i):                                    # best recipe at every open pit, best pit first
        w=s.w; V,recs=s.value(i); m=s.m[i]; t0=(w.c.t_gather+1+w.walk(i)/STAY); best=[]
        if len(recs): q=V/(t0[:,None]+m.len[:len(recs)]); jb=q.argmax(1)
        for p in range(w.c.S):
            r,y,c,n=inst3(w.look[p]); j=m.cid.get(c)
            if j is not None: y=(s.Y[p,j]+s.linst*y)/(s.W[p,j]+s.linst)      # instinct's promise gives way to what was tasted
            b=(y/(t0[p]+n),p,r)
            if len(recs) and q[p,jb[p]]>b[0]: b=(q[p,jb[p]],p,recs[jb[p]])
            best.append(b)
        best.sort(key=lambda z:-z[0]); return best
    def explore(s,i,best):
        k=min(int(s.g.exponential(s.wide)),len(best)-1); return best[k][1],s.vary(i,best[k][1],best[k][2])
    def vary(s,i,p,r):
        z=mutate(r,s.g)
        if s.fresh:                                    # do not repeat what was already tried here; take a bigger step when all near ones were
            for h in range(12):
                if (int(s.w.pit_id[p]),code(z)) not in s.m[i].key: break
                z=mutate(r,s.g) if h<6 else mutate(mutate(r,s.g),s.g)
        return z
    def decide(s,i):
        w=s.w; u=s.g.random()
        if s.hermits and i%s.hermits==0: u=1.
        if u<(s.ywatch if s.ywatch and w.age[i]<s.young else s.pwatch*(2 if w.age[i]<40 else 1)):
            c=np.flatnonzero(w.alive&(w.last_src>=0)&(np.arange(w.c.N)!=i)&w.near(i))
            if len(c): z=s.g.choice(c,min(6,len(c)),replace=False); return [(WATCH,int(z[w.e[z].argmax()]))]   # the best fed of a few neighbours
        elif s.pread and s.g.random()<(s.yread if s.yread and w.age[i]<s.young else s.pread*(2 if w.age[i]<40 else 1)) and w.near_tab(i).any(): return [(READ,int(s.g.choice(np.flatnonzero(w.near_tab(i)))))]
        if s.pwrite and s.g.random()<s.pwrite and s.m[i].n:
            m=s.m[i]; j=int(np.argmax(np.where(np.isin(m.pit[:m.n],w.pit_id),(m.sy[:m.n]+.06*s.lam)/(m.sw[:m.n]+s.lam),0)))
            if m.sw[j]>=2: return [(WRITE,0,(m.look[j],m.pit[j],m.recs[m.c[j]],m.sy[j]/m.sw[j]))]
        best=s.pick(i)
        eps=s.eps+s.e0*.5**(w.age[i]/(9*s.half))
        if s.epit: m=s.m[i]; eps=s.eps+s.epit*np.exp(-(m.sw[:m.n]*(m.pit[:m.n]==w.pit_id[best[0][1]])).sum()/400)     # explore a pit while it is new
        if s.g.random()<eps: p,r=s.explore(i,best)
        else: _,p,r=best[0]
        return s.make(p,r)
def run(make,seed,T=10000,burn=4000,c=None):
    w=Craft(seed,c); a=make(w,seed); made=np.zeros(T); pop=np.zeros(T); old=[]; kinds=np.zeros(7); ag=np.zeros((2,7)); hg=np.zeros((2,7)); hm=np.zeros(w.c.N,bool); hm[::getattr(a,'hermits',0) or w.c.N+1]=bool(getattr(a,'hermits',0)); worn=[0,0]
    for t in range(T):
        k,g,n=a.act(); kinds+=np.bincount(k[w.alive&(w.busy==0)],minlength=7); age=w.age.copy(); news,born=w.step(k,g,n); a.after(news,born)
        made[t]=w.made.sum(); pop[t]=w.alive.sum()
        for ev in news:
            if ev[1]=='read': worn[0]+=(ev[5]==-2).sum(); worn[1]+=((ev[5]>=0)|(ev[5]==-2)).sum()
        if t>=burn: b=np.minimum(age//200,6); A_=w.alive&~hm; ag[0]+=np.bincount(b[A_],w.made[A_],7); ag[1]+=np.bincount(b[A_],minlength=7); A_=w.alive&hm; hg[0]+=np.bincount(b[A_],w.made[A_],7); hg[1]+=np.bincount(b[A_],minlength=7); q=age>=800; old.append((w.made[q].sum(),(w.alive&q).sum()))
    if hasattr(a,'close'): a.close()
    o=np.array(old).sum(0); N=w.c.N
    return dict(food=made[burn:].mean()/N,win=[made[burn+j*(T-burn)//3:burn+(j+1)*(T-burn)//3].mean()/N for j in range(3)],head=made[burn:].sum()/max(pop[burn:].sum(),1),old=o[0]/max(o[1],1),pop=pop[burn:].mean(),births=w.births,deaths=int(w.deaths),pots=w.pots,pits=w.npit,ages=(ag[0]/np.maximum(ag[1],1)).tolist(),agesum=ag.tolist(),hermit=hg.tolist(),worn=float(worn[0]/max(worn[1],1)),early=made[:burn].mean()/N,kinds=(kinds/kinds.sum()).round(3).tolist())
NF=L*NA+K*K+K*5+3
def phi(recs,look):                                  # what a careful table keeper would tabulate: place, neighbours, amount, look
    recs=np.atleast_2d(recs); n=len(recs); F=np.zeros((n,NF)); r=np.arange(n); k=recs//D; amt=np.zeros((n,K))
    for j in range(L):
        o=recs[:,j]>=0; F[r[o],j*NA+recs[o,j]]=1; amt[r[o],k[o,j]]+=DOSE[recs[o,j]%D]
        if j: o=o&(recs[:,j-1]>=0); F[r[o],L*NA+k[o,j-1]*K+k[o,j]]+=1
    b=L*NA+K*K; lk=np.asarray(look)*.5; F[:,b:b+K]=amt*.5; F[:,b+K:b+2*K]=amt**2*.2; F[:,b+2*K:b+3*K]=amt*lk[0]; F[:,b+3*K:b+4*K]=amt*lk[1]; F[:,b+4*K:b+5*K]=amt*amt.sum(1,keepdims=True)*.1
    F[:,-3]=1; F[:,-2]=lk[0]; F[:,-1]=lk[1]; return F
class Table(Learner):
    """The same learner, but what it tries next is chosen by a ridge regression over everything it knows, at all pits."""
    kap=.5; ncand=40; reg=1.
    def setup(s): super().setup(); n=1 if s.pooled else s.w.c.N; s.P=[np.eye(NF)/s.reg for _ in range(n)]; s.b=[np.zeros(NF) for _ in range(n)]
    def born(s,i,p):
        super().born(i,p)
        if not s.pooled: s.P[i]=np.eye(NF)/s.reg; s.b[i]=np.zeros(NF)
    def learn(s,ev):
        super().learn(ev); i=0 if s.pooled else ev[0]; rec=ev[5]
        if (rec==-2).any(): return
        f=phi(rec,ev[3])[0]*(1 if ev[1]=='ate' else .7); y=np.sqrt(max(ev[6],0))*(1 if ev[1]=='ate' else .7); Pf=s.P[i]@f
        s.P[i]-=np.outer(Pf,Pf)/(1+f@Pf); s.b[i]+=f*y
    def explore(s,i,best):
        q=0 if s.pooled else i; k=min(int(s.g.exponential(s.wide)),len(best)-1); _,p,r=best[k]; C=[]
        for _ in range(s.ncand):
            z=mutate(r,s.g)
            if s.g.random()<.4: z=mutate(z,s.g)
            C.append(z)
        F=phi(np.array(C),s.w.look[p]); m=F@(s.P[q]@s.b[q]); u=np.sqrt(np.maximum(((F@s.P[q])*F).sum(1),0))
        v=np.maximum(m+s.kap*.3*u,0)**2/(s.w.c.t_gather+1+np.array([nstep(z) for z in C])); return p,C[int(v.argmax())]
class CopyRich(Learner):
    """Copy the most successful: repeat exactly what the richest living person cooked last, free of charge, varying it now and then."""
    eps=.1; sees_all=True
    def decide(s,i):
        w=s.w; op=np.isin(w.last_src,w.pit_id)&w.alive
        if not op.any(): b=s.pick(i)[0]; return s.make(b[1],b[2])
        j=int(np.where(op,w.e+1e-6*w.last_y,-1).argmax()); p=int(np.flatnonzero(w.pit_id==w.last_src[j])[0]); r=tidy(w.last_rec[j])
        return s.make(p,mutate(r,s.g) if s.g.random()<s.eps else r)
