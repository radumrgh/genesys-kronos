"""Attacks on CRAFT. Imitator: remembers ONE recipe and one number, no tables, no statistics. Net2: better tuned shared net."""
import sys; sys.path.insert(0,'..')
from agents import *; from sharednet import SharedNet; import torch
class Imitator(Base):
    """one slot: (pit, recipe, what it gave). Watch now and then, adopt what looked better per tick, vary now and then, keep what is better."""
    pw=.15; eps=.1; a=.3; rich=3; sh=.5; two=.0
    def setup(s): N=s.w.c.N; s.s=[None]*N; s.tr=[False]*N
    def born(s,i,p): s.s[i]=None
    def v(s,z): return z[2]/(s.w.c.t_gather+1+nstep(z[1]))
    def learn(s,ev):
        i,how,j,look,pit,rec,y=ev; rec=tidy(rec); z=s.s[i]
        if z is None: s.s[i]=[pit,rec,y,look]; return
        same=pit==z[0] and code(rec)==code(z[1])
        if same: z[2]+=s.a*(y-z[2]) 
        elif s.v([pit,rec,y])>s.v(z)*(1.0 if pit==z[0] or pit in s.w.pit_id else 9): s.s[i]=[pit,rec,s.sh*y+(1-s.sh)*z[2],look]
    def decide(s,i):
        w=s.w; z=s.s[i]; g=s.g
        if g.random()<s.pw or z is None:
            c=np.flatnonzero(w.alive&(w.last_src>=0)&np.isin(w.last_src,w.pit_id)&(np.arange(w.c.N)!=i)&w.near(i))
            if len(c) and (z is not None or g.random()<.9): q=g.choice(c,min(s.rich,len(c)),replace=False); return [(WATCH,int(q[w.e[q].argmax()]))]
        if z is None: o=[inst(v) for v in w.look]; k=int(np.argmax([s.rate(y,nstep(r)+a/STAY) for (r,y),a in zip(o,w.walk(i))])); return s.make(k,o[k][0])
        h=np.flatnonzero(w.pit_id==z[0])
        if len(h)==0: k=int(((w.look-z[3])**2).sum(1).argmin()); s.s[i]=[w.pit_id[k],z[1],z[2]*.5,w.look[k]]; z=s.s[i]
        else: k=int(h[0])
        return s.make(k,(mutate(mutate(z[1],g),g) if g.random()<s.two else mutate(z[1],g)) if g.random()<s.eps else z[1])
class Net2(SharedNet):
    """Same free shared memory; ensemble of 3 trained longer on sqrt food; also scores untested pits, and picks new trials by an optimistic bound."""
    kap=1.; every=200; nst=250; nn=3; keep=8000; epsnew=.0
    def after(s,news,born):
        Learner.after(s,news,born)
        if s.w.t%s.every==0 and len(s.food_seen)>200:
            X=torch.tensor(np.array(s.F[-s.keep:]),dtype=torch.float32); Y=torch.tensor(np.array(s.food_seen[-s.keep:]),dtype=torch.float32); s.top={}
            if s.nets is None:
                torch.manual_seed(s.seed); s.nets=[torch.nn.Sequential(torch.nn.Linear(X.shape[1],128),torch.nn.SiLU(),torch.nn.Linear(128,128),torch.nn.SiLU(),torch.nn.Linear(128,1)) for _ in range(s.nn)]; s.opt=[torch.optim.AdamW(n.parameters(),lr=2e-3,weight_decay=1e-2) for n in s.nets]
            n=len(Y); pr=torch.tensor(np.r_[np.ones(max(n-1500,0)),np.full(min(n,1500),4.)])      # recent pits count more
            for nn,o in zip(s.nets,s.opt):
                for _ in range(s.nst): q=torch.multinomial(pr,256,True); l=((nn(X[q])[:,0]-Y[q])**2).mean(); o.zero_grad(); l.backward(); o.step()
    def vary(s,i,p,r):
        if s.nets is None or s.g.random()<.15: return Learner.vary(s,i,p,r)
        P=int(s.w.pit_id[p]); T_=(P,int(s.w.kind[i])) if s.trust=='told' else P
        if not s.top.get(T_):
            C={}; pool=[z for _,q,z in s.best if q==p]+[r]; m=s.m[i]; J=np.flatnonzero(m.pit[:m.n]==P)
            if len(J): v=m.sy[J]/(m.sw[J]+.3)/(s.w.c.t_gather+1+m.len[m.c[J]]); pool+=[m.recs[m.c[j]] for j in J[np.argsort(-v)[:8]]]
            for rd in range(3):
                for _ in range(250):
                    z=pool[int(s.g.integers(len(pool)))]
                    for _ in range(1+int(s.g.integers(3))): z=mutate(z,s.g)
                    if (P,code(z)) not in m.key: C[code(z)]=z
                L_=list(C.values()); X=torch.tensor(s.feat(i,np.array(L_),s.w.look[p]),dtype=torch.float32)
                with torch.no_grad(): f=torch.stack([n(X)[:,0] for n in s.nets]).numpy()
                v=np.maximum(f.mean(0)+f.std(0)*s.kap,0)**2/(s.w.c.t_gather+1+np.array([nstep(z) for z in L_])); o=np.argsort(-v); pool=[L_[j] for j in o[:25]]
            s.top[T_]=[L_[j] for j in o[:10]]
        return s.top[T_].pop(0)
