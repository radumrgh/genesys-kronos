import torch
from agents import *
torch.set_num_threads(1)
class SharedNet(Learner):
    """One free shared memory; every 400 ticks two small nets learn sqrt(food) from generic features of recipe and look; the next trial is the best of 300 variations."""
    pooled=True; e0=0.; eps=.08; epit=.4; fresh=True
    def setup(s): super().setup(); s.F=[]; s.food_seen=[]; s.nets=None; s.top={}
    def feat(s,i,recs,look):                         # told: the net is also given the eater's true constitution
        F=phi(recs,look)
        if s.trust=='told': k=2.*s.w.kind[i]-1; F=np.concatenate([F,k*F[:,L*NA+K*K:]],1)
        return F
    def learn(s,ev): super().learn(ev); s.F.append(s.feat(ev[0],ev[5],ev[3])[0]); s.food_seen.append(np.sqrt(ev[6]))
    def after(s,news,born):
        super().after(news,born)
        if s.w.t%400==0 and len(s.food_seen)>200:
            X=torch.tensor(np.array(s.F[-6000:]),dtype=torch.float32); Y=torch.tensor(np.array(s.food_seen[-6000:]),dtype=torch.float32); s.top={}
            if s.nets is None: torch.manual_seed(s.seed); s.nets=[torch.nn.Sequential(torch.nn.Linear(X.shape[1],96),torch.nn.SiLU(),torch.nn.Linear(96,96),torch.nn.SiLU(),torch.nn.Linear(96,1)) for _ in range(2)]; s.opt=[torch.optim.AdamW(n.parameters(),lr=3e-3,weight_decay=1e-2) for n in s.nets]
            for n,o in zip(s.nets,s.opt):
                for _ in range(300): q=torch.randint(len(Y),(256,)); l=((n(X[q])[:,0]-Y[q])**2).mean(); o.zero_grad(); l.backward(); o.step()
    def vary(s,i,p,r):
        if s.nets is None or s.g.random()<.3: return super().vary(i,p,r)
        P=int(s.w.pit_id[p]); T_=(P,int(s.w.kind[i])) if s.trust=='told' else P
        if not s.top.get(T_):
            C={}; pool=[z for _,q,z in s.best if q==p]+[r]
            for _ in range(300):
                z=pool[0]
                for _ in range(1+int(s.g.integers(4))): z=mutate(z,s.g)
                if (P,code(z)) not in s.m[i].key: C[code(z)]=z
            C=list(C.values()); X=torch.tensor(s.feat(i,np.array(C),s.w.look[p]),dtype=torch.float32)
            with torch.no_grad(): m=torch.stack([n(X)[:,0] for n in s.nets]).numpy()
            v=np.maximum(m.mean(0)+m.std(0)*.5,0)**2/(s.w.c.t_gather+1+np.array([nstep(z) for z in C])); s.top[T_]=[C[j] for j in np.argsort(-v)[:12]]
        return s.top[T_].pop(0)
    def explore(s,i,best): s.best=best; return super().explore(i,best)
