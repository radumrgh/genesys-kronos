"""Reference points, not rivals: villagers who are TOLD how the treatments work in this valley (and, with two constitutions,
their own), but must still find out the hidden condition of every pit by eating. They answer: is the gap above the simple
social learners closable at all, and is it closable by principles rather than by more recipes?
prior  : never learns about a pit; cooks what the principles say for a root that looks like this.
pooled : one free shared cloud of guesses about each pit, corrected by every pot anyone eats."""
from agents import *
class ToldPhysics(Base):
    sees_all=True; pits_learned=True; eps=.12; n=800; every=40
    ph=None                                          # a fitted guess of the physics can be given instead of the truth
    def setup(s):
        if s.ph is None: s.ph=s.w.ph
        s.cl={}; s.rec={}; s.pots={}; s.known={}; s.stat={}; s.val={}; s.lk={}; s.m0=s.w.c.raw*np.array([1.3,-1.1,.9,-.8])
    def fresh(s,p,n):                                # guesses that fit only the look of the pit
        c=s.w.c; v=1/(1/c.spread**2+1/c.see**2); x=s.g.normal(size=(n,DIM))*c.spread+s.m0
        x[:,:2]=(s.m0[:2]/c.spread**2+s.lk[p]/c.see**2)*v+np.sqrt(v)*s.g.normal(size=(n,2)); return x.astype('f4')
    def cloud(s,p):
        if p not in s.cl: s.lk[p]=s.w.look[int(np.flatnonzero(s.w.pit_id==p)[0])].copy(); s.cl[p]=s.fresh(p,s.n)
        return s.cl[p]
    def plan(s,p,k):                                 # recipes for this pit and eater, best first: what the principles promise, corrected by what those pots really gave
        if (p,k) not in s.rec: x=s.cloud(p); s.rec[p,k]=best_recipe(s.ph,x[s.g.integers(s.n)] if s.known.get(p,0) else x.mean(0),top=40,draws=16,ranked=True,kind=k)[:12]; s.val.pop((p,k),None)
        if (p,k) not in s.val:
            S={h[0]:v for h,v in s.stat.get(p,{}).items() if h[1]==k}; tried=sorted(S.values(),key=lambda v:-(v[3]+.03)/(v[0]+1)/(s.w.c.t_gather+1+nstep(v[2])))[:8]
            C={code(r):r for r in list(s.rec[p,k])+[v[2] for v in tried]}; R=np.array(list(C.values())); X=s.cloud(p)[s.g.integers(0,s.n,64)]
            y=s.ph.cook(np.repeat(X[:,None],len(R),1),np.repeat(R[None],64,0),k).mean(0); n=np.array([S[q][0] if q in S else 0 for q in C]); t=np.array([S[q][3] if q in S else 0. for q in C]); y=(2*y+t)/(2+n)
            v=y/(s.w.c.t_gather+1+(R>=0).sum(1)); o=np.argsort(-v); s.val[p,k]=(R[o],y[o])
        return s.val[p,k]
    def learn(s,ev):
        i,how,j,look,p,rec,y=ev
        if s.pits_learned and how=='ate' and p in s.cl: s.pots.setdefault(p,[]).append((rec,y,int(s.w.kind[i]) if s.w.c.kinds>1 else None))
    def after(s,news,born):
        super().after(news,born); c=s.w.c
        if s.w.t%s.every: return
        for p,Z in s.pots.items():
            if not Z: continue
            S=s.stat.setdefault(p,{})                # per (recipe, eater's kind): pots, sum of log food
            for rec,y,k in Z: q=S.setdefault((code(rec),k),[0,0.,rec,0.]); q[0]+=1; q[1]+=np.log(y)+c.luck**2/2; q[3]+=y
            s.known[p]=s.known.get(p,0)+len(Z); Z.clear(); old=s.cl[p].mean(0); Q=sorted(S.items(),key=lambda z:-z[1][0])[:60]
            R=np.array([z[1][2] for z in Q]); n=np.array([z[1][0] for z in Q],float); my=np.array([z[1][1] for z in Q])/n; ks=None if c.kinds==1 else np.array([z[0][1] for z in Q])
            for tmp in (.4,.2,.1):                      # population Monte Carlo: old guesses jittered at several scales, plus a fifth of fresh guesses, all scored on everything known
                x=s.cl[p]+s.g.choice([0.,.02,.08,.3],(s.n,1))*s.g.normal(size=(s.n,DIM)); m=s.n//5; x[:m]=s.fresh(p,m); x=x.astype('f4'); f=0
                for _ in range(3): f=f+s.ph.cook(np.repeat((x+c.batch*s.g.normal(size=x.shape).astype('f4'))[:,None],len(R),1),np.repeat(R[None],s.n,0),None if ks is None else np.repeat(ks[None],s.n,0))
                d=np.log(f/3)-my; lw=-(d*d/2/(c.luck**2/n+tmp**2)).sum(1)-(((x-s.m0)/c.spread)**2).sum(1)/2-(((x[:,:2]-s.lk[p])/c.see)**2).sum(1)/2
                w=np.exp(lw-lw.max()); w/=w.sum(); s.cl[p]=x[s.g.choice(s.n,s.n,p=w)]
            for z in [z for z in s.val if z[0]==p]: s.val.pop(z)
            if np.abs(s.cl[p].mean(0)-old).max()>.04 or s.w.t%400==0: [s.rec.pop(z) for z in [z for z in s.rec if z[0]==p]]
    def decide(s,i):
        w=s.w; k=int(w.kind[i]) if w.c.kinds>1 else None; T=[s.plan(int(p),k) for p in w.pit_id]; t0=w.c.t_gather+1; a=w.walk(i)/STAY
        v=[y[0]/(t0+nstep(R[0])+a[q]) for q,(R,y) in enumerate(T)]; b=int(np.argmax(v)); j=0
        if s.pits_learned and s.g.random()<s.eps: b=b if s.g.random()<.6 else int(s.g.integers(w.c.S)); j=int(s.g.integers(len(T[b][0])))
        return s.make(b,T[b][0][j])
