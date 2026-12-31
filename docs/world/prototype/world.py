"""CRAFT: a valley where food must be made by a process nobody can see inside.
A batch of root carries a hidden condition x in R^4 (say bitter, wet, tough, sour); two of the four show, roughly, on
the root at its pit. Six treatments, two strengths each, push x along fixed directions, but what a treatment does depends on the
condition it finds (heat dries a wet root and scorches a dry one), so order matters. Nothing shows until the pot is eaten. Pits run out
or flood and new ones open with other roots: recipes expire, the way the treatments work does not.
One step(kind,arg,...) function; controllers live elsewhere. No reward is defined: the world counts food made."""
import numpy as np
from dataclasses import dataclass
REST,GATHER,WORK,FINISH,WATCH,WRITE,READ=range(7)
K,D,L,DIM=6,2,5,4; NA=K*D; DOSE=np.array([.6,1.3],np.float32)
@dataclass
class Cfg:
    N:int=50; S:int=6               # people slots, open pits
    phys:float=1.2                 # how far this valley's treatments differ from the common ones
    raw:float=1.8   # how far a fresh root is from edible
    spread:float=.5                # how much pits differ
    width:float=1.8; beta:float=4.  # how exact the end condition must be; how sharp the gates are
    batch:float=.12; luck:float=.2 # batch to batch variation of the root; of the pot
    base:float=.03                  # food in any pot, however badly made
    stock:float=4500.; flood:float=1/8000.  # batches in a pit; chance per tick that it floods
    see:float=.25                   # noise of the look of a root
    t_gather:int=5; t_write:int=6   # ticks to fetch roots; to shape, mark and fire a tablet
    slip:float=.25; pot_noise:float=.25   # onlooker misjudges a strength by one level; misjudges the pot
    tablets:int=40; wear:float=1/250.     # standing room for tablets; chance per tick and mark that weather wipes it
    burn:float=.01; e0:float=1.; emax:float=3.; e_birth:float=2.; life:tuple=(1000,1400); arrive:float=.004
    # --- parts added in final/. With these defaults the world is CRAFT version 3, bit for bit ---
    side:float=0.; sight:float=10.  # side of the (wrapping) valley in ticks of walking, 0 = no distance; how far one can watch or read
    kinds:int=1; apart:float=1.2; heir:float=.7  # hidden constitutions; how far apart their ideal foods are; chance that a child takes after its parent
    fixed_pits:bool=False          # the n-th pit has the same size and flood day in every arm of a seed, so that paired runs differ only by behaviour
    spoil:float=0.                 # share of a person's store that rots per tick. 0 = version 3: a hard cap (emax) throws the surplus away and parents are drawn at random
_c=np.random.default_rng(424242)    # what treatments do in general: the same in every valley, so instinct can know it
def _unit(a): return a/np.linalg.norm(a,axis=-1,keepdims=True)
def _simplex(d):                    # d+1 directions that together can push anywhere: without this most roots are beyond help
    a=np.eye(d+1)-1/(d+1); return _unit(a@np.linalg.svd(a)[2][:d].T)
B0=np.concatenate([_simplex(DIM)@np.linalg.qr(_c.normal(size=(DIM,DIM)))[0],_unit(_c.normal(size=(K-DIM-1,DIM)))])*1.2
G0=_unit(_c.normal(size=(K,DIM))); H0=_c.normal(size=K)*.35
B1=_unit(_c.normal(size=(K,DIM)))*.9   # what the same treatment does to a batch in the wrong condition
class Physics:
    def __init__(s,seed,c):
        r=np.random.default_rng([seed,1]); s.c=c; s.seed=seed; p=c.phys
        s.B=(B0+p*.7*r.normal(size=B0.shape)).astype('f4'); s.B2=(B1+p*.7*r.normal(size=B0.shape)).astype('f4'); s.G=(_unit(G0+p*.7*r.normal(size=G0.shape))).astype('f4')
        s.H=(H0+p*.5*r.normal(size=K)).astype('f4')
        q=np.random.default_rng([seed,4]); s.want=np.zeros((max(c.kinds,2),DIM),'f4')     # the condition each constitution finds good
        if c.kinds>1: u=_unit(q.normal(size=DIM)); s.want=np.array([-u,u],'f4')*c.apart/2
    def pit(s,n):                   # the n-th pit ever opened in this valley: hidden condition and its visible look
        r=np.random.default_rng([s.seed,2,n]); x=r.normal(size=DIM)*s.c.spread+s.c.raw*np.array([1.3,-1.1,.9,-.8])
        return x.astype('f4'),(x[:2]+s.c.see*r.normal(size=2)).astype('f4')
    def apply(s,x,a):               # x (...,DIM), a (...) treatment-strength codes, -1 = nothing
        k=np.maximum(a,0)//D; g=1/(1+np.exp(np.clip(-s.c.beta*((s.G[k]*x).sum(-1)-s.H[k]),-40,40)))
        g=g[...,None].astype('f4')
        return x+np.where(a>=0,DOSE[np.maximum(a,0)%D],0)[...,None].astype('f4')*(g*s.B[k]+(1-g)*s.B2[k])
    def quality(s,x,kind=None):      # good food is the condition 0, or the one this eater's constitution wants
        if kind is not None and s.c.kinds>1: x=x-s.want[kind]
        return (1+(x*x).sum(-1)/s.c.width**2)**-2.
    def place(s,n): return np.random.default_rng([s.seed,5,n]).random(2)*s.c.side
    def food(s,x,kind=None): return s.c.base+s.quality(x,kind)
    def cook(s,x,rec,kind=None):              # rec (...,L)
        for j in range(L): x=s.apply(x,rec[...,j])
        return s.food(x,kind)
class Craft:
    def __init__(s,seed,c=None):
        s.c=c=c or Cfg(); s.ph=Physics(seed,c); s.r=np.random.default_rng([seed,3]); N=c.N; s.t=0
        s.alive=np.ones(N,bool); s.e=np.full(N,c.e0); s.age=s.r.integers(0,1000,N); s.span=s.r.integers(*c.life,N)
        s.busy=np.zeros(N,int); s.hold=np.full(N,-1); s.x=np.zeros((N,DIM),'f4'); s.rec=np.full((N,L),-1); s.nw=np.zeros(N,int)
        s.last_src=np.full(N,-1); s.last_rec=np.full((N,L),-1); s.last_y=np.zeros(N)      # the pot that stands by the door
        s.npit=0; s.pit_id=np.zeros(c.S,int); s.pit_x=np.zeros((c.S,DIM),'f4'); s.look=np.zeros((c.S,2),'f4'); s.stock=np.zeros(c.S)
        s.at=np.zeros((c.S,2)); s.g2=np.random.default_rng([seed,6]); s.pos=s.g2.random((N,2))*c.side; s.kind=s.g2.integers(0,max(c.kinds,1),N)
        s.last_look=np.zeros((N,2),'f4'); s.tpos=np.zeros((c.tablets,2))
        s.flood_at=np.zeros(c.S,int); s.worn_in=np.zeros(c.S)
        for i in range(c.S): s._open(i); s.stock[i]*=s.worn_in[i] if c.fixed_pits else s.r.random()      # old and new pits side by side from the start
        s.tab=dict(on=np.zeros(c.tablets,bool),look=np.zeros((c.tablets,2),'f4'),pit=np.full(c.tablets,-1),rec=np.full((c.tablets,L),-1),y=np.zeros(c.tablets),lost=np.zeros((c.tablets,L),bool))
        s.made=np.zeros(N); s.pots=0; s.births=0; s.deaths=0
    def _open(s,i):
        s.pit_id[i]=s.npit; s.pit_x[i],s.look[i]=s.ph.pit(s.npit); s.at[i]=s.ph.place(s.npit); q=np.random.default_rng([s.ph.seed,7,s.npit]); s.npit+=1
        s.stock[i]=s.c.stock*(q if s.c.fixed_pits else s.r).uniform(.5,1.5); s.flood_at[i]=s.t+q.geometric(s.c.flood); s.worn_in[i]=q.random()
    def gap(s,a,b): d=np.abs(a-b); d=np.minimum(d,s.c.side-d); return np.sqrt((d*d).sum(-1))
    def walk(s,i): return np.ceil(s.gap(s.pos[i],s.at)).astype(int) if s.c.side else np.zeros(s.c.S,int)     # ticks from here to every pit
    def near(s,i): return s.gap(s.pos[i],s.pos)<=s.c.sight if s.c.side else np.ones(s.c.N,bool)               # whom i can watch
    def near_tab(s,i): return s.tab['on']&(s.gap(s.pos[i],s.tpos)<=s.c.sight) if s.c.side else s.tab['on']   # which tablets i can read
    def step(s,kind,arg,note=None):
        """kind,arg: (N,) ints. note: {i:(look,pit,recipe,claimed food)} for WRITE. Returns what each person learns."""
        c,r,N=s.c,s.r,s.c.N; s.t+=1; ok=s.alive&(s.busy==0); s.busy=np.maximum(s.busy-1,0); news=[]; s.made[:]=0
        g=np.flatnonzero(ok&(kind==GATHER))
        if len(g):
            p=arg[g]; s.hold[g]=s.pit_id[p]; s.last_look[g]=s.look[p]; s.x[g]=s.pit_x[p]+c.batch*r.normal(size=(len(g),DIM)); s.rec[g]=-1; s.nw[g]=0
            s.busy[g]=c.t_gather-1
            if c.side: s.busy[g]+=np.ceil(s.gap(s.pos[g],s.at[p])).astype(int); s.pos[g]=s.at[p]      # walk there, dig, cook on the spot
            np.subtract.at(s.stock,p,1)
        w=np.flatnonzero(ok&(kind==WORK)&(s.hold>=0)&(s.nw<L))
        if len(w): s.x[w]=s.ph.apply(s.x[w],arg[w]); s.rec[w,s.nw[w]]=arg[w]; s.nw[w]+=1
        f=np.flatnonzero(ok&(kind==FINISH)&(s.hold>=0))
        if len(f):
            y=s.ph.food(s.x[f],s.kind[f])*np.exp(c.luck*r.normal(size=len(f))-c.luck**2/2); s.made[f]=y; s.pots+=len(f)
            s.e[f]=s.e[f]+y if c.spoil else np.minimum(s.e[f]+y,c.emax); s.last_src[f]=s.hold[f]; s.last_rec[f]=s.rec[f]; s.last_y[f]=y; s.hold[f]=-1
            news+=[(i,'ate',i,s.last_look[i].copy(),s.last_src[i],s.last_rec[i].copy(),s.last_y[i]) for i in f]
        for i in np.flatnonzero(ok&(kind==WATCH)):
            j=arg[i]
            if j!=i and s.alive[j] and s.last_src[j]>=0 and (not c.side or s.gap(s.pos[i],s.pos[j])<=c.sight):
                q=s.last_rec[j].copy(); m=(q>=0)&(r.random(L)<c.slip); d=np.clip(q%D+r.choice([-1,1],L),0,D-1); q=np.where(m,q//D*D+d,q)
                news.append((i,'saw',j,s.last_look[j].copy(),s.last_src[j],q,s.last_y[j]*np.exp(c.pot_noise*r.normal())))
        T=s.tab; T['lost']|=T['on'][:,None]&(r.random(T['lost'].shape)<c.wear); T['on']&=~T['lost'].all(1)
        for i in np.flatnonzero(ok&(kind==WRITE)):
            s.busy[i]=c.t_write-1; free=np.flatnonzero(~T['on']); q=free[0] if len(free) else np.argmax(T['lost'].sum(1)+.5*r.random(c.tablets))
            T['look'][q],T['pit'][q],T['rec'][q],T['y'][q]=note[i]; T['lost'][q]=False; T['on'][q]=True; s.tpos[q]=s.pos[i]
        for i in np.flatnonzero(ok&(kind==READ)):
            q=arg[i]
            if T['on'][q] and (not c.side or s.gap(s.pos[i],s.tpos[q])<=c.sight): news.append((i,'read',q,T['look'][q].copy(),T['pit'][q],np.where(T['lost'][q],-2,T['rec'][q]),T['y'][q]))  # -2: worn away
        s.age[s.alive]+=1; s.e[s.alive]-=c.burn+c.spoil*np.maximum(s.e[s.alive],0)
        dead=s.alive&((s.e<=0)|(s.age>s.span)); s.deaths+=dead.sum(); s.alive&=~dead; born=[]
        for q in np.flatnonzero(~s.alive&~dead):
            rich=np.flatnonzero(s.alive&(s.e>c.e_birth)); par=-1
            if len(rich): par=r.choice(rich,p=s.e[rich]/s.e[rich].sum()) if c.spoil else r.choice(rich); s.e[par]-=c.e0; s.births+=1
            elif r.random()>=c.arrive: continue
            s.alive[q]=True; s.e[q]=c.e0; s.age[q]=0; s.span[q]=r.integers(*c.life); s.busy[q]=0; s.hold[q]=-1; s.last_src[q]=-1; born.append((q,par))
            s.pos[q]=s.pos[par] if par>=0 else s.g2.random(2)*c.side; same=par>=0 and s.g2.random()<c.heir; s.kind[q]=s.kind[par] if same else s.g2.integers(0,max(c.kinds,1))
        for i in np.flatnonzero((s.stock<=0)|(s.t>=s.flood_at if c.fixed_pits else r.random(c.S)<c.flood)): s._open(i)
        return news,born
def best_recipe(ph,x0,top=60,draws=48,ranked=False,kind=None):
    """Full enumeration by food per tick, then the leaders are re-ranked under the real batch variation."""
    c=ph.c; X=x0[None]; cand=[(np.array([ph.food(x0,kind)/(c.t_gather+1)]),0)]; lev=[X]
    for j in range(L):
        X=ph.apply(np.repeat(lev[-1],NA,0),np.tile(np.arange(NA),len(lev[-1]))) if j<L-1 else None
        if j<L-1: lev.append(X); cand.append((ph.food(X,kind)/(c.t_gather+1+j+1),j+1))
        else:
            X4=lev[-1]; out=np.empty((len(X4),NA),'f4')
            for a in range(NA): out[:,a]=ph.food(ph.apply(X4,np.full(len(X4),a)),kind)
            cand.append((out.ravel()/(c.t_gather+1+L),L))
    recs=[];
    for v,n in cand:
        for q in np.argpartition(-v,min(top,len(v)-1))[:top]:
            z=[-1]*L; m=int(q)
            for j in range(n-1,-1,-1): z[j]=m%NA; m//=NA
            recs.append(z)
    recs=np.array(recs); xs=x0+c.batch*np.random.default_rng(0).normal(size=(draws,1,DIM)).astype('f4')
    y=ph.cook(np.broadcast_to(xs,(draws,len(recs),DIM)),np.broadcast_to(recs,(draws,)+recs.shape),kind).mean(0)
    rate=y/(c.t_gather+1+(recs>=0).sum(1)); b=rate.argmax()
    if ranked: return recs[np.argsort(-rate)]
    return recs[b],y[b],rate[b]
