"""Does food bind, and do the skilled leave more children? python economy.py STAGE SEEDS ARMS"""
import sys,json
from arms import *; import agents
from go import ci
from scipy.stats import spearmanr
st=sys.argv[1]; c=Cfg(**STAGE[st]); agents.TAG=st+'_'; z=np.load(HERE+'/instinct.npz'); agents._I=(z['grid'],z['rec'],z['y'])
for n in sys.argv[3].split(','):
    Z=[]
    for sd in eval(sys.argv[2]):
        w=Craft(sd,c); cls,kw=ARMS[n]; a=cls(w,sd,**dict(kw)); N=c.N; waste=made=hung=old=0; f=np.zeros(N); tk=np.zeros(N); kids=np.zeros(N); lives=[]; early=np.zeros(N); start=np.full(N,-1)
        for t in range(10000):
            e=w.e.copy(); al=w.alive.copy(); k,g,m=a.act(); nw,b=w.step(k,g,m); a.after(nw,b)
            f[al]+=w.made[al]; tk[al]+=1
            for q,p in b:
                if p>=0: kids[p]+=1
            d=al&~w.alive
            if t>=4000: waste+=(0 if c.spoil else np.maximum(e+w.made-c.emax,0)[al].sum()); waste+=c.spoil*np.maximum(w.e[w.alive],0).sum(); made+=w.made.sum(); h=d&(w.e<=0); hung+=h.sum(); old+=(d&~h).sum(); lives+=[(f[i]/tk[i],kids[i]) for i in np.flatnonzero(d) if start[i]>=0 and tk[i]>300]
            for q,p in b: f[q]=tk[q]=kids[q]=0; start[q]=t
        v=np.array(lives); r=spearmanr(v[:,0],v[:,1])[0] if len(v)>10 and v[:,1].std() else 0.; top=v[:,0]>np.median(v[:,0]) if len(v) else []; Z.append([waste/made,hung/max(hung+old,1),r,(v[top,1].mean()/max(v[~top,1].mean(),.05)) if len(v)>10 else 1,len(v)])
    Z=np.array(Z); print('economy',st,n,'| food that feeds nobody',ci(Z[:,0]),'| deaths from hunger',ci(Z[:,1]),'| rank correlation of food rate and children',ci(Z[:,2]),'| children of better half / worse half %.2f'%Z[:,3].mean(),'lives',int(Z[:,4].mean()),flush=True)
