"""Opening score: how well a village cooks at a pit it has never seen. For pits opened after tick 2000 that gave at least 1200 pots: mean food per
tick of work over the first 100 pots and over pots 1001-1200, as a share of what the oracle's recipe gives there."""
import sys,json
from arms import *; import agents
from go import ci
f='opening.jsonl'; seeds=eval(sys.argv[1]); c=Cfg(**STAGE['base']); agents.TAG='base_'; z=np.load(HERE+'/instinct.npz'); agents._I=(z['grid'],z['rec'],z['y']); R={}
for n in sys.argv[2].split(','):
    for sd in seeds:
        w=Craft(sd,c); cls,kw=ARMS[n]; a=cls(w,sd,**dict(kw)); o=Oracle(w,sd); P={}; first=set()
        for t in range(10000):
            k,g,m=a.act(); nw,b=w.step(k,g,m); a.after(nw,b)
            if t==2000: first=set(range(w.npit))
            for e in nw:
                if e[1]=='ate' and e[4] not in first: P.setdefault(int(e[4]),[]).append(e[6]/(6+nstep(e[5])))
        z=[(np.mean(v[:100])/o.get(0,p)[-1],np.mean(v[1000:1200])/o.get(0,p)[-1]) for p,v in P.items() if len(v)>=1200 and t>2000]
        if z: R.setdefault(n,{})[sd]=np.mean(z,0).tolist()+[len(z)]; open(f,'a').write(json.dumps(dict(arm=n,seed=sd,first=R[n][sd][0],later=R[n][sd][1],pits=len(z)))+'\n')
    v=np.array(list(R[n].values())); print('opening',n,len(v),'seeds; first 100 pots',ci(v[:,0]),'pots 1001-1200',ci(v[:,1]),'gain',ci(v[:,1]-v[:,0]),flush=True)
