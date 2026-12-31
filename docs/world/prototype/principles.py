"""How many pots teach the principles? A fitter that is TOLD the form of the hidden process (not its numbers) is given n pots, then its
fitted physics is used by villagers who never learn about single pits (told_prior). Compare with the true physics.
Sources: life = the first pots of one isolated person; village = everything a watching village ate, in order; random = pots of random recipes."""
import sys,json,torch
from arms import *; from go import ci,load
torch.set_num_threads(1)
def fit(R,looks,c,steps=700,starts=4,seed=0):
    torch.manual_seed(seed); t=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32); p0=[t(B0),t(B1),t(G0),t(H0)]; sd=[c.phys*.7]*3+[c.phys*.5]
    pits=sorted({r[0] for r in R}); ix={p:j for j,p in enumerate(pits)}; m0=c.raw*np.array([1.3,-1.1,.9,-.8]); pri=t([[*((looks[p]*c.spread**2+m0[:2]*c.see**2)/(c.spread**2+c.see**2)),*m0[2:]] for p in pits]); psd=t([.24,.24,c.spread,c.spread])
    pi=torch.tensor([ix[r[0]] for r in R]); rec=torch.tensor(np.array([r[1] for r in R])); y=t([r[2] for r in R]).clamp(min=1e-3).sqrt(); dose=torch.tensor(DOSE)
    u,inv,cnt=torch.unique(torch.cat([pi[:,None],rec],1),dim=0,return_inverse=True,return_counts=True); my=torch.zeros(len(u)).index_add_(0,inv,y)/cnt; upi=u[:,0]; urec=u[:,1:]; best=None; w=cnt.float().sqrt(); var=.12**2/cnt+.05**2
    for st in range(starts):
        p=[(a+(b*torch.randn_like(a)*.6 if st else 0)).requires_grad_() for a,b in zip(p0,sd)]; X=pri.clone().requires_grad_(); opt=torch.optim.Adam(p+[X],lr=.05); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.003)
        def loss(q):
            x=X[upi[q]]; B,B2,G,H=p; G=G/G.norm(dim=1,keepdim=True)
            for j in range(L): a=urec[q,j]; k=a.clamp(min=0)//D; g=torch.sigmoid(c.beta*((G[k]*x).sum(1)-H[k]))[:,None]; x=x+((a>=0)*dose[a.clamp(min=0)%D])[:,None]*(g*B[k]+(1-g)*B2[k])
            pr=(c.base+(1+(x*x).sum(1)/c.width**2)**-2.).sqrt(); return ((pr-my[q])**2/(2*var[q])).mean()*len(u)+sum((((a-b_)/d)**2).sum() for a,b_,d in zip(p,p0,sd))/2+(((X-pri)/psd)**2).sum()/2
        for it in range(steps): q=torch.randint(len(u),(min(600,len(u)),)); l=loss(q)/len(u); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        with torch.no_grad(): e=float(loss(torch.arange(len(u))))
        if best is None or e<best[0]: best=(e,[a.detach().numpy().copy() for a in p])
    ph=Physics(0,c); ph.B,ph.B2,ph.G,ph.H=best[1]; ph.G/=np.linalg.norm(ph.G,axis=1,keepdims=True); return ph,len(u)
def pots(arm,seed,c,T,one=False):
    w=Craft(seed,c); cls,kw=ARMS[arm]; a=cls(w,seed,**dict(kw)); out=[]; looks={}; who=None
    for t in range(T):
        for q,p in enumerate(w.pit_id): looks[int(p)]=w.look[q].copy()
        k,g,n=a.act(); nw,b=w.step(k,g,n); a.after(nw,b)
        if one and who is None and b and t>200: who=b[0][0]; out=[]
        if one and who is not None and any(z[0]==who for z in b) and len(out)>5:
            if len(out)>=100: break
            out=[]
        out+=[(int(e[4]),e[5].copy(),float(e[6])) for e in nw if e[1]=='ate' and (not one or e[0]==who)]
    return out,looks
if __name__=='__main__':
    f=sys.argv[2]; done=load(f); c=Cfg(**STAGE['base']); seeds=list(eval(sys.argv[1]))
    for sd in seeds:
        L_={}
        for src,arm,n in (('life','alone',150),('village','watch',1500),('village','watch',15000),('random','random',1500),('random','random',15000)):
            if ('base',f'{src}{n}',sd) in done: continue
            if src not in L_: L_[src]=pots(arm,sd,c,10000 if src=='life' else 3300,src=='life')
            R=L_[src][0][:n]; ph,u=fit(R,L_[src][1],c,seed=sd); r=run(lambda w,s:ToldPhysics(w,s,pits_learned=False,ph=ph),sd,c=c); r.update(stage='base',arm=f'{src}{n}',seed=sd,npots=len(R),distinct=u); open(f,'a').write(json.dumps(r,default=float)+'\n'); print(sd,src,n,len(R),u,round(r['food'],4),flush=True)
