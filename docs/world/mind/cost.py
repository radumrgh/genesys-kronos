# ruff: noqa: F403, F405
"""CPU of the parts of a private mind: one decision, one pot of news, one fit at birth. process_time, one thread."""
import time,numpy as np,torch
from agents import *
torch.set_num_threads(1)
c=Cfg(fixed_pits=True); ph=Physics(100,c); g=np.random.default_rng(0)
def t(f,n):
    f(); a=time.process_time()
    for _ in range(n): f()
    return (time.process_time()-a)/n*1e3
rec=lambda n:np.array([tidy(g.integers(0,NA,g.integers(2,6))) for _ in range(n)])
for M in (100,200):
    x=g.normal(size=(M,DIM)).astype('f4')
    for n in (1,16,22,52):
        R=rec(n); print('cook',M,'roots x',n,'recipes: ms',round(t(lambda:ph.cook(np.repeat(x[:,None],n,1),np.repeat(R[None],M,0)),100),3))
b=rec(1)[0]; print('16 variations ms',round(t(lambda:[mutate(b,g) for _ in range(16)],200),3))
P=np.eye(NF); w=np.zeros(NF)
def rank():
    C=[mutate(b,g) for _ in range(20)]; F=phi(np.array(C),[.1,.2]); return F@(P@w),((F@P)*F).sum(1)
print('ranker, 20 variations ms',round(t(rank,200),3)); f=phi(b,[.1,.2])[0]
print('ranker, one pot ms',round(t(lambda:np.outer(P@f,P@f),500),3))
X=np.random.normal(size=(12000,NF)); R=rec(12000)
print('ranker from 12000 rows ms: features',round(t(lambda:phi(R,[.1,.2]),5),1),'solve',round(t(lambda:np.linalg.inv(X.T@X+np.eye(NF)),5),1))
# one Adam step of the told fitter: batch pots, 20 pits
p0=[torch.tensor(np.asarray(a),dtype=torch.float32) for a in (B0,B1,G0,H0)]; dose=torch.tensor(DOSE)
for bs in (300,600):
    p=[a.clone().requires_grad_() for a in p0]; Xp=torch.randn(20,4,requires_grad=True); o=torch.optim.Adam(p+[Xp],lr=.02); rr=torch.tensor(rec(6000)); pi=torch.randint(20,(6000,)); y=torch.rand(6000)
    def step():
        q=torch.randint(6000,(bs,)); x=Xp[pi[q]]; B,B2,G,H=p; G=G/G.norm(dim=1,keepdim=True)
        for j in range(L): a=rr[q,j]; k=a.clamp(min=0)//D; s=torch.sigmoid(4*((G[k]*x).sum(1)-H[k]))[:,None]; x=x+((a>=0)*dose[a.clamp(min=0)%D])[:,None]*(s*B[k]+(1-s)*B2[k])
        l=(((.03+(1+(x*x).sum(1)/3.24)**-2.).sqrt()-y[q])**2).mean(); o.zero_grad(); l.backward(); o.step()
    print('fit step, batch',bs,'ms',round(t(step,100),2))
