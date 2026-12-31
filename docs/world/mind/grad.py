# ruff: noqa: F403, F405
"""The gradient of the told fitter by hand in numpy, checked against torch and timed."""
import time,numpy as np,torch
from agents import *
torch.set_num_threads(1)
def unitg(G): return G/np.linalg.norm(G,axis=1,keepdims=True)
def loss_grad(p,X,pi,rec,y,w,beta=4.,width2=3.24):
    B,B2,G0_,H=p; nr=np.linalg.norm(G0_,axis=1,keepdims=True); G=G0_/nr; x=X[pi]; T=[]
    for j in range(L):
        a=rec[:,j]; on=a>=0; k=np.where(on,a,0)//D; d=np.where(on,DOSE[np.where(on,a,0)%D],0).astype('f4')
        s=1/(1+np.exp(-beta*((G[k]*x).sum(1)-H[k]))); b1,b2=B[k],B2[k]; T.append((k,d,s,x,b1-b2)); x=x+(d[:,None])*(b2+s[:,None]*(b1-b2))
    q=1+(x*x).sum(1)/width2; f=np.sqrt(.03+q**-2.); e=f-y; n=len(y)
    g=((w*2*e/n)*.5/f*(-2)*q**-3.*2/width2)[:,None]*x
    gB,gB2,gG,gH=[np.zeros_like(z) for z in (B,B2,G,H)]
    for k,d,s,x0,db in reversed(T):
        gd=g*d[:,None]; I=np.eye(K,dtype='f4')[k]; gB+=I.T@(gd*s[:,None]); gB2+=I.T@(gd*(1-s)[:,None])
        c=(gd*db).sum(1)*beta*s*(1-s); gG+=I.T@(c[:,None]*x0); gH-=I.T@c; g=g+c[:,None]*G[k]
    gG=(gG-(gG*G).sum(1,keepdims=True)*G)/nr; gX=np.zeros_like(X); np.add.at(gX,pi,g)
    return float((w*e*e).mean()),[gB,gB2,gG,gH],gX
if __name__=='__main__':
    g=np.random.default_rng(0); n=300; rec=np.array([tidy(g.integers(0,NA,g.integers(0,6))) for _ in range(n)]); pi=g.integers(0,20,n); X=g.normal(size=(20,4)).astype('f4'); y=g.random(n).astype('f4'); w=np.ones(n,'f4')
    p=[np.asarray(z,'f4').copy() for z in (B0,B1,G0*1.3,H0)]; l,gp,gX=loss_grad(p,X,pi,rec,y,w)
    tp=[torch.tensor(z,requires_grad=True) for z in p]; tX=torch.tensor(X,requires_grad=True); B,B2,G,H=tp; G=G/G.norm(dim=1,keepdim=True); x=tX[torch.tensor(pi)]; r=torch.tensor(rec); do=torch.tensor(DOSE)
    for j in range(L): a=r[:,j]; k=a.clamp(min=0)//D; s=torch.sigmoid(4*((G[k]*x).sum(1)-H[k]))[:,None]; x=x+((a>=0)*do[a.clamp(min=0)%D])[:,None]*(s*B[k]+(1-s)*B2[k])
    q=(((.03+(1+(x*x).sum(1)/3.24)**-2.).sqrt()-torch.tensor(y))**2).mean(); q.backward()
    print('loss',l,float(q),'largest error in gradient',max(np.abs(a-b.grad.numpy()).max() for a,b in zip(gp+[gX],tp+[tX])))
    a=time.process_time()
    for _ in range(300): loss_grad(p,X,pi,rec,y,w)
    print('ms per step, batch 300',(time.process_time()-a)/300*1e3)
