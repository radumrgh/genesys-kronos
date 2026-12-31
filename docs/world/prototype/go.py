"""python go.py STAGE SEEDS ARMS [out] [T] [burn] : appends one line per run; finished runs are skipped; prints a paired summary."""
import sys,time,json,os,agents
from arms import *
from scipy.stats import t as T_
def ci(x): x=np.asarray(x,float); h=T_.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5 if len(x)>1 else np.nan; return f'{x.mean():.3f} [{x.mean()-h:.3f}, {x.mean()+h:.3f}]'
def load(f): return {(r['stage'],r['arm'],r['seed']):r for r in map(json.loads,open(f))} if os.path.exists(f) else {}
if __name__=='__main__':
    st,seeds,names=sys.argv[1],list(eval(sys.argv[2])),sys.argv[3].split(','); f=sys.argv[4] if len(sys.argv)>4 else 'tuning.jsonl'; T=int(sys.argv[5]) if len(sys.argv)>5 else 10000; burn=int(sys.argv[6]) if len(sys.argv)>6 else 4000
    over=STAGE[st] if st in STAGE else eval(f'dict({st})'); c=Cfg(**over); tag='' if st=='v3' else ''.join(ch for ch in st if ch.isalnum() or ch in '._')+'_'
    agents.TAG=tag; z=np.load(HERE+('/instinct_kin.npz' if c.kinds>1 and os.path.exists(HERE+'/instinct_kin.npz') else '/instinct.npz')); agents._I=(z['grid'],z['rec'],z['y']); D=load(f); names=['random','oracle']+[n for n in names if n not in('random','oracle')]
    for n in names:
        t=time.process_time(); k=0
        for sd in seeds:
            if (st,n,sd) in D: continue
            cls,kw=ARMS[n]; t1=time.process_time(); r=run(lambda w,s:cls(w,s,**dict(kw)),sd,c=c,T=T,burn=burn); r.update(stage=st,arm=n,seed=sd,cpu=time.process_time()-t1); D[st,n,sd]=r; k+=1; open(f,'a').write(json.dumps(r,default=float)+'\n')
        if n!='random' and 'oracle' in names and (st,'oracle',seeds[-1]) in D:
            g=lambda a:np.array([D[st,a,s]['food'] for s in seeds]); v=(g(n)-g('random'))/(g('oracle')-g('random')); print(f'{st} {n:12s} {ci(v)} pop {np.mean([D[st,n,s]["pop"] for s in seeds]):.0f} {np.round(v,2)} {(time.process_time()-t)/max(k,1):.0f}s',flush=True)
