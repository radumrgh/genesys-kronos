"""python probe_table.py : the two probes of MIND.md on tuning seeds, with 95% t intervals over valleys."""
import json,os
import numpy as np
from scipy.stats import t
H=os.path.dirname(os.path.abspath(__file__))
def ci(x): x=np.asarray(x,float); h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return f'{x.mean():+.3f} [{x.mean()-h:+.3f}, {x.mean()+h:+.3f}]'
S=[json.loads(l) for l in open(H+'/shelf.jsonl')]; print('shelf.jsonl, valleys',[r['seed'] for r in S])
for k in ('dead','by1500','pots_per_dead','rows_per_dead','pits_per_dead','shelf40_pots','shelf100_pots'): print(' ',k,round(np.mean([r[k] for r in S]),1))
for k in list(S[0])[list(S[0]).index('watch'):]: print(f'  {k:14s}',round(np.mean([r[k] for r in S]),3),'over watch',ci([r[k]-r['watch'] for r in S]))
for a,b in (('shelf100','once100'),('shelf100','village'),('diet2','shelf100'),('diet1','diet1_fresh'),('diet2','diet2_fresh')): print(' ',a,'-',b,ci([r[a]-r[b] for r in S]))
D={(r['arm'],r['seed']):r for r in map(json.loads,open(H+'/rank.jsonl'))}; arms=list(dict.fromkeys(a for a,_ in D)); sd=[s for s in range(100,108) if all((a,s) in D for a in arms)]
g=lambda a,s:(D[a,s]['food']-D['random',s]['food'])/(D['oracle',s]['food']-D['random',s]['food']); print('rank.jsonl, valleys',sd)
if len(sd)>1:
    for a in arms[2:]: print(f'  {a:16s}',round(np.mean([g(a,s) for s in sd]),3),'over watch',ci([g(a,s)-g('watch',s) for s in sd]),'cpu',round(np.mean([D[a,s]['cpu'] for s in sd]),1),[round(g(a,s)-g('watch',s),2) for s in sd])
    for a,b in (('rank_shelf','rank'),('rank_shelf_when','rank_shelf'),('rank_shelf_when','watch_shelf')): print(' ',a,'-',b,ci([g(a,s)-g(b,s) for s in sd]))
