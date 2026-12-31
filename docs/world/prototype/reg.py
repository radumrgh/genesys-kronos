import json,agents
from arms import *
b=json.load(open('../attack/cr/out_tuning2.json'))
for n in ('oracle','watch'):
    cls,kw=ARMS[n]; r=run(lambda w,s:cls(w,s,**dict(kw)),101,c=Cfg()); print(n,'identical to v3:',r['food']==b[n][1]['food'])
# the specified stage reproduces its recorded runs in a new process
from go import load
D=load('final.jsonl'); import sys; z=np.load(HERE+'/instinct.npz'); agents._I=(z['grid'],z['rec'],z['y']); agents.TAG='base_'
for n in ('random','oracle','rule','alone','watch','tablets','both','imitator','copy_rich','net'):
    cls,kw=ARMS[n]; r=run(lambda w,s:cls(w,s,**dict(kw)),6000,c=Cfg(**STAGE['base'])); print('base',n,'identical to final.jsonl:',r['food']==D['base',n,6000]['food'])
