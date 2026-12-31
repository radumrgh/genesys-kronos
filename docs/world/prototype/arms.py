"""Every arm of every stage. Settings of the v3 arms are those frozen for v3; nothing was retuned for a stage unless noted."""
from agents import *; from sharednet import SharedNet; from rivals_attack import Imitator,Net2; from told_physics import ToldPhysics
W=dict(pwatch=.1,ywatch=.5); ST=dict(pooled=True,e0=0,eps=.08,epit=.4); SN=dict(eps=.04,epit=.3)
ARMS=dict(random=(Random,{}),oracle=(Oracle,{}),rule=(Rule,{}),alone=(Learner,{}),watch=(Learner,W),
 watch_agree=(Learner,dict(W,trust='agree')),watch_told=(Learner,dict(W,trust='told',sees_all=True)),
 hermits=(Learner,dict(W,hermits=8)),
 tablets=(Learner,dict(pread=.05,pwrite=.1,yread=.5)),both=(Learner,dict(pwatch=.1,ywatch=.4,pread=.03,yread=.15,pwrite=.03)),
 imitator=(Imitator,dict(eps=.2,sh=.8)),copy_rich=(CopyRich,{}),
 table=(Learner,ST),table_told=(Learner,dict(ST,trust='told',sees_all=True)),
 net=(SharedNet,SN),net_told=(SharedNet,dict(SN,trust='told',sees_all=True)),net2=(Net2,SN),net2_told=(Net2,dict(SN,trust='told',sees_all=True)),
 told_prior=(ToldPhysics,dict(pits_learned=False)),told_pooled=(ToldPhysics,{}))
STAGE=dict(v3={},lean15=dict(fixed_pits=True,spoil=.005,burn=.015),lean20=dict(fixed_pits=True,spoil=.005,burn=.02),store=dict(fixed_pits=True,spoil=.005),base=dict(fixed_pits=True),far=dict(fixed_pits=True,side=40.),kin=dict(fixed_pits=True,kinds=2),farkin=dict(fixed_pits=True,side=40.,kinds=2))
