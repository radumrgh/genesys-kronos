"""The arms. Groups: A one perfect layer added to the watcher; B perfect layers without principles, one removed at a time;
C the full stack of perfect layers around principles fitted from the village's pots, one removed at a time;
D an ordinary stack, one layer made perfect; E the same, one layer replaced by its simple rival; F the same, principles of graded quality."""
from mind import *

A = dict(
    watch={}, recall=dict(recall=True), transfer=dict(transfer=True), kernel=dict(kernel=True),
    who=dict(who=True), sight=dict(sight=True), trial=dict(trial=1.), trial50=dict(trial=.5), trial25=dict(trial=.25), when=dict(when=True),
    legacy=dict(legacy=True), princ=dict(head=0., pit='look', search='var'), princ_search=dict(head=0., pit='look', search='all'))

R = dict(transfer=True, sight=True, trial=1., legacy=True)


def but(d, **k):
    return {**d, **k}


B = dict(R_all=R, R_transfer=but(R, transfer=False, recall=True), R_sight=but(R, sight=False), R_trial=but(R, trial=0.), R_legacy=but(R, legacy=False),
         Q_transfer=but(R, trial=0., transfer=False, recall=True), Q_sight=but(R, trial=0., sight=False), Q_legacy=but(R, trial=0., legacy=False))

FULL = dict(R, head='village', pit='true', search='all', judge=True, tr=1.)      # tr=1: perfect trials keep the watcher's rate
C = dict(C_all=FULL, C_principles=R, C_passing=but(FULL, head='life'), C_pit=but(FULL, pit='own'), C_search=but(FULL, search='var'), C_judge=but(FULL, judge=False),
         C_transfer=but(FULL, transfer=False), C_sight=but(FULL, sight=False), C_legacy=but(FULL, legacy=False), C_trial={k: v for k, v in FULL.items() if k not in ('trial', 'tr')})
del C['C_principles']                      # the same arm as R_all

ORD = dict(head='village', pit='own', search='book')       # trust (corr) and trial rate (tr) are set in settings.json on tuning seeds
D = dict(O=ORD, O_principles=but(ORD, head=0.), O_free=but(ORD, head='free'), O_pit=but(ORD, pit='true'), O_search=but(ORD, search='all'), O_judge=but(ORD, judge=True),
         O_recall=but(ORD, recall=True), O_transfer=but(ORD, transfer=True), O_sight=but(ORD, sight=True), O_legacy=but(ORD, legacy=True), O_trial=but(ORD, trial=1., tr=1.))

NOWATCH = dict(pwatch=0., ywatch=0.)
E = dict(E_passing=but(ORD, head='life'), E_pit=but(ORD, pit='look'), E_search=but(ORD, search='var'), E_watching=but(ORD, **NOWATCH), E_memory=but(ORD, corr=1e9), E_trials=but(ORD, tr=.33))

TRUE = but(ORD, head=0.)
F = dict(F15=but(ORD, head=.15), F30=but(ORD, head=.3), F60=but(ORD, head=.6), F30_judge=but(ORD, head=.3, judge=True), F60_judge=but(ORD, head=.6, judge=True),
         T_pit=but(TRUE, pit='look'), T_search=but(TRUE, search='var'), T_watching=but(TRUE, **NOWATCH), T_memory=but(TRUE, corr=1e9))

GROUPS = dict(A=A, B=B, C=C, D=D, E=E, F=F)
ALL = {k: v for g in GROUPS.values() for k, v in g.items()}
