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

# G: added after seed 14000 was seen. The perfect trial of A-D is the best of 20 variations but is cooked even when it is worse than what the person
# already does. Here it is cooked only when it is truly better, so the stacks R2 and C2 are the best stacks of perfect layers.
# Inherited recipes count for at most ten pots each (legacy=2), because uncapped they outvote better knowledge.
R2, C2 = but(R, when=True, legacy=2), but(FULL, when=True, legacy=2)
G = dict(trial_when=dict(trial=1., when=True), R2_all=R2, R2_transfer=but(R2, transfer=False, recall=True), R2_sight=but(R2, sight=False), R2_legacy=but(R2, legacy=False), R2_watching=but(R2, **NOWATCH),
         R3_transfer=but(R2, transfer=False, recall=True, **NOWATCH), R3_trial=but(R2, trial=0., when=False, **NOWATCH), R3_legacy=but(R2, legacy=False, **NOWATCH),
         C2_all=C2, C2_passing=but(C2, head='life'), C2_pit=but(C2, pit='own'), C2_search=but(C2, search='var'), C2_judge=but(C2, judge=False), C2_transfer=but(C2, transfer=False),
         C2_sight=but(C2, sight=False), C2_legacy=but(C2, legacy=False), C2_watching=but(C2, **NOWATCH), O_trial_when=but(ORD, trial=1., when=True, tr=1.),
         legacy_cap=dict(legacy=2), O_legacy_cap=but(ORD, legacy=2), O_legacy_pits=but(ORD, legacy=3),
         X_true_pit=but(TRUE, pit='true'), X_life_pit=but(ORD, head='life', pit='true'), X_life_look=but(ORD, head='life', pit='look'))

# H: added after A-F were complete. How many village pots must the principles rest on? And can perfect self-doubt save principles drawn from one life?
H = dict(P500=but(ORD, head='v500'), P1500=but(ORD, head='v1500'), P5000=but(ORD, head='v5000'), P_life_judge=but(ORD, head='life', judge=True))

GROUPS = dict(A=A, B=B, C=C, D=D, E=E, F=F, G=G, H=H)
ALL = {k: v for g in GROUPS.values() for k, v in g.items()}
