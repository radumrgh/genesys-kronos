"""python table.py results.jsonl : scores and paired gains with 95% t intervals, as markdown."""
import json, sys
import numpy as np
from scipy.stats import t as T_
D, raw = {}, {}
for f in sys.argv[1:]:
    for r in map(json.loads, open(f)): raw.setdefault((r['arm'], r['seed']), {})[r.get('rep', 0)] = r
for k, v in raw.items():                    # runs of one valley are averaged first; the valley is the unit
    D[k] = {n: float(np.mean([r[n] for r in v.values()])) for n in ('food', 'cpu', 'pop', 'trials', 'better')}
seeds = sorted({s for a, s in D})


def sc(a, s):
    g = lambda n: D[n, s]['food']
    return (g(a) - g('random')) / (g('oracle') - g('random'))


def ci(x):
    x = np.asarray(x, float)
    h = T_.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x)**.5 if len(x) > 1 else np.nan
    return f'{x.mean():+.3f} [{x.mean() - h:+.3f}, {x.mean() + h:+.3f}]', x.mean(), x.mean() - h, x.mean() + h


def show(title, base, arms, sign=1):
    print(f'\n**{title}**\n\n| Arm | Seeds | Score | {"Gain over" if sign > 0 else "Lost against"} {base} | Better in |\n|---|---|---|---|---|')
    S = [s for s in seeds if (base, s) in D]
    if S: print(f'| {base} | {len(S)} | {ci([sc(base, s) for s in S])[0]} | | |')
    for a in arms:
        S = [s for s in seeds if (a, s) in D and (base, s) in D]
        if len(S) < 2: continue
        d = [sign * (sc(a, s) - sc(base, s)) for s in S]
        print(f'| {a} | {len(S)} | {np.mean([sc(a, s) for s in S]):.3f} | {ci(d)[0]} | {sum(x > 0 for x in d)}/{len(S)} |')


show('A. One perfect layer added to the watcher', 'watch', 'recall transfer kernel who sight trial trial50 trial25 when trial_when legacy legacy_cap princ princ_search'.split())
show('B. Best stack of perfect layers without principles; one removed', 'R2_all', 'watch R2_transfer R2_sight R_trial R2_legacy R2_watching'.split(), -1)
show('B, the same stack but nobody watches; one removed', 'R2_watching', 'R3_transfer R3_trial R3_legacy'.split(), -1)
show('B without any perfect trials; one removed', 'R_trial', 'Q_transfer Q_sight Q_legacy'.split(), -1)
show('B as first planned; one removed', 'R_all', 'R_transfer R_sight R_trial R_legacy'.split(), -1)
show('C. Best stack of perfect layers around fitted principles; one removed', 'C2_all', 'R2_all C2_passing C2_pit C2_search C2_judge C2_transfer C2_sight C2_legacy C_trial C2_watching'.split(), -1)
show('C as first planned; one removed', 'C_all', 'R_all C_passing C_pit C_search C_judge C_transfer C_sight C_legacy C_trial'.split(), -1)
show('D. Ordinary stack; one layer made perfect', 'O', 'O_principles O_free O_pit O_search O_judge O_recall O_transfer O_sight O_legacy O_legacy_cap O_legacy_pits O_trial O_trial_when'.split())
show('E. Ordinary stack; one layer replaced by its simple rival', 'O', 'watch E_passing E_pit E_search E_watching E_memory E_trials'.split(), -1)
show('F1. Ordinary stack with true principles; one replaced', 'O_principles', 'watch O T_pit T_search T_watching T_memory'.split(), -1)
show('F2. Quality of the principles, against the watcher', 'watch', 'O_principles F15 F30 F60 O E_passing'.split())
show('F3. Perfect self-doubt, 30% wrong', 'F30', ['F30_judge'])
show('F4. Perfect self-doubt, 60% wrong', 'F60', ['F60_judge'])
show('H. How many pots the principles rest on, against the watcher', 'watch', 'E_passing P_life_judge P500 P1500 P5000 O'.split())
show('X. Principles and pit sense together, against the watcher', 'watch', 'X_life_look E_passing X_life_pit E_pit O O_pit T_pit O_principles X_true_pit'.split())
print('\nShare of trials better than the present best:', {a: round(np.mean([D[a, s]['better'] / max(D[a, s]['trials'], 1) for s in seeds if (a, s) in D]), 3) for a in ('watch', 'trial25', 'trial50', 'trial', 'E_trials') if any((a, s) in D for s in seeds)})
print('\nCPU seconds per run:', {a: round(np.mean([D[a, s]['cpu'] for s in seeds if (a, s) in D]), 1) for a in dict.fromkeys(a for a, _ in D)})
sd = [np.std([r['food'] for r in v.values()], ddof=1) / (D['oracle', k[1]]['food'] - D['random', k[1]]['food']) for k, v in raw.items() if len(v) > 1 and k[0] not in ('random', 'oracle')]
print('\nTwo runs of the same arm in the same valley differ by a standard deviation of', round(float(np.sqrt(np.mean(np.square(sd)))), 3))
