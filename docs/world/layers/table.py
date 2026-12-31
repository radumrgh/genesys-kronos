"""python table.py results.jsonl : scores and paired gains with 95% t intervals, as markdown."""
import json, sys
import numpy as np
from scipy.stats import t as T_
D = {}
for f in sys.argv[1:]:
    for r in map(json.loads, open(f)): D[r['arm'], r['seed']] = r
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


show('A. One perfect layer added to the watcher', 'watch', 'recall transfer kernel who sight trial trial50 trial25 when legacy princ princ_search'.split())
show('B1. All perfect layers that need no principles; one removed', 'R_all', 'R_transfer R_sight R_trial R_legacy'.split(), -1)
show('B2. The same without perfect trials; one removed', 'R_trial', 'Q_transfer Q_sight Q_legacy'.split(), -1)
show('C. Everything perfect around fitted principles; one removed', 'C_all', 'R_all C_passing C_pit C_search C_judge C_transfer C_sight C_legacy C_trial'.split(), -1)
show('D. Ordinary stack; one layer made perfect', 'O', 'O_principles O_free O_pit O_search O_judge O_recall O_transfer O_sight O_legacy O_trial'.split())
show('E. Ordinary stack; one layer replaced by its simple rival', 'O', 'watch E_passing E_pit E_search E_watching E_memory E_trials'.split(), -1)
show('F1. Ordinary stack with true principles; one replaced', 'O_principles', 'watch O T_pit T_search T_watching T_memory'.split(), -1)
show('F2. Quality of the principles, against the watcher', 'watch', 'O_principles F15 F30 F60 O E_passing'.split())
show('F3. Perfect self-doubt, 30% wrong', 'F30', ['F30_judge'])
show('F4. Perfect self-doubt, 60% wrong', 'F60', ['F60_judge'])
print('\nCPU seconds per run:', {a: round(np.mean([D[a, s]['cpu'] for s in seeds if (a, s) in D])) for a in dict.fromkeys(a for a, _ in D)})
