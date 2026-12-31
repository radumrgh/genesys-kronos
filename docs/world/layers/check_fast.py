"""Compiled mind against the Python mind on every run the Python mind has finished. python check_fast.py PYTHON_RUNS.jsonl..."""
from fast import *
from go import ci
import re
D = {}
for f in sys.argv[1:]:
    for r in map(json.loads, open(f)): D[r['arm'], r['seed']] = r['food']
G_ = {}
REP = 2
for sd in sorted({s for _, s in D}):
    v = Valley(sd); lo, hi = D['random', sd], D['oracle', sd]
    for a in [a for a, s in D if s == sd and a not in ('random', 'oracle')]:
        m = re.match(r'(.*)_c(.*)_t(.*)', a); kw, k = settings(m[1] if m else a)
        if m: kw = {**kw, 'corr': float(m[2]), 'tr': float(m[3])}
        G_.setdefault(a, []).append(((D[a, sd] - lo) / (hi - lo), (np.mean([v.go(kw, r, k)['food'] for r in range(REP)]) - lo) / (hi - lo)))
print('| Arm | Seeds | Python | Compiled | Difference |\n|---|---|---|---|---|')
for a, z in G_.items():
    z = np.array(z); print(f'| {a} | {len(z)} | {z[:, 0].mean():.3f} | {z[:, 1].mean():.3f} | {ci(z[:, 1] - z[:, 0])} |')
z = np.concatenate([np.array(z) for z in G_.values()]); print(f'| all runs | {len(z)} | {z[:, 0].mean():.3f} | {z[:, 1].mean():.3f} | {ci(z[:, 1] - z[:, 0])}, sd {(z[:, 1] - z[:, 0]).std():.3f} |')
