"""python run_layers.py SEEDS ARMS_OR_GROUPS OUT : one line per run is appended; finished runs are skipped. Seeds are finished one by one."""
import json, sys, time, os
import agents
from arms_layers import *
from principles import fit, pots
z = np.load(HERE + '/instinct.npz'); agents._I = (z['grid'], z['rec'], z['y']); agents.TAG = 'base_'
CF = Cfg(**STAGE['base'])
S_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'settings.json')
SET = json.load(open(S_)) if os.path.exists(S_) else {}


def principles(src, sd):
    """Principles fitted by someone told their form. village: the first 15,000 pots of a watching village. free: the same and 2,000 pots of
    random recipes that cost nobody anything. life: what one person of that village ate in one life."""
    if src[1:].isdigit():                  # v1500: the first 1,500 pots of the same village
        f = f'{HERE}/cache/fit_{sd}_{src}.npz'
        if not os.path.exists(f):
            V, lk = pots('watch', sd, CF, 1300); assert len(V) >= int(src[1:])
            p, _ = fit(V[:int(src[1:])], lk, CF, seed=sd); np.savez(f, B=p.B, B2=p.B2, G=p.G, H=p.H)
        d = np.load(f); ph = Physics(sd, CF)
        for k in ('B', 'B2', 'G', 'H'): setattr(ph, k, d[k].astype('f4'))
        return ph
    f = f'{HERE}/cache/fit_{sd}.npz'
    if not os.path.exists(f):
        V, lk = pots('watch', sd, CF, 3300)
        G_, lg = pots('random', sd, CF, 1200)
        one, l1 = pots('watch', sd, CF, 10000, True)
        d = {}
        for n, R_, looks in (('village', V[:15000], lk), ('free', V[:15000] + G_[:2000], {**lg, **lk}), ('life', one, l1)):
            ph, _ = fit(R_, looks, CF, seed=sd)
            d.update({f'{n}_{k}': getattr(ph, k) for k in ('B', 'B2', 'G', 'H')}); d[f'{n}_pots'] = len(R_)
        os.makedirs(HERE + '/cache', exist_ok=True); np.savez(f, **d)
    d = np.load(f); ph = Physics(sd, CF)
    for k in ('B', 'B2', 'G', 'H'):
        setattr(ph, k, d[f'{src}_{k}'].astype('f4'))
    return ph


def make(name, sd, extra=None):
    if name == 'random': return lambda w, s: Random(w, s)
    if name == 'oracle': return lambda w, s: Oracle(w, s)
    kw = {**(SET if 'head' in ALL[name] else {}), **ALL[name], **(extra or {})}
    if isinstance(kw.get('head'), str): kw['head'] = principles(kw['head'], sd)
    return lambda w, s: Layers(w, s, **kw)


def load(f):
    return {(r['arm'], r['seed']): r for r in map(json.loads, open(f))} if os.path.exists(f) else {}


def one(name, sd, f, D, extra=None, label=None):
    label = label or name
    if (label, sd) in D: return
    m = make(name, sd, extra); t = time.process_time(); r = run(m, sd, c=CF)
    r = dict(arm=label, seed=sd, cpu=round(time.process_time() - t, 1), **{k: r[k] for k in ('food', 'win', 'pop', 'pots', 'pits', 'early', 'kinds', 'ages', 'deaths', 'births')})
    D[label, sd] = r
    with open(f, 'a') as h: h.write(json.dumps(r, default=float) + '\n')
    g = lambda a: D[a, sd]['food']
    if label not in ('random', 'oracle'): print(sd, label, round((g(label) - g('random')) / (g('oracle') - g('random')), 3), r['cpu'], flush=True)


if __name__ == '__main__':
    seeds, f = list(eval(sys.argv[1])), sys.argv[3]; D = load(f)
    names = [a for g in sys.argv[2].split(',') for a in (GROUPS[g] if g in GROUPS else [g])]
    for sd in seeds:
        for n in ['random', 'oracle'] + names: one(n, sd, f, D)
