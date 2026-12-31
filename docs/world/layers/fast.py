"""The compiled world and mind (fast.c). Valley facts are drawn by the prototype itself, so a seed is the same valley in both.
python fast.py check          compare with the recorded prototype runs (final.jsonl, seeds 6000-6023)
python fast.py run SEEDS ARMS_OR_GROUPS OUT [REPEATS]"""
import ctypes as ct, hashlib, json, os, subprocess, sys, time
import numpy as np
from run_layers import *

NP = 120
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fast.c')
LIB = f"{HERE}/fast_{hashlib.sha1(open(src, 'rb').read()).hexdigest()[:10]}.so"      # one library per source
if not os.path.exists(LIB):
    subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC', '-o', LIB, src, '-lm'])
lib = ct.CDLL(LIB)
INTS = 'T burn controller recall transfer kernel who sight when legacy head pit search judge'.split()
DBL = 'trial tr corr pwatch ywatch'.split()


class Conf(ct.Structure):
    _fields_ = [(n, ct.c_int) for n in INTS] + [(n, ct.c_double) for n in DBL]


class Out(ct.Structure):
    _fields_ = [('food', ct.c_double), ('early', ct.c_double), ('pop', ct.c_double), ('win', ct.c_double * 3), ('cpu', ct.c_double), ('pots', ct.c_int), ('npit', ct.c_int),
                ('births', ct.c_int), ('deaths', ct.c_int), ('kinds', ct.c_double * 4), ('trials', ct.c_double), ('better', ct.c_double)]


ptr = lambda a: a.ctypes.data_as(ct.c_void_p)
flat = lambda ph: np.concatenate([np.asarray(getattr(ph, k), 'f4').ravel() for k in ('B', 'B2', 'G', 'H')])
ZB = np.ascontiguousarray(CF.batch * np.random.default_rng(0).normal(size=(24, DIM)).astype('f4'), 'f4')


def best(ph, x, top, draws, k):
    v, c = np.zeros(k, 'f4'), np.zeros(k, 'i4')
    n = lib.best(ptr(flat(ph)), ptr(np.asarray(x, 'f4')), top, draws, ptr(ZB), ptr(v), ptr(c), k)
    return v[:n], c[:n]


class Valley:
    def __init__(s, sd):
        s.sd, s.ph = sd, Physics(sd, CF)
        P = [s.ph.pit(n) for n in range(NP)]
        s.x, s.look = np.array([p[0] for p in P], 'f4'), np.array([p[1] for p in P], 'f4')
        s.stock, s.worn, s.flood = np.zeros(NP), np.zeros(NP), np.zeros(NP, 'i4')
        for n in range(NP):                                  # the same draws, in the same order, as Craft._open
            q = np.random.default_rng([sd, 7, n])
            s.stock[n] = CF.stock * q.uniform(.5, 1.5); s.flood[n] = min(q.geometric(CF.flood), 10**8); s.worn[n] = q.random()
        I_ = [inst3(l) for l in s.look]
        s.ic, s.iy = np.array([i[2] for i in I_], 'i4'), np.array([i[1] for i in I_], float)
        O = [best(s.ph, x, 40, 24, 1) for x in s.x]
        s.oc, s.ov = np.array([o[1][0] for o in O], 'i4'), np.array([o[0][0] for o in O], float)
        s.books = {}

    def book(s, ph, key):
        if key not in s.books:
            B = [c for x in PRIOR * CF.raw + CF.spread * np.random.default_rng([s.sd, 72]).normal(size=(60, DIM)) for c in best(ph, x, 20, 8, 3)[1]]
            s.books[key] = np.array(list(dict.fromkeys(int(c) for c in B)), 'i4')
        return s.books[key]

    def go(s, kw, rep=0, controller=3, T=10000, burn=4000):
        kw = dict(kw); h = kw.pop('head', None); ph, bk = s.ph, np.zeros(1, 'i4')
        c = Conf(T=T, burn=burn, controller=controller, pwatch=.1, ywatch=.5, tr=1., corr=3., pit=1, search=1, head=int(h is not None))
        for k, v in kw.items():
            setattr(c, k, {'look': 0, 'own': 1, 'true': 2}[v] if k == 'pit' else {'var': 0, 'book': 1, 'all': 2}[v] if k == 'search' else type(getattr(c, k))(v))
        if h is not None:
            ph = principles(h, s.sd) if isinstance(h, str) else bent(s.ph, h, s.sd, CF); bk = s.book(ph, h)
        a = flat(s.ph); b = a if ph is s.ph else flat(ph); o = Out(); t = time.process_time()
        lib.sim(ct.byref(c), ct.c_uint64(s.sd * 1000 + rep), ptr(a), ptr(b), len(bk), ptr(bk), ptr(s.x), ptr(s.look), ptr(s.stock), ptr(s.worn), ptr(s.flood), ptr(s.ic), ptr(s.iy), ptr(s.oc), ptr(s.ov), ptr(ZB), ct.byref(o))
        assert o.npit < NP
        return dict(food=o.food, early=o.early, pop=o.pop, win=list(o.win), pots=o.pots, pits=o.npit, births=o.births, deaths=o.deaths, kinds=list(o.kinds), trials=o.trials, better=o.better, cpu=round(time.process_time() - t, 2))


OTHER = dict(random=({}, 0), oracle=({}, 1), rule=({}, 2), alone=(dict(pwatch=0., ywatch=0.), 3))


def settings(n):
    return OTHER[n] if n in OTHER else ({**(SET if 'head' in ALL[n] else {}), **ALL[n]}, 3)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        R_ = {(r['arm'], r['seed']): r for r in map(json.loads, open(HERE + '/final.jsonl')) if r['stage'] == 'base'}
        names = {'random': None, 'oracle': None, 'rule': None, 'alone': None, 'watch': None}
        F_ = {n: [] for n in names}
        for sd in range(6000, 6024):
            v = Valley(sd)
            for n in names:
                kw, k = settings(n); F_[n].append(np.mean([v.go(kw, r, k)['food'] for r in range(2)]))
        P_ = {n: np.array([R_[n, sd]['food'] for sd in range(6000, 6024)]) for n in names}
        F_ = {n: np.array(x) for n, x in F_.items()}
        nrm = lambda D_, n: (D_[n] - D_['random']) / (D_['oracle'] - D_['random'])
        from go import ci
        for n in names: print(f'{n:8s} food prototype {P_[n].mean():.4f} compiled {F_[n].mean():.4f} | score prototype {nrm(P_, n).mean():.3f} compiled {nrm(F_, n).mean():.3f} | difference {ci(nrm(F_, n) - nrm(P_, n))} | correlation {np.corrcoef(P_[n], F_[n])[0, 1]:.3f}')
    else:
        seeds, f, reps = list(eval(sys.argv[2])), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 1
        names = [a for g in sys.argv[3].split(',') for a in (GROUPS[g] if g in GROUPS else [g])]
        done = {(r['arm'], r['seed'], r['rep']) for r in map(json.loads, open(f))} if os.path.exists(f) else set()
        for sd in seeds:
            v = Valley(sd)
            for n in ['random', 'oracle'] + names:
                kw, k = settings(n)
                for r in range(reps):
                    if (n, sd, r) not in done:
                        o = v.go(kw, r, k); done.add((n, sd, r))
                        with open(f, 'a') as h: h.write(json.dumps(dict(arm=n, seed=sd, rep=r, **o), default=float) + '\n')
            print(sd, flush=True)
