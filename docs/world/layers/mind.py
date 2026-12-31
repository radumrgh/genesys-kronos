"""One mind with a switch for every proposed layer. With all switches off it is the frozen watcher, bit for bit (check.py).

A layer can be off (its simple rival does the job), ordinary (something a person could really do) or PERFECT (it is handed the
truth). A perfect layer is an upper limit, not a result: it reads things no person in the valley can see.

Runs from a copy of docs/world/prototype, with this folder on the path (see README in docs/world/layers.md).
"""
import copy
import numpy as np
from arms import *          # the prototype: world, learners, settings

T0 = 6                      # ticks for digging and eating; each treatment adds one
PRIOR = np.array([1.3, -1.1, .9, -.8])
BOOKS = {}


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def bent(ph, f, seed, c):
    """Principles with an error: f=0 is the truth, f=1 knows only what is common to all valleys."""
    if f == 0:
        return ph
    q, o, a = Physics(990000 + seed, c), Physics(seed, c), np.sqrt(1 - f * f)
    for n, base in (('B', B0), ('B2', B1), ('G', G0), ('H', H0)):
        setattr(o, n, (base + a * (getattr(ph, n) - base) + f * (getattr(q, n) - base)).astype('f4'))
    o.G = unit(o.G).astype('f4')
    return o


class Slot:
    """What is worked out about one open pit. Columns are recipes, by village-wide number, filled only when needed."""
    def __init__(s, pit):
        s.pit = pit
        s.true = np.full(256, np.nan)      # true mean food
        s.F = None                         # food each imagined root would give, by the principles held
        s.have = np.zeros(256, bool)


class Layers(Learner):
    sees_all = True                        # the truth is read only by layers marked perfect below
    pwatch, ywatch = .1, .5
    # memory
    recall = False                         # perfect: a remembered recipe has its true worth at the pit where it was tasted
    transfer = False                       # perfect: ... and at every other open pit too
    kernel = False                         # perfect pit sense without principles: pits are compared by their hidden condition
    # others
    who = False                            # perfect: watch the truly best pot in the village
    sight = False                          # perfect: the same, read without error, with the true worth of that recipe
    # trials
    trial = 0.                             # perfect: this share of trials is the truly best of 20 small variations
    when = False                           # perfect: a trial is made only if it is truly better than the present best
    tr = 1.                                # trial rate, as a multiple of the watcher's
    # inheritance
    legacy = False                         # perfect: a newborn knows every pot the village ate that can still be of use
    # principles, pit sense, search, trust
    head = None                            # None, or a Physics object (true, bent or fitted), or a number for bent()
    pit = 'own'                            # look: never learns; own: from own news; true: perfect
    search = 'book'                        # var: variations of known recipes; book: recipes good for usual roots; all: also a full search at this pit
    judge = False                          # perfect: of memory's offer, the head's offer and their mix, the truly best is cooked
    corr = 3.                              # the fixed mix: a promise of the head counts as this many tasted pots
    M = 200

    def setup(s):
        super().setup()
        s.S = s.w.c.S
        s.reg, s.recs, s.ns = {}, [], np.zeros(256, int)
        s.slot = [None] * s.S
        s.gl = {}                          # memory object id -> village-wide numbers of its recipes
        s.hw = [{} for _ in range(s.w.c.N)]
        s.kept = [{} for _ in range(s.w.c.N)]
        s.door = np.zeros(s.w.c.N)         # true worth per tick of the pot at each door
        s.tg = np.random.default_rng([s.seed, 71])      # its own stream, so that switches do not disturb the watcher's
        s.z = s.w.c.batch * np.random.default_rng(0).normal(size=(24, DIM)).astype('f4')
        if s.kernel:
            for m in s.m:
                m.look = np.zeros((64, DIM))
        s.all = Mem() if s.legacy else None
        s.vh = {}
        if isinstance(s.head, (int, float)):
            s.head = bent(s.w.ph, s.head, s.seed, s.w.c)
        s.nb = 0
        if s.head is not None and s.search != 'var':
            key = s.head.B.tobytes() + s.head.G.tobytes()
            if key not in BOOKS:           # recipes good for sixty usual roots, by the principles held; shared between arms of one seed
                len(BOOKS) > 8 and BOOKS.clear()
                BOOKS[key] = [r for x in PRIOR * s.w.c.raw + s.w.c.spread * np.random.default_rng([s.seed, 72]).normal(size=(60, DIM))
                              for r in best_recipe(s.head, x.astype('f4'), top=20, draws=8, ranked=True)[:3]]
            for r in BOOKS[key]:
                s.num(r)
            s.nb = len(s.recs)
        s.book = np.arange(s.nb)

    # ---- village-wide numbering of recipes, and the truth about them
    def num(s, r):
        c = code(r)
        if c not in s.reg:
            s.reg[c] = len(s.recs)
            s.recs.append(np.array(r))
            if len(s.recs) > len(s.ns):
                s.ns = np.r_[s.ns, np.zeros_like(s.ns)]
            s.ns[s.reg[c]] = nstep(r)
        return s.reg[c]

    def at(s, q):
        p = int(s.w.pit_id[q])
        if s.slot[q] is None or s.slot[q].pit != p:
            s.slot[q] = Slot(p)
        return s.slot[q]

    def where(s, p):
        h = np.flatnonzero(s.w.pit_id == p)
        return int(h[0]) if len(h) else -1

    def true(s, q, gs):                    # true mean food of recipes gs at open pit q
        o = s.at(q)
        gs = np.asarray(gs)
        if len(s.recs) > len(o.true):
            o.true = np.r_[o.true, np.full(len(s.ns) - len(o.true), np.nan)]
        g = gs[np.isnan(o.true[gs])]
        if len(g):
            g = np.unique(g)
            R = np.array([s.recs[k] for k in g])
            o.true[g] = s.w.ph.cook(np.repeat((s.w.pit_x[q] + s.z)[:, None], len(g), 1), np.repeat(R[None], 24, 0)).mean(0)
        return o.true[gs]

    def truerate(s, q, r):
        g = s.num(r)
        return float(s.true(q, [g])[0]) / (T0 + s.ns[g])

    def nums(s, m):
        g = s.gl.setdefault(id(m), [])
        while len(g) < len(m.recs):
            g.append(s.num(m.recs[len(g)]))
        return np.array(g, int)

    # ---- the head: principles and imagined roots
    def cloud(s, q):
        o = s.at(q)
        if o.F is None:
            c, lk = s.w.c, s.w.look[q]
            if s.pit == 'true' and s.head is s.w.ph:
                x = s.w.pit_x[q] + s.z
            else:
                v = 1 / (1 / c.spread**2 + 1 / c.see**2)
                m0 = PRIOR * c.raw
                x = s.tg.normal(size=(s.M, DIM)) * c.spread + m0
                x[:, :2] = (m0[:2] / c.spread**2 + lk / c.see**2) * v + np.sqrt(v) * s.tg.normal(size=(s.M, 2))
                if s.pit == 'true':
                    x = s.best_picture(q, x)
                x = x + c.batch * s.tg.normal(size=x.shape)
            o.x = x.astype('f4')
            o.n = len(x)
            o.mu = np.full(256, np.nan)
            o.F = np.zeros((o.n, 256), 'f4')
            o.own = s.book
            if s.search == 'all':
                L_ = [o.x.mean(0)] + ([] if s.pit == 'true' else list(o.x[:16]))
                k = 20 if s.pit == 'true' else 6
                o.own = np.unique(np.r_[s.book, [s.num(r) for x0 in L_ for r in best_recipe(s.head, x0, top=40, draws=16, ranked=True)[:k]]]).astype(int)
            o.B = s.col(o, o.own)
            o.lookB = o.B.mean(0)
        return o

    def best_picture(s, q, x):
        """Perfect pit sense under principles that are not quite true: the 24 imagined roots, of thousands, that best explain the
        true food of 150 recipes at this pit. (The true condition itself would be read wrongly by wrong principles.)"""
        g = np.arange(s.nb) if s.nb else np.array([s.num(tidy(s.tg.integers(0, NA, s.tg.integers(1, L + 1)))) for _ in range(150)])
        g = s.tg.choice(g, min(150, len(g)), replace=False)
        y, R_ = np.log(s.true(q, g)), np.array([s.recs[k] for k in g])
        for wide in (.5, .2, .1):
            f = s.head.cook(np.repeat(x.astype('f4')[:, None], len(g), 1), np.repeat(R_[None], len(x), 0))
            best = np.argsort(((np.log(f) - y)**2).sum(1))[:24]
            x = np.concatenate([x[best], np.repeat(x[best], 24, 0) + wide * s.tg.normal(size=(576, DIM))])
        f = s.head.cook(np.repeat(x.astype('f4')[:, None], len(g), 1), np.repeat(R_[None], len(x), 0))
        return x[np.argsort(((np.log(f) - y)**2).sum(1))[:24]]

    def col(s, o, gs):                     # imagined food, one column per recipe
        gs = np.asarray(gs, int)
        if len(s.recs) > o.F.shape[1]:
            k = len(s.ns) - o.F.shape[1]
            o.F = np.c_[o.F, np.zeros((o.n, k), 'f4')]
        if len(o.have) < o.F.shape[1]:
            o.have = np.r_[o.have, np.zeros(o.F.shape[1] - len(o.have), bool)]
        g = gs[~o.have[gs]]
        if len(g):
            g = np.unique(g)
            R = np.array([s.recs[k] for k in g])
            o.F[:, g] = s.head.cook(np.repeat(o.x[:, None], len(g), 1), np.repeat(R[None], o.n, 0))
            o.have[g] = True
        return o.F[:, gs]

    def mean(s, o, gs):                    # the same, averaged over roots that are all believed alike
        if len(o.mu) < len(s.ns):
            o.mu = np.r_[o.mu, np.full(len(s.ns) - len(o.mu), np.nan)]
        new = np.unique(gs[np.isnan(o.mu[gs])])
        if len(new):
            o.mu[new] = s.col(o, new).mean(0)
        return o.mu[gs]

    def weights(s, i, q):                  # how much each imagined root is believed
        h = s.hw[i].get(int(s.w.pit_id[q])) if s.pit == 'own' else None
        if h is None:
            return None, None
        if h[1] is None:
            w = np.exp(h[0] - h[0].max())
            h[1] = (w / w.sum()).astype('f4')
            h[2] = h[1] @ s.slot[q].B
        return h[1], h[2]

    def evidence(s, d, how, p, rec, y):
        q = s.where(p)
        if q < 0:
            return
        o = s.cloud(q)
        f = s.col(o, [s.num(rec)])[:, 0]
        sd2 = .15**2 + (.1**2 if s.recall and how == 'ate' or s.sight and how == 'saw' else .2**2 + (.45**2 if how == 'saw' else 0))
        h = d.setdefault(p, [np.zeros(o.n), None, None])
        h[0] = .995 * h[0] - (np.log(max(y, 1e-3)) - np.log(f))**2 / 2 / sd2
        h[1] = None

    def offers(s, i):
        """The mix of memory and head: best recipe at each open pit, best pit first; and the head's own best.
        A pit is thought over again when something was eaten or seen there, when it is new, and otherwise one time in five."""
        w, m = s.w, s.m[i]
        V, recs = s.value(i)
        gm = s.nums(m) if len(recs) else np.zeros(0, int)
        mixed, pure, kept = [], (-1, 0, None), s.kept[i]
        if len(recs):
            Q = V / (T0 + m.len[:len(recs)])
            top = gm[np.argpartition(-Q, 4, axis=1)[:, :5]] if len(recs) > 5 else np.repeat(gm[None], s.S, 0)
            row = np.full(len(s.ns), -1)
            row[gm] = np.arange(len(gm))
        if s.search == 'var':              # a few variations of the best known recipe, at one pit per decision
            vq = int(Q.max(1).argmax()) if len(recs) and s.tg.random() < .7 else int(s.tg.integers(s.S))
            base = recs[int(Q[vq].argmax())] if len(recs) else inst3(w.look[vq])[0]
            var = [s.num(mutate(base, s.tg)) for _ in range(16)]
        again = s.tg.random(s.S) < .2
        for q in range(s.S):
            o = s.cloud(q)
            if o.pit in kept and not again[q] and not (s.search == 'var' and q == vq):
                a, b = kept[o.pit]
                mixed.append((a[0], q, a[1]))
                if b[0] > pure[0]: pure = (b[0], q, b[1])
                continue
            u, pb = s.weights(i, q)
            g = [s.num(inst3(w.look[q])[0])]
            g = np.concatenate([g, top[q]]) if len(recs) else np.array(g)
            if s.search == 'var' and q == vq:
                g = np.concatenate([g, var])
            pg = s.mean(o, g) if u is None else u @ s.col(o, g)
            gs, pr = np.concatenate([o.own, g]), np.concatenate([o.lookB if pb is None else pb, pg])
            t = T0 + s.ns[gs]
            v = pr / t
            k = int(v.argmax())
            b = (float(v[k]), s.recs[gs[k]])
            if b[0] > pure[0]:
                pure = (b[0], q, b[1])
            if len(recs):                  # tasted food, from this pit and a little from pits that look alike
                if len(row) < len(s.ns):
                    row = np.r_[row, np.full(len(s.ns) - len(row), -1)]
                j = row[gs]
                has = np.flatnonzero(j >= 0)
                pr[has] = (s.corr * pr[has] + s.Y[q, j[has]]) / (s.corr + s.W[q, j[has]])
                v = pr / t
                k = int(v.argmax())
            kept[o.pit] = ((float(v[k]), s.recs[gs[k]]), b)
            mixed.append((float(v[k]), q, s.recs[gs[k]]))
        mixed.sort(key=lambda z: -z[0])
        return mixed, pure

    # ---- the watcher's own methods, opened up for the perfect layers
    def born(s, i, p):
        super().born(i, p)
        s.hw[i], s.kept[i] = {}, {}
        if s.kernel:
            s.m[i].look = np.zeros((64, DIM))
        s.fresh_mem(i)
        if s.legacy:
            m, a = s.m[i], s.all
            n = a.n
            open_ = np.isin(a.pit[:n], s.w.pit_id)
            keep = list(np.flatnonzero(open_))
            v = a.sy[:n] / (a.sw[:n] + 1)
            for q in np.unique(a.pit[:n][~open_]):          # of closed pits only the ten best recipes can still help
                J = np.flatnonzero(a.pit[:n] == q)
                keep += list(J[np.argsort(-v[J])[:10]])
            for j in keep:
                m.add(a.look[j], int(a.pit[j]), a.recs[a.c[j]], a.sy[j] / a.sw[j], a.sw[j])
            s.fresh_mem(i)
            if s.head is not None and s.pit == 'own':
                s.hw[i] = {k: [h[0].copy(), None, None] for k, h in s.vh.items()}

    def fresh_mem(s, i):
        s.gl.pop(id(s.m[i]), None)

    def learn(s, ev):
        i, how, j, look, p, rec, y = ev
        p, wt, rec = int(p), None, tidy(rec)
        s.kept[i].pop(p, None)
        if how == 'ate' and (s.who or s.sight):
            s.door[i] = s.truerate(s.where(p), rec) if s.where(p) >= 0 else 0
        if s.legacy and how == 'ate':
            s.all.add(look, p, rec, y, 1.)
            if s.head is not None and s.pit == 'own':
                s.evidence(s.vh, how, p, rec, y)
        if s.sight and how == 'saw':
            rec, wt = tidy(s.w.last_rec[j]), 10.
        elif (s.recall or s.transfer) and s.where(p) >= 0:
            wt = 20.
        if wt:
            q = s.where(p)
            y = float(s.true(q, [s.num(rec)])[0]) if q >= 0 else y
        if s.kernel:
            look = s.w.ph.pit(p)[0]
        s.m[i].add(look, p, rec, y, wt or (1. if how == 'ate' else s.wsaw))
        if s.head is not None and s.pit == 'own':
            s.evidence(s.hw[i], how, p, rec, y)

    def value(s, i):
        if not s.kernel:
            return super().value(i)
        keep = s.w
        s.w = View(keep)
        try:
            return super().value(i)
        finally:
            s.w = keep

    def pick(s, i):
        if not s.transfer or not s.m[i].recs:
            return super().pick(i)
        g, b = s.nums(s.m[i]), []
        for q in range(s.S):
            gs = np.r_[g, s.num(inst3(s.w.look[q])[0])]
            v = s.true(q, gs) / (T0 + s.ns[gs])
            k = int(v.argmax()); b.append((float(v[k]), q, s.recs[gs[k]]))
        b.sort(key=lambda z: -z[0])
        return b

    def vary(s, i, p, r):
        if s.trial and s.tg.random() < s.trial:
            Z = [super(Layers, s).vary(i, p, r) for _ in range(20)]
            return Z[int(np.argmax([s.truerate(p, z) for z in Z]))]
        return super().vary(i, p, r)

    def decide(s, i):
        w = s.w
        if s.g.random() < (s.ywatch if s.ywatch and w.age[i] < s.young else s.pwatch * (2 if w.age[i] < 40 else 1)):
            c = np.flatnonzero(w.alive & (w.last_src >= 0) & (np.arange(w.c.N) != i))
            if len(c):
                z = s.g.choice(c, min(6, len(c)), replace=False)
                if s.who or s.sight:
                    J = [j for j in c if w.last_src[j] in w.pit_id]
                    if J:
                        return [(WATCH, int(max(J, key=lambda j: s.door[j])))]
                return [(WATCH, int(z[w.e[z].argmax()]))]
        if s.head is None:
            best = s.pick(i)
        else:
            best, pure = s.offers(i)
            if s.judge or s.transfer:
                mem = s.pick(i)[0]
                O = [best[0], mem] + ([pure] if s.judge else [])
                k = int(np.argmax([s.truerate(z[1], z[2]) for z in O]))
                best = [O[k]] + [z for z in best if z[1] != O[k][1]]
        eps = s.tr * (s.eps + s.e0 * .5**(w.age[i] / (9 * s.half)))
        if s.g.random() < eps:
            p, r = s.explore(i, best)
            if s.when and s.truerate(p, r) <= s.truerate(best[0][1], best[0][2]):
                _, p, r = best[0]
        else:
            _, p, r = best[0]
        return s.make(p, r)


class View:
    """The world with the hidden condition of each pit in place of its look."""
    def __init__(s, w):
        s._w, s.look = w, w.pit_x

    def __getattr__(s, k):
        return getattr(s._w, k)
