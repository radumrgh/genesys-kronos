"""With every switch off the mind must be the frozen watcher, bit for bit."""
import agents
from mind import *
z = np.load(HERE + '/instinct.npz'); agents._I = (z['grid'], z['rec'], z['y']); agents.TAG = 'base_'
c = Cfg(**STAGE['base'])
for sd in (100, 101):
    a = run(lambda w, s: Learner(w, s, **W), sd, c=c, T=3000, burn=1000)
    b = run(lambda w, s: Layers(w, s), sd, c=c, T=3000, burn=1000)
    print(sd, a['food'], b['food'], 'same' if a == b else 'DIFFERENT')
