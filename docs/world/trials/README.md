# How often should a plain watcher try something new?

The review of the layered mind found that the watcher, the legal rival to beat, does better with a third of its trials: +0.044 [0.017, 0.070] on valleys 15000-15023. On the eight tuning valleys the same change brought 0.002. A rival that is not at its best makes every new mind look good, so the rate is set again here.

**The rule, written before any run.**

1. Both trial chances (0.12 grown up, 0.5 added at birth) are multiplied by the same number: 1, 0.7, 0.5, 0.33, 0.2 or 0.1.
2. Tuning valleys: 100-123, one run each, 10,000 ticks, scored from 4,000. The number with the best mean score wins.
3. Fresh valleys: 17000-17023. Only the winner and the watcher as it is are run there.
4. If the winner leads by a 95% interval above 0, it joins the core as the rival `watch_few`, and new minds must beat the better of the two. If not, the watcher stays as it is.

## Result: yes, seldom is better

| Trials, times today's | Tuning valleys 100-123 | Over the watcher as it is |
|---|---|---|
| 1 | 0.606 [0.559, 0.652] | |
| 0.7 | 0.624 | +0.019 [-0.020, 0.057] |
| 0.5 | 0.633 | +0.027 [-0.006, 0.060] |
| **0.33** | **0.634** | +0.028 [-0.014, 0.071] |
| 0.2 | 0.606 | +0.000 [-0.068, 0.068] |
| 0.1 | 0.582 | -0.023 [-0.076, 0.029] |

On the fresh valleys 17000-17023 a third of the trials scores 0.680 [0.604, 0.755] against 0.619 [0.557, 0.681]: **+0.060 [0.024, 0.097]**. By rule 4 it is now the rival `watch_few`, the strongest known that respects the physics.

- Between a third and 0.7 the tuning valleys do not separate the rates. A third is good, not proven best.
- The two trial chances were moved together, not one by one. The other rivals were not set again.
- Results recorded against `watch` before this keep their numbers, but a lead over `watch` of less than about 0.06 no longer counts as a lead over the strongest legal rival.
- Instinct, the watching rates and the memory settings are still those of the prototype.

To repeat: `PYTHONPATH=. python docs/world/trials/run_trials.py 17000 17023 runs.jsonl 1 0.33`, then `compare.py runs.jsonl`. About 10 CPU seconds a run on a busy machine.
