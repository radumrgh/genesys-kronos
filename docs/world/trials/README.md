# How often should a plain watcher try something new?

The review of the layered mind found that the watcher, the legal rival to beat, does better with a third of its trials: +0.044 [0.017, 0.070] on valleys 15000-15023. On the eight tuning valleys the same change brought 0.002. A rival that is not at its best makes every new mind look good, so the rate is set again here.

**The rule, written before any run.**

1. Both trial chances (0.12 grown up, 0.5 added at birth) are multiplied by the same number: 1, 0.7, 0.5, 0.33, 0.2 or 0.1.
2. Tuning valleys: 100-123, one run each, 10,000 ticks, scored from 4,000. The number with the best mean score wins.
3. Fresh valleys: 17000-17023. Only the winner and the watcher as it is are run there.
4. If the winner leads by a 95% interval above 0, it joins the core as the rival `watch_few`, and new minds must beat the better of the two. If not, the watcher stays as it is.
