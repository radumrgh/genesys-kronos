"""Settings of the ordinary stack, on tuning seeds 100-107 only. python tune.py SEEDS OUT STAGE"""
import sys
from run_layers import *
seeds, f, stage = list(eval(sys.argv[1])), sys.argv[2], eval(sys.argv[3]); D = load(f)
for sd in seeds:
    for n in ('random', 'oracle', 'watch'): one(n, sd, f, D)
    for a, corr, tr in stage: one(a, sd, f, D, dict(corr=corr, tr=tr), f'{a}_c{corr}_t{tr}')
