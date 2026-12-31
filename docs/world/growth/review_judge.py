"""python review_judge.py     Recomputes every number of the independent review from final.jsonl and review.jsonl."""
import json

import numpy as np

from judge import children_ratio, show, show_ratio

FROZEN = "crowded"
REPAIR = "N=500,feeds=4.5,whole_roots=True,burn=.0075,stock=3375"
HUNDRED = "N=100,founders=100,arrive=.1,feeds=6,whole_roots=True"
CROWD = "N=500,founders=200,feeds=6,whole_roots=True"
TUNED_AS = "N=500,feeds=6,whole_roots=True"  # the frozen design's name in tuning.jsonl
AUTHOR, FIRST, SECOND = range(12000, 12024), range(13000, 13012), range(13012, 13024)
TUNING, ALL = range(100, 108), [*range(12000, 12024), *range(13000, 13024)]

runs = {}
for name in ("tuning.jsonl", "final.jsonl", "review.jsonl"):
    for run in map(json.loads, open(name)):
        if name != "tuning.jsonl" or run["design"] == TUNED_AS:
            runs[FROZEN if run["design"] == TUNED_AS else run["design"], run["arm"], run["seed"]] = run


def have(design, arms, seeds, scale=None, rich=0.0):
    needed = [(design, arm) for arm in arms] + [(scale or design, arm) for arm in ("random", "oracle")]
    seeds = [s for s in seeds if all((d, a, s) in runs for d, a in needed)]
    return [s for s in seeds if runs[scale or design, "oracle", s]["food"] >= rich]


def score(design, arm, seed, scale=None):
    low, high = (runs[scale or design, a, seed]["food"] for a in ("random", "oracle"))
    return (runs[design, arm, seed]["food"] - low) / (high - low)


def mean(design, arm, seeds, minus=None, scale=None, rich=0.0):
    seeds = have(design, [arm] + [minus] * bool(minus), seeds, scale, rich)
    if len(seeds) < 2:
        return "-"
    return show([score(design, arm, s, scale) - (score(design, minus, s, scale) if minus else 0) for s in seeds])


def own_children(run):
    return run["births"] / max(run["births"] + run["migrants"], 1)


def children(design, seeds, rich=0.0):
    return show([own_children(runs[design, "alone", s]) for s in have(design, ["alone"], seeds, rich=rich)])


def of_sums(arms, seeds, draws=4000):
    """Food above random summed over valleys, over the oracle's; 95% interval by drawing valleys anew."""
    seeds = have(FROZEN, arms, seeds)

    def above(arm):
        return np.array([runs[FROZEN, arm, s]["food"] - runs[FROZEN, "random", s]["food"] for s in seeds])

    drawn = np.random.default_rng(0).integers(len(seeds), size=(draws, len(seeds)))
    top = above("oracle")
    point = {a: above(a).sum() / top.sum() for a in arms}
    spread = {a: above(a)[drawn].sum(1) / top[drawn].sum(1) for a in arms}

    def line(value, values):
        return "{:.3f} [{:.3f}, {:.3f}]".format(value, *np.quantile(values, [0.025, 0.975]))

    out = {a: line(point[a], spread[a]) for a in arms}
    out.update({f"{b} - {a}": line(point[b] - point[a], spread[b] - spread[a]) for a, b in zip(arms, arms[1:])})
    return len(seeds), out


def cheats(design, arm, seeds):
    return show_ratio([1 / children_ratio(runs[design, arm, s]) for s in seeds if (design, arm, s) in runs])


def table(title, seeds, rich=0.0):
    print(f"\n{title}")
    print("  G1", mean(FROZEN, "rule", seeds, rich=rich), " G2", mean(FROZEN, "alone", seeds, "rule", rich=rich),
          " G3", mean(FROZEN, "watch", seeds, "alone", rich=rich))
    print("  F3 children among newcomers, alone:", children(FROZEN, seeds, rich))
    watching = [runs[FROZEN, "watch", s] for s in have(FROZEN, ["watch"], seeds, rich=rich)]
    print("  F1 hunger", show([r["starved"] / max(r["starved"] + r["aged_out"], 1) for r in watching]),
          " most waste", f"{max(r['wasted'] for r in watching):.5f}",
          " F2b", show_ratio([r["better_half"] for r in watching if r["better_half"]]))
    for arm in ("raw", "steward", "imitator", "slots", "tidy_watch", "net", "net2", "tidy_net2", "told_pooled"):
        print(f"  {arm:12s}", mean(FROZEN, arm, seeds, rich=rich), "  minus watch", mean(FROZEN, arm, seeds, "watch", rich=rich))
    print("  told_pooled - net2", mean(FROZEN, "told_pooled", seeds, "net2", rich=rich))


def main():
    for title, seeds in (("author's seeds", AUTHOR), ("13000-13011", FIRST), ("13012-13023", SECOND), ("all 48", ALL)):
        table(title, seeds)
        table(title + ", oracle makes at least 2 per tick", seeds, 2.0)
    print("\nother limits for a rich valley, all 48:")
    for rich in (1.5, 2.0, 2.5, 3.0):
        print(f"  {rich}", len(have(FROZEN, ["alone"], ALL, rich=rich)), "valleys, F3", children(FROZEN, ALL, rich),
              " G2", mean(FROZEN, "alone", ALL, "rule", rich=rich), " net2", mean(FROZEN, "net2", ALL, rich=rich))
    print("\nratio of sums")
    for seeds in (AUTHOR, FIRST, SECOND, ALL):
        for arms in (["raw"], ["rule", "alone", "watch"], ["watch", "net2", "told_pooled"]):
            if have(FROZEN, arms, seeds):
                print("  ", *of_sums(arms, seeds))
    print("\nbetter use of the land, no more knowledge (13000-13011)")
    for arm in ("rule", "alone", "watch", "net2"):
        print(f"   tidy_{arm} - {arm}:", mean(FROZEN, "tidy_" + arm, FIRST, arm))
    for arm in ("slots_0.15_0.2_0.5", "imitator_0.05_0.2_0.8", "all_copycats"):
        print(f"   {arm}:", mean(FROZEN, arm, FIRST))
    print("\nnumbers without knowledge: migrants for 200 places, on the frozen scale")
    for arm in ("random", "rule"):
        people = np.mean([runs[CROWD, arm, s]["people"] for s in FIRST])
        print(f"   {arm}: {mean(CROWD, arm, FIRST, scale=FROZEN)} with {people:.0f} people")
    print("knowledge at equal numbers, 100 people")
    print("   people", {a: round(np.mean([runs[HUNDRED, a, s]["people"] for s in FIRST])) for a in ("rule", "alone", "watch")})
    for scale in (HUNDRED, FROZEN):
        print("   G2", mean(HUNDRED, "alone", FIRST, "rule", scale), " G3", mean(HUNDRED, "watch", FIRST, "alone", scale))
    print("\ncheats, children per life over those of the others")
    print("   idlers", cheats(FROZEN, "idlers", FIRST), "\n   copycats", cheats(FROZEN, "copycats", FIRST),
          "  old world", cheats("old", "copycats", FIRST), "\n   a village of copycats, old world", mean("old", "all_copycats", FIRST))
    print("\nthe repair of F3: burn .0075, land and pits a quarter smaller")
    for title, seeds in (("tuning", TUNING), ("13000-13011", FIRST)):
        print(f"   {title}: F3 {children(REPAIR, seeds)}, frozen {children(FROZEN, seeds)};  G2", mean(REPAIR, "alone", seeds, "rule"),
              " G3", mean(REPAIR, "watch", seeds, "alone"), " raw", mean(REPAIR, "raw", seeds))
    print("\nconstants moved by 30%, seeds 13000-13005")
    moved = sorted({d for d, _, _ in runs if d.startswith("feeds")})
    for design in [FROZEN] + moved:
        seeds = have(design, ["rule", "alone", "watch"], range(13000, 13006))
        ratios = [runs[design, "watch", s]["better_half"] for s in seeds]
        watching, alone = ([runs[design, a, s] for s in seeds] for a in ("watch", "alone"))
        swing = np.mean([np.std(r["course"][40:]) for r in watching])
        gap = np.mean([r["people"] for r in watching]) - np.mean([r["people"] for r in alone])
        numbers = [np.mean([score(design, a, s) for s in seeds]) for a in ("rule", "alone", "watch")]
        print(f"   {design:46s} n={len(seeds)} G1 {numbers[0]:.3f} G2 {numbers[1] - numbers[0]:.3f} G3 {numbers[2] - numbers[1]:.3f} "
              f"F2b {np.exp(np.mean(np.log(ratios))):.2f} F3 {np.mean([own_children(r) for r in alone]):.2f} "
              f"rich {np.mean([own_children(runs[design, 'alone', s]) for s in have(design, ['alone'], seeds, rich=2.0)]):.2f} "
              f"swing/half gap {swing / (gap / 2):.2f} waste {np.mean([r['wasted'] for r in watching]):.3f} "
              f"net2 {mean(design, 'net2', range(13000, 13004))}")


if __name__ == "__main__":
    main()
