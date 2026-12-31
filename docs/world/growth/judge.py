"""python judge.py RESULTS [DESIGN]     The rules of RULES.md, applied to finished runs."""
import json
import sys

import numpy as np
from scipy.stats import t as student

HUNGER = WASTE = 1 / 3


def interval(values):
    values = np.asarray(values, float)
    half = student.ppf(0.975, len(values) - 1) * values.std(ddof=1) / len(values) ** 0.5 if len(values) > 1 else np.nan
    return values.mean(), values.mean() - half, values.mean() + half


def show(values, digits=3):
    return "{:.{d}f} [{:.{d}f}, {:.{d}f}] n={}".format(*interval(values), len(values), d=digits)


def show_ratio(values):
    return "{:.2f} [{:.2f}, {:.2f}] n={}".format(*np.exp(interval(np.log(values))), len(values))


def verdict(values, line, above):
    mean, low, high = interval(values)
    if above:
        return "FAIL" if mean < line else "firm" if low >= line else "pass"
    return "FAIL" if mean > line else "firm" if high <= line else "pass"


class Results:
    def __init__(self, path, design):
        self.runs = {}
        for run in map(json.loads, open(path)):
            if run["design"] == design:
                self.runs[run["arm"], run["seed"]] = run

    def seeds(self, *arms):
        return sorted(s for s in {seed for _, seed in self.runs} if all((a, s) in self.runs for a in arms))

    def get(self, arm, seeds, field):
        return np.array([self.runs[arm, s][field] for s in seeds], float)

    def score(self, arm, seeds, field="food", top="oracle"):
        low, high = self.get("random", seeds, field), self.get(top, seeds, field)
        return (self.get(arm, seeds, field) - low) / (high - low)

    def gain(self, better, worse):
        seeds = self.seeds("random", "oracle", better, worse)
        return self.score(better, seeds) - self.score(worse, seeds)


def children_ratio(run):
    """Children per life of those who can watch over those who cannot."""
    able, apart = run["others"], run["eighth"]
    return ((able["children"] + 0.5) / able["lives"]) / ((apart["children"] + 0.5) / apart["lives"])


def report(path, design):
    r = Results(path, design)
    print(f"\n=== {design}")
    print(f"{'arm':12s} {'score':32s} {'people lived':32s} people hunger wasted infant migrants ground  cpu/1000 mean max")
    for arm in dict.fromkeys(a for a, _ in r.runs):
        s = r.seeds("random", "oracle", arm)
        if not s:
            continue
        def m(field):
            return r.get(arm, s, field)
        deaths = np.maximum(m("starved") + m("aged_out"), 1)
        print(
            f"{arm:12s} {show(r.score(arm, s)):32s} {show(r.score(arm, s, 'people')):32s} {m('people').mean():5.0f} "
            f"{(m('starved') / deaths).mean():6.2f} {m('wasted').mean():6.2f} {(m('infants') / deaths).mean():6.2f} "
            f"{(m('migrants') / np.maximum(m('migrants') + m('births'), 1)).mean():7.2f} {m('ground').mean():7.2f} "
            f"{m('cpu').mean() / 10:8.1f} {m('cpu').max() / 10:5.1f}"
        )
    have = {a for a, _ in r.runs}

    def line(name, values, limit, above, text=show):
        logs = np.log(values) if text is show_ratio else values
        print(f"{name:44s} {text(values):34s} {verdict(logs, np.log(limit) if text is show_ratio else limit, above)}")

    if not {"random", "oracle"} <= have:
        return
    if "rule" in have:
        line("G1 rule <= 0.4", r.score("rule", r.seeds("random", "oracle", "rule")), 0.4, False)
    if {"rule", "alone"} <= have:
        line("G2 alone - rule >= 0.15", r.gain("alone", "rule"), 0.15, True)
    if {"watch", "alone"} <= have:
        line("G3 watch - alone >= 0.15", r.gain("watch", "alone"), 0.15, True)
    for arm in ("table", "net", "net2"):
        if arm in have:
            line(f"G4 {arm} <= 0.8", r.score(arm, r.seeds("random", "oracle", arm)), 0.8, False)
    for better, worse in (("watch", "imitator"), ("net2", "watch"), ("told_pooled", "net2"), ("told_prior", "net2")):
        if {better, worse} <= have:
            print(f"   {better} - {worse}: {show(r.gain(better, worse))}")
    if "steward" in have:
        print("   secondary scale, 1 = steward:")
        for arm in ("rule", "alone", "imitator", "watch", "table", "net", "net2", "told_prior", "told_pooled", "oracle"):
            s = r.seeds("random", "steward", arm)
            if len(s) > 1:
                print(f"      {arm:12s} {show(r.score(arm, s, top='steward'))}")
    if "watch" in have:
        s = r.seeds("watch")
        starved, aged_out = r.get("watch", s, "starved"), r.get("watch", s, "aged_out")
        line("F1 deaths from hunger >= 1/3", starved / np.maximum(starved + aged_out, 1), HUNGER, True)
        line("F1 (or) food wasted <= 1/3", r.get("watch", s, "wasted"), WASTE, False)
        known = [x for x in (r.runs["watch", q]["better_half"] for q in s) if x]
        if known:
            line("F2b better half / worse half >= 1.25", np.array(known), 1.25, True, show_ratio)
            print("   rank correlation", show([r.runs["watch", q]["correlation"] for q in s if r.runs["watch", q]["better_half"]]))
    if "hermits" in have:
        line("F2a can watch / cannot watch >= 1.25", np.array([children_ratio(r.runs["hermits", q]) for q in r.seeds("hermits")]), 1.25, True, show_ratio)
    if "alone" in have:
        s = r.seeds("alone")
        births, migrants = r.get("alone", s, "births"), r.get("alone", s, "migrants")
        line("F3 lone village, people >= 20", r.get("alone", s, "people"), 20, True)
        line("F3 newcomers who are children >= 0.9", births / np.maximum(births + migrants, 1), 0.9, True)
    if {"watch", "alone"} <= have:
        s = r.seeds("watch", "alone")
        course = [np.array(r.runs["watch", q]["course"])[40:] for q in s]
        swing = np.array([c.std() for c in course])
        gap = r.get("watch", s, "people").mean() - r.get("alone", s, "people").mean()
        fell = np.mean([c.min() < c.mean() / 4 for c in course])
        print(f"F4 swing {show(swing, 1)} against half the gap {gap / 2:.1f}; villages that fell below a quarter: {fell:.2f}  "
              f"{'pass' if swing.mean() <= gap / 2 and fell <= 0.1 else 'FAIL'}")


if __name__ == "__main__":
    designs = sys.argv[2:] or list(dict.fromkeys(json.loads(x)["design"] for x in open(sys.argv[1])))
    for one in designs:
        report(sys.argv[1], one)
