"""Recompute the table and the counts of docs/REPORT.md from the committed files.

    python docs/report/table.py            # print the table, the counts and the sentences
    python docs/report/table.py --hand     # print every hand-kept entry with its page
    python docs/report/table.py --history  # when claims and results entered git
    python docs/report/table.py --write    # put the table into docs/REPORT.md

Numbers come from claims.json, from the raw values of every arm in result.json, and from
the files of the reviews. What exists only in the text of a page is kept by hand below as a
``Hand``: the page, a quote from it, and the text used in the report.
tests/test_report.py checks that each quote still stands in its page and holds every number
of the text.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kronos_lab.core import Claim, Verdict, judge  # noqa: E402

LAB = ROOT / "kronos_lab" / "experiments"
REPORT = ROOT / "docs" / "REPORT.md"
STATUS = {"s": "supported", "u": "undecided", "r": "refuted"}


@dataclass(frozen=True)
class Hand:
    """Something that only a page says."""

    page: str  # under docs/lab, or a path under docs
    quote: str
    text: str = ""

    @property
    def path(self) -> Path:
        return ROOT / "docs" / (self.page if "/" in self.page else f"lab/{self.page}.md")


# ---- what only the pages say ---------------------------------------------------

# Status of every claim in the reviewer's repetition on fresh seeds, in the order of
# claims.json. The other four experiments are recomputed from files, see ``repeated``.
HAND_REPEATED = {
    "case_law": (
        "srrusrsus",
        Hand("case_law", "The committed code on 12 fresh seeds, 5000 to 5011"),
    ),
    "farkas": ("sssssssrs", Hand("farkas", "all nine claims get the same status")),
    "known_lie": ("srssusssssr", Hand("known_lie", "`run()` on 16 fresh seeds, 5000 to 5015")),
    "mortmain": ("ssrssrrrr", Hand("mortmain", "**Fresh seeds 5000 to 5015**, all nine claims")),
    "mythos": ("rsssssus", Hand("mythos", "All eight statuses are the same as in the full run")),
    "thick_present": (
        "ssssssssrrr",
        Hand("thick_present", "All eleven claims get the same status"),
    ),
    "zestrea": ("ssrsssssssrss", Hand("zestrea", "all 13 claims get the same status")),
}

# The review says in plain words that a reason or a reading of the page was wrong.
REASON_CORRECTED = {
    "farkas": "So the loss lies in how the mind acts before a trial is over",
    "known_lie": "One of the two reasons given for it is weaker than it looks",
    "price_of_copying": "The verdict stands, four readings do not",
    "principles": "Two readings to correct",
    "shared_fate": "The short lives are not the explanation",
    "testament": "The small object is not what beats the library",
    "thick_present": "The reading of K1 above does not",
    "zestrea": "The explanation given for it is not",
}
# The review adds to a reason or limits it, but does not call it wrong.
REASON_NARROWED = {
    "case_law": "They are not the whole story",
    "mortmain": "**the headline disappears.**",
    "mythos": "In this world dreaming is not just unproven, it is beaten by a one-line book",
}
VERDICT_UPHELD = {
    "case_law": "**The verdict stands: killed.**",
    "farkas": "**The verdict stands: killed.**",
    "known_lie": "**The verdict stands: killed.**",
    "mortmain": "**The verdict holds: killed.**",
    "mythos": '**The verdict "killed" stands.**',
    "price_of_copying": '**The verdict "killed" stands.',
    "principles": '**"Undecided" is the right verdict on the frozen claims.',
    "shared_fate": "**The verdict stands: killed.**",
    "testament": '**The verdict "survived" is right.',
    "thick_present": '**The verdict "killed" stands.**',
    "zestrea": '**The verdict "killed" is right for the loom as designed.',
}
CLAIM_TOO_EASY_OR_TOO_HARD = {
    "farkas": "K5 against `robust` could not be passed",
    "price_of_copying": "**The claim was too easy.**",
    "testament": "**The recovery claim could not fail.**",
}
CLOSE_PAPER_MISSED = {
    "mythos": "missing from the inventor's list",
    "price_of_copying": "**Missing from our list and close.**",
    "testament": "The nearest is missing above",
    "thick_present": "Prior work the inventor missed",
}
OUTCOME_EXPECTED = {
    "case_law": "the author expected K1 (random cases) and K2 to fail",
    "farkas": "The tuning runs already suggested that `robust` would win",
    "known_lie": "already pointed to two failures",
    "mortmain": "tuning already suggested that d, e and f would fail",
    "mythos": "the tuning runs predicted that two claims would fail",
    "price_of_copying": "we already expected the cost of copying to be refuted",
    "principles": "**An open third claim was expected.**",
    "testament": "We expected the idea to survive",
    "zestrea": "We expect the idea to be killed by that claim",
}
READINGS = {
    "verdict upheld": VERDICT_UPHELD,
    "reason corrected": REASON_CORRECTED,
    "reason narrowed": REASON_NARROWED,
    "claim that could not fail, was too easy, or could not pass": CLAIM_TOO_EASY_OR_TOO_HARD,
    "closer paper missed": CLOSE_PAPER_MISSED,
    "outcome expected before the run": OUTCOME_EXPECTED,
}

# Numbers of the table that stand only in the text of a review.
HAND_NUMBERS = {
    "farkas": Hand(
        "farkas", "`farkas` has 0.037 more regret (0.016 to 0.058)", "0.037 [0.016, 0.058]"
    ),
    "mortmain": Hand("mortmain", "0.001 (-0.005 to 0.006)", "0.001 [-0.005, 0.006]"),
    "mythos": Hand("mythos", "**-.019 (-.023, -.016)**", "-0.019 [-0.023, -0.016]"),
    "thick_present": Hand(
        "thick_present",
        "`full` beats it by only 0.016 [0.004, 0.027]",
        "0.016 [0.004, 0.027]",
    ),
    "zestrea": Hand("zestrea", "**+0.015 [0.014, 0.016]**", "0.015 [0.014, 0.016]"),
}

# Sentences about the worlds. Nothing is counted here, the pages are only quoted.
WORLD = [
    Hand(
        "world/growth.md",
        "| Everybody learns alone | 48 | 107 |",
        "A village of people who learn alone grows to 107 people",
    ),
    Hand(
        "world/growth.md",
        "| Everybody may watch a neighbour | 49 | 190 |",
        "one where people may watch a neighbour to 190.",
    ),
    Hand("world/growth.md", "In 16 of 48 it is below 1.5", "16 of 48 valleys"),
    Hand(
        "world/trials/README.md",
        "0.680 [0.604, 0.755] against 0.619 [0.557, 0.681]",
        "it scores 0.680 against 0.619",
    ),
]


# ---- what the files say --------------------------------------------------------


@lru_cache(maxsize=None)
def load(key: str, name: str):
    return json.loads((LAB / key / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def rows_of(key: str, name: str) -> list[dict]:
    lines = (LAB / key / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def experiments() -> list[str]:
    return sorted(path.parent.name for path in LAB.glob("*/result.json"))


def claims(key: str) -> list[Claim]:
    return [Claim(**claim) for claim in load(key, "claims.json")["claims"]]


def judge_on(claim: Claim, arms: dict) -> Verdict:
    names = {claim.contender, claim.opponent} - {None}
    return judge(claim, {name: arms[name][claim.metric] for name in names})


@lru_cache(maxsize=None)
def frozen(key: str) -> list[Verdict]:
    """The verdict on every claim, made again from the raw values of the full run."""
    return [judge_on(claim, load(key, "result.json")["arms"]) for claim in claims(key)]


def verdict(key: str) -> str:
    statuses = {v.status for v in frozen(key)}
    if "refuted" in statuses:
        return "killed"
    return "undecided" if "undecided" in statuses else "survived"


def paired(better: list[float], worse: list[float]) -> Verdict:
    claim = Claim("difference", "value", "a", "b", 0.0)
    return judge(claim, {"a": better, "b": worse})


def status(low: float, high: float, needed: float) -> str:
    return "supported" if low >= needed else "refuted" if high < needed else "undecided"


def _scores(arm: str) -> dict[int, float]:
    """Scores of the review of Principles on its fresh valleys."""
    values = load("principles", "review.json")[arm]["score"]
    return {int(seed): value for seed, value in values.items() if int(seed) >= 2000}


def _case_law_review() -> dict[str, dict[str, list[float]]]:
    arms: dict[str, dict[str, list[float]]] = {}
    for row in rows_of("case_law", "review_runs.jsonl"):
        if row["world"] == "turning":
            for metric in ("harvest", "recovery"):
                arms.setdefault(row["arm"], {}).setdefault(metric, []).append(row[metric])
    return arms


def repeated(key: str) -> tuple[list[str], str]:
    """Status of every frozen claim on the reviewer's fresh seeds, and where it stands."""
    asked = claims(key)
    if key == "shared_fate":
        arms = load(key, "review.json")["reproduction"]["arms"]
        return [judge_on(claim, arms).status for claim in asked], "review.json"
    if key == "testament":
        arms = load(key, "review_reproduction.json")
        return [judge_on(claim, arms).status for claim in asked], "review_reproduction.json"
    if key == "principles":
        found = []
        for claim in asked:
            mine = _scores(claim.contender)
            other = _scores(claim.opponent) if claim.opponent else mine
            seeds = sorted(mine.keys() & other.keys())
            arms = {claim.contender: {claim.metric: [mine[s] for s in seeds]}}
            if claim.opponent:
                arms[claim.opponent] = {claim.metric: [other[s] for s in seeds]}
            found.append(judge_on(claim, arms).status)
        return found, "review.json"
    if key == "price_of_copying":
        again = load(key, "review.json")["author's code, fresh valleys"]
        _, left_low, left_high, _ = again["left by the forecast"]
        intervals = [
            again["food"][1:3],
            again["copying costs"][1:3],
            again["sameness costs"][1:3],
            (-left_high, -left_low),
            (left_low, left_high),
        ]
        needed = [v.min_gain for v in frozen(key)]
        return [status(*i, n) for i, n in zip(intervals, needed, strict=True)], "review.json"
    letters, hand = HAND_REPEATED[key]
    return [STATUS[letter] for letter in letters], f"by hand, docs/lab/{hand.page}.md"


def principles_again() -> Verdict:
    """The lead over the book of average recipes on the reviewer's 96 valleys."""
    mine, book = _scores("neighbours"), _scores("recipes")
    seeds = sorted(mine.keys() & book.keys())
    return paired([mine[s] for s in seeds], [book[s] for s in seeds])


def cpu_hours() -> float:
    """Full runs whose whole cost is in result.json: all but the two made in pieces."""
    whole = [k for k in experiments() if k not in ("price_of_copying", "principles")]
    return sum(load(key, "result.json")["cpu_seconds"] for key in whole) / 3600


def case_law_with_repaired_control() -> str:
    """The reviewer's stored runs use the control after its repair, the page the frozen one."""
    claim = claims("case_law")[4]
    return judge_on(claim, _case_law_review()).status


# ---- the table -----------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    key: str
    title: str
    idea: str
    rival: str
    claim: int  # place in claims.json of the claim against the simple rival
    unit: str
    review: str  # {} is the number of the review
    places: int = 3


ROWS = [
    Row(
        "mortmain",
        "Mortmain",
        "Deaths teach a village which habits kill. Houses bet wealth on each warning.",
        "Count deaths, blame the worst suspect, avoid it",
        7,
        "log welfare",
        "A second plain method draws level (lead {}). Where the deadly habits kill only half "
        "of those who have them, it no longer has fewer deaths than neural nets.",
    ),
    Row(
        "case_law",
        "Case Law",
        "Words live on as a few example cases. The village keeps the cases it disputes.",
        "A written archive",
        5,
        "share of harvest",
        "One broken control repaired. Wrong rulings explain only a part: with true rulings, "
        "disputed cases beat random ones by {}.",
    ),
    Row(
        "farkas",
        "Farkas Minds",
        "Treat what people say as constraints, and prove that somebody lies.",
        "Robust regression",
        7,
        "regret, 0 to 1",
        "A better plain method leaves the idea {} behind. The loss comes from acting on a lie "
        "before the trial ends.",
    ),
    Row(
        "shared_fate",
        "Shared-Fate Mind",
        "Store knowledge as a code over memory cells that seldom die together.",
        "Keep copies",
        0,
        "share of energy",
        "The small lead is real: {} over all 36 seeds. Too short tuning was not the reason "
        "for the failure.",
    ),
    Row(
        "known_lie",
        "The Known Lie",
        "A shared drum of known noise shows a village its own echo.",
        "Make no noise",
        10,
        "nats per tick",
        "Silence wins because noise costs energy, not because it teaches. Charge the silent "
        "village the same cost, and the drum leads by {}.",
    ),
    Row(
        "thick_present",
        "Thick Present",
        "Plans meet in an imagined future and so avoid each other.",
        "Two scripted teams that share all they know",
        9,
        "share of openings",
        "Contact was not needed: dividing the sites once and for all is only {} worse.",
    ),
    Row(
        "zestrea",
        "Zestrea",
        "The dead leave behind how to learn, not what they knew.",
        "A library of what elders believed",
        2,
        "food",
        "The stated reason was wrong. Another small object without single facts beats the "
        "library by {}.",
    ),
    Row(
        "mythos",
        "Mythos",
        "Hide rare facts in stories that a faulty memory repairs by itself.",
        "Random strings as code words",
        0,
        "share of facts kept",
        "A book of ordinary stories, made without dreams, is better. The idea against it: {}.",
    ),
    Row(
        "testament",
        "Testament",
        "Each dying elder adds to one small object of 104 numbers.",
        "A library from which each newborn picks one elder",
        0,
        "food",
        "The way of reading wins, not the object. A library whose readers blend several "
        "elders does as well (ahead by {}).",
        places=4,
    ),
    Row(
        "principles",
        "Principles",
        "A learner that is not told the form of the rules finds them in a village's meals.",
        "A book of the best average recipes",
        2,
        "score, 0 to 1",
        "A better kept book closes the gap (lead {}). Nothing shows that principles were learned.",
    ),
    Row(
        "price_of_copying",
        "Price of Copying",
        "Copying feeds people today and costs their heirs knowledge.",
        "No rival mind. The plain answer is: it costs nothing",
        1,
        "share of best food",
        "Four readings corrected. People who only repeat the richest do cost knowledge: {}.",
    ),
]


def show(found: Verdict, places: int = 3) -> str:
    return f"{found.gain:.{places}f} [{found.ci_low:.{places}f}, {found.ci_high:.{places}f}]"


def review_number(key: str) -> str:
    """The number in the last column. Five of them are kept by hand."""
    if key in HAND_NUMBERS:
        return HAND_NUMBERS[key].text
    if key == "case_law":
        arms = _case_law_review()
        true_rulings = (arms["truthful_case_law"], arms["truthful_random_case"])
        return show(paired(*(arm["harvest"] for arm in true_rulings)))
    if key == "shared_fate":
        runs = [load(key, "result.json")["arms"], load(key, "review.json")["reproduction"]["arms"]]
        both = [[x for arms in runs for x in arms[a]["net_target"]] for a in ("full", "copy")]
        return show(paired(*both))
    if key == "known_lie":
        gain, low, high = load(key, "review.json")["policies"]["gains"]["choir - billed"]
        return f"{gain:.3f} [{low:.3f}, {high:.3f}]"
    if key == "testament":
        food = load(key, "review.json")["expiry"]["food"]
        per_seed = [[mean(run) for run in food[arm]] for arm in ("blending", "testament")]
        return show(paired(*per_seed), 4)
    if key == "principles":
        mine, book = _scores("neighbours"), _scores("stored")
        seeds = sorted(mine.keys() & book.keys())
        return show(paired([mine[s] for s in seeds], [book[s] for s in seeds]))
    if key == "price_of_copying":
        valleys = load(key, "review.json")["valleys"]["long"]
        gain, low, high, _ = valleys["contrasts"]["imitation costs: told_form"]
        return f"{gain:.3f} [{low:.3f}, {high:.3f}]"
    raise KeyError(key)


def same_status(key: str) -> int:
    pairs = zip(frozen(key), repeated(key)[0], strict=True)
    return sum(first.status == again for first, again in pairs)


def table() -> str:
    lines = [
        "| Experiment | Idea in plain words | Simple rival | Idea minus rival [95% interval] "
        "| Verdict | Claims with the same status on fresh seeds | What the reviewer changed |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in ROWS:
        main = frozen(row.key)[row.claim]
        marked = " †" if row.key in HAND_NUMBERS else ""
        star = " †" if row.key in HAND_REPEATED else ""
        lines.append(
            f"| [{row.title}](lab/{row.key}.md) | {row.idea} | {row.rival} "
            f"| {show(main, row.places)}, needed {main.min_gain:.3f} ({row.unit}) "
            f"| {verdict(row.key)} | {same_status(row.key)} of {len(claims(row.key))}{star} "
            f"| {row.review.format(review_number(row.key))}{marked} |"
        )
    # For the price of copying the claim is a cost: loners' knowledge minus copiers'.
    return "\n".join(lines).replace("(share of best food)", "(knowledge lost by copying)")


# ---- the counts ----------------------------------------------------------------


def counts() -> dict[str, int]:
    keys = experiments()
    verdicts = Counter(verdict(key) for key in keys)
    statuses = Counter(v.status for key in keys for v in frozen(key))
    pairs = [
        (first.status, again)
        for key in keys
        for first, again in zip(frozen(key), repeated(key)[0], strict=True)
    ]
    changed = [pair for pair in pairs if pair[0] != pair[1]]
    against_rival = [frozen(r.key)[r.claim] for r in ROWS if r.key != "price_of_copying"]
    behind = sum(v.ci_high < 0 for v in against_rival)
    reached = sum(v.status == "supported" for v in against_rival)
    same = len(pairs) - len(changed)
    return {
        "experiments": len(keys),
        "killed": verdicts["killed"],
        "undecided experiments": verdicts["undecided"],
        "survived": verdicts["survived"],
        "verdicts upheld": len(VERDICT_UPHELD),
        "claims": len(pairs),
        "supported": statuses["supported"],
        "undecided claims": statuses["undecided"],
        "refuted": statuses["refuted"],
        "same": same,
        "changed": len(changed),
        "became open": sum(again == "undecided" for _, again in changed),
        "became decided": sum(first == "undecided" for first, _ in changed),
        "reversed": sum("undecided" not in pair for pair in changed),
        "same with repaired control": same
        + (case_law_with_repaired_control() == frozen("case_law")[4].status),
        "with a rival": len(against_rival),
        "rival ahead": behind,
        "lead not shown": len(against_rival) - behind - reached,
        "lead shown": reached,
        "reason corrected": len(REASON_CORRECTED),
        "reason narrowed": len(REASON_NARROWED),
        "claims badly set": len(CLAIM_TOO_EASY_OR_TOO_HARD),
        "papers missed": len(CLOSE_PAPER_MISSED),
        "outcome expected": len(OUTCOME_EXPECTED),
    }


def sentences() -> list[str]:
    """Every sentence of the report that holds a count. The test looks for each of them."""
    n = counts()
    return [
        f"Of {n['experiments']} frozen experiments, {n['killed']} were killed, "
        f"{n['undecided experiments']} stayed undecided and {n['survived']} survived.",
        f"The reviewers upheld all {n['verdicts upheld']} verdicts.",
        f"Of the {n['claims']} frozen claims, {n['supported']} were supported, "
        f"{n['undecided claims']} stayed undecided and {n['refuted']} were refuted.",
        f"The simple rival was clearly ahead in {n['rival ahead']} of {n['with a rival']}.",
        f"In {n['lead not shown']} more the idea did not show the lead that had been asked for.",
        f"Only {n['lead shown']} of {n['with a rival']} showed it.",
        f"On fresh seeds {n['same']} of {n['claims']} claims got the same status.",
        f"Of the {n['changed']} that changed, {n['became open']} became undecided and "
        f"{n['became decided']} became decided.",
        f"Turned from supported to refuted or back: {n['reversed']}.",
        f"In Principles the lead over the book fell from {frozen('principles')[2].gain:.3f} "
        f"to {principles_again().gain:.3f} and the status stayed the same.",
        f"With the repaired control the count is {n['same with repaired control']}.",
        f"In {n['reason corrected']} of {n['experiments']} experiments the review says that a "
        "stated reason or reading was wrong.",
        f"In the other {n['reason narrowed']} it narrowed one.",
        f"In {n['claims badly set']} experiments a claim was set so that it was too easy, "
        "could not fail, or could not be passed.",
        f"In at least {n['papers missed']} the reviewer found a close paper that the authors "
        "had missed.",
        f"In {n['outcome expected']} of {n['experiments']} experiments the page says that the "
        "authors already expected the outcome, or a part of it, from tuning.",
        f"The other {n['experiments'] - 2} took about {cpu_hours():.1f} CPU hours together.",
    ]


# ---- when things entered git ---------------------------------------------------


def history() -> list[tuple[str, int, int, float]]:
    """(experiment, commits of claims.json, commits of result.json, minutes between)."""

    def commits(key: str, name: str) -> list[datetime]:
        path = f"kronos_lab/experiments/{key}/{name}"
        out = subprocess.run(
            ["git", "log", "--full-history", "--no-merges", "--format=%cI", "--", path],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return [datetime.fromisoformat(line) for line in out.split()]

    found = []
    for key in experiments():
        fixed, result = commits(key, "claims.json"), commits(key, "result.json")
        minutes = (result[-1] - fixed[-1]).total_seconds() / 60
        found.append((key, len(fixed), len(result), minutes))
    return found


# ---- the report ----------------------------------------------------------------


def words(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def hand_kept() -> list[tuple[str, Hand]]:
    found = [("claims on fresh seeds", hand) for _, hand in HAND_REPEATED.values()]
    found += [("number in the table", hand) for hand in HAND_NUMBERS.values()]
    for name, quotes in READINGS.items():
        found += [(name, Hand(key, quote)) for key, quote in quotes.items()]
    return found + [("sentence on the worlds", hand) for hand in WORLD]


def between(text: str, name: str) -> str:
    return text.split(f"<!-- {name}:start -->\n")[1].split(f"\n<!-- {name}:end -->")[0]


def write() -> None:
    text = REPORT.read_text(encoding="utf-8")
    REPORT.write_text(text.replace(between(text, "table"), table()), encoding="utf-8")


def main(argv: list[str]) -> None:
    if "--hand" in argv:
        for name, hand in hand_kept():
            print(f"{hand.path.relative_to(ROOT)} | {name} | {hand.quote}")
    elif "--history" in argv:
        for key, fixed, result, minutes in history():
            print(
                f"{key:<17} claims.json {fixed} commit, result.json {result} commit, "
                f"{minutes:.0f} minutes later"
            )
    elif "--write" in argv:
        write()
    else:
        print(table(), "\n\n† kept by hand, see --hand\n")
        for key in experiments():
            first = [v.status for v in frozen(key)]
            again, source = repeated(key)
            moved = [
                f"{claim.name}: {a} -> {b}"
                for claim, a, b in zip(claims(key), first, again, strict=True)
                if a != b
            ]
            print(f"{key:<17} {same_status(key)} of {len(first)} ({source})", *moved, sep="\n    ")
        print()
        for name, number in counts().items():
            print(f"{name:<28} {number}")
        print("\n" + "\n".join(sentences()))


if __name__ == "__main__":
    main(sys.argv[1:])
