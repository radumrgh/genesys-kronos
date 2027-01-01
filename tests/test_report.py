"""docs/REPORT.md and the script that recomputes its numbers must agree."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("report_table", ROOT / "docs/report/table.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


report = _load()
TEXT = report.REPORT.read_text(encoding="utf-8")
PROSE = TEXT.replace(report.between(TEXT, "table"), "")
DECIMAL = re.compile(r"-?\d*\.\d+")


def numbers(text: str) -> list[float]:
    return [float(found) for found in DECIMAL.findall(text)]


def test_the_table_is_what_the_files_say():
    # After a change on purpose: python docs/report/table.py --write
    assert report.between(TEXT, "table") == report.table()


def test_every_count_in_the_text_is_what_the_files_say():
    text = report.words(PROSE)
    assert [s for s in report.sentences() if s not in text] == []
    assert [hand.text for hand in report.QUOTED if hand.text not in text] == []


def test_no_measured_number_in_the_text_escapes_the_script():
    known = report.words(" ".join(report.sentences() + [hand.text for hand in report.QUOTED]))
    prose = re.sub(r"\[arXiv [^)]*\)|```.*?```", "", PROSE, flags=re.DOTALL)
    assert set(numbers(prose)) <= set(numbers(known))
    shares = set(re.findall(r"\b\d+ of \d+\b", report.words(prose)))
    assert shares <= set(re.findall(r"\b\d+ of \d+\b", known))


def test_the_table_has_every_experiment_and_the_judged_verdicts():
    keys = report.experiments()
    assert sorted(row.key for row in report.ROWS) == keys
    assert sorted(report.VERDICT_UPHELD) == keys
    assert sorted([*report.REASON_CORRECTED, *report.REASON_NARROWED]) == keys
    for key in keys:
        stored = report.load(key, "result.json")
        assert report.verdict(key) == stored["verdict"]
        assert [v.status for v in report.frozen(key)] == [c["status"] for c in stored["claims"]]


@pytest.mark.parametrize(
    "hand", [pytest.param(h, id=f"{h.page}-{i}") for i, (_, h) in enumerate(report.hand_kept())]
)
def test_what_is_kept_by_hand_stands_in_its_page(hand):
    assert report.words(hand.quote) in report.words(hand.path.read_text(encoding="utf-8"))
    assert set(numbers(hand.text)) <= set(numbers(hand.quote))


@pytest.mark.parametrize("key", ["case_law", "farkas", "known_lie", "mortmain", "mythos"])
def test_statuses_kept_by_hand_are_those_of_the_review_table(key):
    letters, hand = report.HAND_REPEATED[key]
    page = hand.path.read_text(encoding="utf-8")
    review = page.split("## Independent review")[1]
    for block in re.findall(r"(?:^\|.*\n)+", review, re.MULTILINE):
        last = [line.strip("| \n").split("|")[-1] for line in block.splitlines()[2:]]
        found = [re.match(r"\W*(supported|undecided|refuted)", cell) for cell in last]
        if all(found):
            assert "".join(match.group(1)[0] for match in found) == letters
            return
    raise AssertionError(f"no table of statuses in the review of {key}")


def test_the_claims_entered_git_before_the_result():
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)

    try:
        oldest = git("rev-list", "--max-parents=0", "HEAD")
    except FileNotFoundError:
        pytest.skip("no git here")
    if oldest.returncode:
        pytest.skip("not a git checkout")
    added = git("log", "--format=%H", "--", "kronos_lab/experiments/*/claims.json").stdout
    if not added or set(added.split()) & set(oldest.stdout.split()):
        pytest.skip("this copy does not reach back to the freeze")
    for key, fixed, result, minutes in report.history():
        assert (fixed, result) == (1, 1), key
        assert minutes > 0, key


def test_the_report_opens_with_the_answer_and_stays_short():
    body = TEXT.split("\n", 1)[1].strip()
    assert body.startswith("Nothing new to machine learning was found.")
    assert len(PROSE.split()) <= 2500


def test_the_files_named_in_the_report_exist():
    linked = [f for f in re.findall(r"\]\(([^)#]+)\)", TEXT) if "://" not in f]
    assert [f for f in linked if not (report.REPORT.parent / f).exists()] == []
    assert "docs/REPORT.md" in (ROOT / "README.md").read_text(encoding="utf-8")
