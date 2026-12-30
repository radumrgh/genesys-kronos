"""The documents say what is true: examples run, and named files exist."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "ARCHITECTURE.md", "AGENTS.md", "CONTRIBUTING.md"]


def python_examples(name: str) -> str:
    text = (ROOT / name).read_text(encoding="utf-8")
    return "\n".join(re.findall(r"```python\n(.*?)```", text, re.DOTALL))


@pytest.mark.parametrize("name", ["README.md", "AGENTS.md"])
def test_python_examples_run(name):
    # In document order in one namespace, as a reader would type them.
    namespace: dict = {}
    try:
        exec(compile(python_examples(name), name, "exec"), namespace)
    finally:
        if "engine" in namespace:
            namespace["engine"].close()
    # Villages in one folder share their network weights, so an example must not
    # write next to the saved village, data/village.db.
    assert not Path("data/checkpoints").exists()


@pytest.mark.parametrize("name", DOCS)
def test_named_files_exist(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    named = set(re.findall(r"`([\w./]+(?:\.(?:py|md|toml|yml)|/))`", text))
    named |= {f for f in re.findall(r"\]\(([^)#]+)\)", text) if "://" not in f}
    named |= set(re.findall(r"\b(tests/\w+\.py)", text))
    bases = [ROOT, ROOT / "village_sim"]
    missing = [
        f
        for f in named
        if not f.startswith("data/") and not any((base / f).exists() for base in bases)
    ]
    assert missing == []


def test_agent_fields_in_the_reference_exist():
    from village_sim.agents.models import AgentState

    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    section = text.split("## AgentState Fields")[1].split("### Experimental modules")[0]
    documented = re.findall(r"^\| `(\w+)` \|", section, re.MULTILINE)
    assert len(documented) > 20
    assert set(documented) <= set(AgentState.__dataclass_fields__)


def test_scenarios_in_the_readme_match_the_code():
    from village_sim.simulation.scenarios import SCENARIOS

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("## Scenarios")[1].split("\n## ")[0]
    documented = dict(re.findall(r"^\| `(\w+)` \| ([^|]+?) \|", section, re.MULTILINE))
    assert documented == {key: spec.label for key, spec in SCENARIOS.items()}


def test_docker_image_holds_every_file_the_documents_name():
    # The image runs this test suite too (`docker compose run test`).
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copied = " ".join(re.findall(r"^COPY (.+) \S+$", dockerfile, re.MULTILINE)).split()
    assert {"docs/", "LICENSE"} <= set(copied)
