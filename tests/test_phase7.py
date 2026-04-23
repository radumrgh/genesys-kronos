from __future__ import annotations

import pytest

from village_sim.cognition.phase7_tools import (
    KnowledgeBase,
    ToolExecutor,
    ProgramGenerator,
)


class MockAgentPhase7:
    def __init__(self):
        self.hunger = 0.5
        self.curiosity = 0.5
        self.inventory = {"food": 5, "wood": 3}
        self.name = "test_agent"


class TestKnowledgeBase:
    def test_add_and_query(self):
        kb = KnowledgeBase()
        kb.add("topic1", "the quick brown fox")
        kb.add("topic2", "lazy dog sleeps")
        results = kb.query("quick fox")
        assert len(results) == 1
        assert results[0]["topic"] == "topic1"

    def test_query_no_match(self):
        kb = KnowledgeBase()
        kb.add("topic1", "completely unrelated text")
        results = kb.query("quick fox")
        assert len(results) == 0

    def test_query_top_k(self):
        kb = KnowledgeBase()
        kb.add("a", "apple banana cherry")
        kb.add("b", "banana cherry date")
        kb.add("c", "cherry date elderberry")
        results = kb.query("banana cherry", top_k=2)
        assert len(results) == 2


class TestToolExecutor:
    def test_query_kb(self):
        kb = KnowledgeBase()
        kb.add("food", "field produces grain")
        te = ToolExecutor(kb)
        agent = MockAgentPhase7()
        result = te.execute(agent, "query_kb", {"q": "field grain"})
        assert len(result) == 1

    def test_inspect_inventory(self):
        kb = KnowledgeBase()
        te = ToolExecutor(kb)
        agent = MockAgentPhase7()
        result = te.execute(agent, "inspect_inventory", {})
        assert result["food"] == 5

    def test_unknown_tool(self):
        kb = KnowledgeBase()
        te = ToolExecutor(kb)
        agent = MockAgentPhase7()
        result = te.execute(agent, "magic_wand", {})
        assert "error" in result


class TestProgramGenerator:
    def test_hungry_program(self):
        pg = ProgramGenerator()
        agent = MockAgentPhase7()
        agent.hunger = 0.8
        prog = pg.generate(agent)
        assert prog[0]["tool"] == "query_kb"
        assert prog[0]["params"]["q"] == "food"

    def test_curious_program(self):
        pg = ProgramGenerator()
        agent = MockAgentPhase7()
        agent.curiosity = 0.8
        prog = pg.generate(agent)
        assert prog[0]["tool"] == "query_kb"
        assert prog[0]["params"]["q"] == "discovery"

    def test_default_program(self):
        pg = ProgramGenerator()
        agent = MockAgentPhase7()
        prog = pg.generate(agent)
        assert prog[0]["tool"] == "inspect_inventory"
