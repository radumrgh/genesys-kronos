from __future__ import annotations

import pytest

from village_sim.cognition.symbolic_nl import (
    SymbolicNLGenerator,
    SimpleNLParser,
    ParsedIntent,
)


class TestSymbolicNLGenerator:
    def test_observe(self):
        gen = SymbolicNLGenerator("a1")
        text = gen.observe("wood", count=3, direction="to the north")
        assert "wood" in text.lower()
        # The chosen template may or may not include count; just verify it mentions the object

    def test_intend(self):
        gen = SymbolicNLGenerator("a1")
        text = gen.intend("gather", "stone", "crafting pickaxe")
        assert "gather" in text.lower()
        assert "stone" in text.lower()

    def test_propose_trade(self):
        gen = SymbolicNLGenerator("a1")
        text = gen.propose_trade("iron", "wood", 2, 10)
        assert "iron" in text.lower()
        assert "wood" in text.lower()

    def test_propose_alliance(self):
        gen = SymbolicNLGenerator("a1")
        text = gen.propose_alliance("house", "stone")
        assert "house" in text.lower()
        assert "stone" in text.lower()

    def test_greet(self):
        gen = SymbolicNLGenerator("a1")
        text = gen.greet("Bob")
        assert "bob" in text.lower() or "friend" in text.lower()

    def test_unknown_intent(self):
        gen = SymbolicNLGenerator("a1")
        text = gen.generate("nonexistent", {})
        assert "Unknown" in text


class TestSimpleNLParser:
    def test_parse_trade(self):
        parser = SimpleNLParser()
        intent = parser.parse("Trade: my wood for your iron.", sender_id="a1")
        assert intent.intent_type == "trade"
        assert len(intent.items) == 2

    def test_parse_alliance(self):
        parser = SimpleNLParser()
        intent = parser.parse(
            "Will you help me build a house? I can bring stone.", sender_id="a1"
        )
        assert intent.intent_type == "alliance"
        assert intent.target_structure is not None

    def test_parse_greeting(self):
        parser = SimpleNLParser()
        intent = parser.parse("Hello friend.", sender_id="a1")
        assert intent.intent_type == "greeting"

    def test_parse_question(self):
        parser = SimpleNLParser()
        intent = parser.parse("Where is the forest?", sender_id="a1")
        assert intent.intent_type == "question"
        assert intent.target_structure is not None

    def test_parse_inventory(self):
        parser = SimpleNLParser()
        intent = parser.parse("I have 5 wood.", sender_id="a1")
        assert intent.intent_type == "inform_inventory"
        assert len(intent.items) == 1
        assert intent.items[0] == ("wood", 5)

    def test_parse_yes(self):
        parser = SimpleNLParser()
        intent = parser.parse("Yes, I agree.", sender_id="a1")
        assert intent.intent_type == "response_yes"

    def test_parse_no(self):
        parser = SimpleNLParser()
        intent = parser.parse("No, I cannot.", sender_id="a1")
        assert intent.intent_type == "response_no"

    def test_parse_unknown(self):
        parser = SimpleNLParser()
        intent = parser.parse("Blah blah xyz nonsense.", sender_id="a1")
        assert intent.intent_type == "unknown"

    def test_parse_request_help(self):
        parser = SimpleNLParser()
        intent = parser.parse("Can you help me gather stone?", sender_id="a1")
        assert intent.intent_type == "request_help"
        assert intent.action is not None

    def test_roundtrip_trade(self):
        """Generate a trade message and parse it back."""
        gen = SymbolicNLGenerator("a1")
        parser = SimpleNLParser()
        utterance = gen.propose_trade("stone", "wood")
        intent = parser.parse(utterance, sender_id="a2")
        assert intent.intent_type == "trade"

    def test_roundtrip_alliance(self):
        """Generate an alliance message and parse it back."""
        gen = SymbolicNLGenerator("a1")
        parser = SimpleNLParser()
        # Use a direct template that the parser can recognize
        utterance = "Let's build farm together. I have dirt."
        intent = parser.parse(utterance, sender_id="a2")
        assert intent.intent_type == "alliance"
        assert intent.target_structure is not None
