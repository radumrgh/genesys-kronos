import random
import pytest
from village_sim.cognition.grammar import EmergentGrammar, GrammarRule

def test_emergent_grammar_discovery():
    rng = random.Random(42)
    grammar = EmergentGrammar(rng)
    
    # Simulate some utterances with a conditional pattern
    for _ in range(15):
        grammar.record_utterance("if it rains then I stay home.")
        
    discovered = grammar.discover_patterns()
    assert len(discovered) > 0
    assert any(rule.pattern_type == "CONDITIONAL" for rule in discovered)
    
    # Should be recorded in rules
    assert "CONDITIONAL" in grammar.rules
    assert grammar.rules["CONDITIONAL"].confidence > 0.1

def test_emergent_grammar_composition():
    rng = random.Random(42)
    grammar = EmergentGrammar(rng)
    
    # Manually add a high-confidence conditional rule
    grammar.rules["CONDITIONAL"] = GrammarRule(
        pattern_type="CONDITIONAL",
        template="if {clause_a} then {clause_b}",
        confidence=0.8
    )
    
    composed = grammar.compose(["it rains", "we stay inside"], "CONDITIONAL")
    assert composed == "if it rains then we stay inside"

def test_emergent_grammar_serialization():
    rng = random.Random(42)
    grammar1 = EmergentGrammar(rng)
    
    grammar1.rules["NEGATION"] = GrammarRule(
        pattern_type="NEGATION",
        template="not {clause_a}",
        confidence=0.6,
        usage_count=5
    )
    
    state = grammar1.state_dict()
    
    grammar2 = EmergentGrammar(rng)
    grammar2.load_state_dict(state)
    
    assert "NEGATION" in grammar2.rules
    assert grammar2.rules["NEGATION"].confidence == 0.6
    assert grammar2.rules["NEGATION"].usage_count == 5
