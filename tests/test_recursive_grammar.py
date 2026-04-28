import pytest
import random
from village_sim.cognition.grammar import EmergentGrammar

def test_recursive_composition():
    rng = random.Random(42)
    eg = EmergentGrammar(rng)
    
    # Manually boost confidence of rules
    eg.rules["CONJUNCTION"].confidence = 1.0
    eg.rules["ATTITUDE"].confidence = 1.0
    eg.rules["NEGATION"] = eg._reinforce_or_create("NEGATION", "not {clause_a}", ["clause_a"], is_recursive=True)
    eg.rules["NEGATION"].confidence = 1.0
    
    # Level 1: Simple
    assert eg.compose(["A", "B"], "CONJUNCTION") == "A and B"
    
    # Level 2: Nested
    nested = {
        "pattern_type": "CONJUNCTION",
        "clauses": ["A", "B"]
    }
    assert eg.compose([nested, "C"], "CONJUNCTION") == "A and B and C"
    
    # Level 3: Attitude + Negation
    nested_neg = {
        "pattern_type": "NEGATION",
        "clauses": ["it is raining"]
    }
    assert eg.compose([nested_neg], "ATTITUDE") == "I believe that not it is raining"
    
    # Level 4: Deeply nested
    deep = {
        "pattern_type": "ATTITUDE",
        "clauses": [
            {
                "pattern_type": "NEGATION",
                "clauses": [
                    {
                        "pattern_type": "CONJUNCTION",
                        "clauses": ["the food is gone", "the well is dry"]
                    }
                ]
            }
        ]
    }
    # "I believe that not the food is gone and the well is dry"
    result = eg.compose(deep["clauses"], deep["pattern_type"])
    assert "I believe that not the food is gone and the well is dry" in result

def test_grammar_discovery():
    rng = random.Random(42)
    eg = EmergentGrammar(rng)
    
    # Add utterances with "I believe"
    for _ in range(10):
        eg.record_utterance("I believe the sun is hot")
    
    eg.record_utterance("I think it might rain")
    eg.record_utterance("I think it might snow")
    
    eg.discover_patterns()
    assert "ATTITUDE" in eg.rules
    assert eg.rules["ATTITUDE"].confidence > 0.1
