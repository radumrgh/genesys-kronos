from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GrammarRule:
    """A discovered grammatical pattern."""
    pattern_type: str  # e.g., "CONDITIONAL", "CONJUNCTION", "NEGATION"
    template: str      # e.g., "if {clause_a} then {clause_b}"
    usage_count: int = 1
    confidence: float = 0.5


class EmergentGrammar:
    """Manages an agent's discovered grammar rules and composition."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.rules: dict[str, GrammarRule] = {}
        self.recent_utterances: list[str] = []

        # Seed with a basic, low-confidence rule to start
        self.rules["CONJUNCTION"] = GrammarRule(
            pattern_type="CONJUNCTION",
            template="{clause_a} and {clause_b}",
            usage_count=1,
            confidence=0.1
        )

    def record_utterance(self, utterance: str) -> None:
        """Record an utterance for later pattern discovery."""
        self.recent_utterances.append(utterance)
        if len(self.recent_utterances) > 50:
            self.recent_utterances.pop(0)

    def discover_patterns(self) -> list[GrammarRule]:
        """Analyze recent utterances to discover new grammar rules."""
        if len(self.recent_utterances) < 10:
            return []

        discovered = []

        # Simple heuristic pattern discovery
        conjunctions = sum(1 for u in self.recent_utterances if " and " in u)
        conditionals = sum(1 for u in self.recent_utterances if "if " in u and " then " in u)
        negations = sum(1 for u in self.recent_utterances if "not " in u)

        if conjunctions > 2:
            rule = self._reinforce_or_create("CONJUNCTION", "{clause_a} and {clause_b}")
            if rule: discovered.append(rule)

        if conditionals > 1:
            rule = self._reinforce_or_create("CONDITIONAL", "if {clause_a} then {clause_b}")
            if rule: discovered.append(rule)
            
        if negations > 2:
            rule = self._reinforce_or_create("NEGATION", "not {clause_a}")
            if rule: discovered.append(rule)

        # Clear history after processing to avoid duplicate discoveries
        self.recent_utterances.clear()
        
        return discovered

    def _reinforce_or_create(self, pattern_type: str, template: str) -> Optional[GrammarRule]:
        """Reinforce existing rule or create a new one."""
        if pattern_type in self.rules:
            self.rules[pattern_type].usage_count += 1
            self.rules[pattern_type].confidence = min(1.0, self.rules[pattern_type].confidence + 0.1)
            return None
        else:
            rule = GrammarRule(pattern_type=pattern_type, template=template, confidence=0.3)
            self.rules[pattern_type] = rule
            return rule

    def compose(self, clauses: list[str], pattern_type: str) -> Optional[str]:
        """Compose multiple clauses using a known grammar rule."""
        rule = self.rules.get(pattern_type)
        if not rule or rule.confidence < 0.2:
            return None

        try:
            if pattern_type in ("CONJUNCTION", "CONDITIONAL") and len(clauses) >= 2:
                return rule.template.format(clause_a=clauses[0], clause_b=clauses[1])
            elif pattern_type == "NEGATION" and len(clauses) >= 1:
                return rule.template.format(clause_a=clauses[0])
        except KeyError:
            return None
            
        return None

    def state_dict(self) -> dict:
        return {
            "rules": {
                name: {
                    "pattern_type": rule.pattern_type,
                    "template": rule.template,
                    "usage_count": rule.usage_count,
                    "confidence": rule.confidence
                } for name, rule in self.rules.items()
            }
        }

    def load_state_dict(self, state: dict) -> None:
        if "rules" in state:
            for name, rule_data in state["rules"].items():
                self.rules[name] = GrammarRule(
                    pattern_type=rule_data["pattern_type"],
                    template=rule_data["template"],
                    usage_count=rule_data["usage_count"],
                    confidence=rule_data["confidence"]
                )
