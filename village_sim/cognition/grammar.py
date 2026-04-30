from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GrammarRule:
    """A discovered grammatical pattern."""

    pattern_type: str  # e.g., "CONDITIONAL", "CONJUNCTION", "NEGATION", "ATTITUDE"
    template: (
        str  # e.g., "if {clause_a} then {clause_b}" or "I believe that {clause_a}"
    )
    usage_count: int = 1
    confidence: float = 0.5
    is_recursive: bool = False
    placeholders: list[str] = field(default_factory=lambda: ["clause_a", "clause_b"])


class EmergentGrammar:
    """Manages an agent's discovered grammar rules and composition."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.rules: dict[str, GrammarRule] = {}
        self.recent_utterances: list[str] = []

        # Seed with basic rules
        self.rules["CONJUNCTION"] = GrammarRule(
            pattern_type="CONJUNCTION",
            template="{clause_a} and {clause_b}",
            usage_count=1,
            confidence=0.1,
            is_recursive=True,
        )
        self.rules["ATTITUDE"] = GrammarRule(
            pattern_type="ATTITUDE",
            template="I believe that {clause_a}",
            usage_count=1,
            confidence=0.1,
            is_recursive=True,
            placeholders=["clause_a"],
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
        conditionals = sum(
            1 for u in self.recent_utterances if "if " in u and " then " in u
        )
        negations = sum(1 for u in self.recent_utterances if "not " in u)

        if conjunctions > 2:
            rule = self._reinforce_or_create("CONJUNCTION", "{clause_a} and {clause_b}")
            if rule:
                discovered.append(rule)

        if conditionals > 1:
            rule = self._reinforce_or_create(
                "CONDITIONAL", "if {clause_a} then {clause_b}"
            )
            if rule:
                discovered.append(rule)

        if negations > 2:
            rule = self._reinforce_or_create(
                "NEGATION",
                "not {clause_a}",
                placeholders=["clause_a"],
                is_recursive=True,
            )
            if rule:
                discovered.append(rule)

        # Attitude discovery (heuristics)
        attitudes = sum(
            1
            for u in self.recent_utterances
            if "i believe" in u.lower() or "i think" in u.lower()
        )
        if attitudes > 1:
            rule = self._reinforce_or_create(
                "ATTITUDE",
                "I believe that {clause_a}",
                placeholders=["clause_a"],
                is_recursive=True,
            )
            if rule:
                discovered.append(rule)

        # Clear history after processing to avoid duplicate discoveries
        self.recent_utterances.clear()

        return discovered

    def _reinforce_or_create(
        self,
        pattern_type: str,
        template: str,
        placeholders: list[str] = None,
        is_recursive: bool = False,
    ) -> Optional[GrammarRule]:
        """Reinforce existing rule or create a new one."""
        if pattern_type in self.rules:
            self.rules[pattern_type].usage_count += 1
            self.rules[pattern_type].confidence = min(
                1.0, self.rules[pattern_type].confidence + 0.1
            )
            return None
        else:
            rule = GrammarRule(
                pattern_type=pattern_type,
                template=template,
                confidence=0.3,
                placeholders=placeholders or ["clause_a", "clause_b"],
                is_recursive=is_recursive,
            )
            self.rules[pattern_type] = rule
            return rule

    def compose(
        self, clauses: list[str | dict], pattern_type: str, depth: int = 0
    ) -> Optional[str]:
        """Compose multiple clauses recursively using known grammar rules."""
        if depth > 3:  # Prevent infinite recursion
            return str(clauses[0]) if clauses else ""

        rule = self.rules.get(pattern_type)
        if not rule or rule.confidence < 0.1:
            return " ".join([str(c) for c in clauses])

        formatted_clauses = []
        for i, clause in enumerate(clauses):
            if (
                isinstance(clause, dict)
                and "pattern_type" in clause
                and "clauses" in clause
            ):
                # Recursive composition
                nested = self.compose(
                    clause["clauses"], clause["pattern_type"], depth + 1
                )
                formatted_clauses.append(nested)
            else:
                formatted_clauses.append(str(clause))

        try:
            kwargs = {
                p: formatted_clauses[i]
                for i, p in enumerate(rule.placeholders)
                if i < len(formatted_clauses)
            }
            return rule.template.format(**kwargs)
        except Exception:
            return " ".join(formatted_clauses)

    def state_dict(self) -> dict:
        return {
            "rules": {
                name: {
                    "pattern_type": rule.pattern_type,
                    "template": rule.template,
                    "usage_count": rule.usage_count,
                    "confidence": rule.confidence,
                }
                for name, rule in self.rules.items()
            }
        }

    def load_state_dict(self, state: dict) -> None:
        if "rules" in state:
            for name, rule_data in state["rules"].items():
                self.rules[name] = GrammarRule(
                    pattern_type=rule_data["pattern_type"],
                    template=rule_data["template"],
                    usage_count=rule_data["usage_count"],
                    confidence=rule_data["confidence"],
                )
