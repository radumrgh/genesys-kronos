from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ParsedIntent:
    """Parsed intent from a natural language utterance."""

    intent_type: str  # trade, alliance, request_help, inform, question, greeting
    sender_id: str = ""
    target_id: Optional[str] = None
    items: List[Tuple[str, int]] = field(default_factory=list)
    action: Optional[str] = None
    target_structure: Optional[str] = None
    reason: Optional[str] = None
    raw_text: str = ""


class SymbolicNLGenerator:
    """Template-based natural language generator for agents.

    Generates English utterances from agent state and intentions.
    No LLMs — pure symbolic templates with slot filling.

    Phase 35: Supports generation from lexicon tokens + grammar patterns.
    """

    TEMPLATES = {
        "observation": [
            "I see {count} {object}(s) {direction}.",
            "There is {object} {direction} from here.",
            "I notice {object} nearby.",
        ],
        "intention": [
            "I want to {action} {target} for {reason}.",
            "My goal is to {action} {target}.",
            "I plan to {action} {target} because {reason}.",
        ],
        "request_trade": [
            "Can you give me {item_want}? I have {item_offer} to trade.",
            "I need {item_want}. I can offer {item_offer} in exchange.",
            "Trade: my {item_offer} for your {item_want}.",
        ],
        "request_alliance": [
            "Will you help me build {structure}? I can bring {material}.",
            "Let's build {structure} together. I have {material}.",
            "I propose we construct {structure}. I will contribute {material}.",
        ],
        "offer_help": [
            "I can help you {action}.",
            "Do you need assistance with {action}?",
            "I am available to help with {action}.",
        ],
        "inventory_announce": [
            "I have {item_count} {item}(s).",
            "My inventory: {item_count} {item}.",
        ],
        "greeting": [
            "Hello {target}.",
            "Greetings, {target}.",
            "Well met, {target}.",
        ],
        "farewell": [
            "Farewell.",
            "Until next time.",
            "I must go now.",
        ],
        "question": [
            "Do you know where to find {target}?",
            "Where is {target}?",
            "Have you seen {target}?",
        ],
        "response_yes": [
            "Yes, I agree.",
            "That sounds good.",
            "I accept.",
        ],
        "response_no": [
            "No, I cannot.",
            "I decline.",
            "That is not possible for me.",
        ],
        "emote_happy": [
            "*smiles*",
            "*nods enthusiastically*",
        ],
        "emote_sad": [
            "*looks down*",
            "*sighs*",
        ],
    }

    def __init__(self, agent_id: str, seed: int = 42):
        self.agent_id = agent_id
        self._rng = random.Random(seed)

    def generate(
        self,
        intent_type: str,
        slots: Optional[Dict[str, str]] = None,
    ) -> str:
        """Generate an utterance from intent type and slot values."""
        templates = self.TEMPLATES.get(intent_type)
        if not templates:
            return f"[Unknown intent: {intent_type}]"

        template = self._rng.choice(templates)
        slots = slots or {}
        try:
            return template.format(**slots)
        except KeyError as e:
            # Fallback if a slot is missing
            return template.replace("{", "[").replace("}", "]")

    def observe(
        self, object_name: str, count: int = 1, direction: str = "nearby"
    ) -> str:
        return self.generate(
            "observation",
            {"object": object_name, "count": str(count), "direction": direction},
        )

    def intend(self, action: str, target: str, reason: str = "...") -> str:
        return self.generate(
            "intention",
            {"action": action, "target": target, "reason": reason},
        )

    def propose_trade(
        self, want: str, offer: str, want_qty: int = 1, offer_qty: int = 1
    ) -> str:
        return self.generate(
            "request_trade",
            {
                "item_want": f"{want_qty} {want}",
                "item_offer": f"{offer_qty} {offer}",
            },
        )

    def propose_alliance(self, structure: str, material: str) -> str:
        return self.generate(
            "request_alliance",
            {"structure": structure, "material": material},
        )

    def greet(self, target: str = "friend") -> str:
        return self.generate("greeting", {"target": target})

    # Phase 35: Generate from lexicon tokens
    def generate_from_tokens(
        self, tokens: list[dict[str, str]], grammar: str = "simple"
    ) -> str:
        """Compose an utterance from agent-generated tokens.

        Each token is a dict with 's', 'p', 'o' keys from the lexicon.
        Grammar patterns assemble tokens into coherent sentences.
        """
        if not tokens:
            return "[no message]"

        parts: list[str] = []
        for token in tokens:
            subj = token.get("s", "something")
            pred = token.get("p", "is")
            obj = token.get("o", "unknown")

            if grammar == "simple":
                parts.append(f"{subj} {pred} {obj}")
            elif grammar == "statement":
                parts.append(f"I know that {subj} {pred} {obj}.")
            elif grammar == "question":
                parts.append(f"Do you think {subj} {pred} {obj}?")
            else:
                parts.append(f"{subj} {pred} {obj}")

        return " ".join(parts)


class TokenParser:
    """Phase 35: Parse agent-generated tokens into structured meaning.

    Replaces SimpleNLParser for token-based communication. Looks up
    tokens in the listener's lexicon and extracts S/P/O components.
    """

    def parse_token(self, token: str, listener_lexicon: dict) -> dict[str, str] | None:
        """Parse a single token into S/P/O using the listener's lexicon.

        Returns {"s": ..., "p": ..., "o": ...} or None if unknown.
        """
        if token in listener_lexicon:
            comp = listener_lexicon[token]
            if isinstance(comp, dict) and "s" in comp:
                return {
                    "s": comp.get("s", ""),
                    "p": comp.get("p", "is"),
                    "o": comp.get("o", ""),
                }
        return None

    def parse_tokens(
        self, tokens: list[str], listener_lexicon: dict
    ) -> list[dict[str, str]]:
        """Parse multiple tokens, returning known ones."""
        results = []
        for token in tokens:
            parsed = self.parse_token(token, listener_lexicon)
            if parsed:
                results.append(parsed)
        return results

    def infer_belief_from_token(
        self, token: str, listener_lexicon: dict, speaker_id: str = ""
    ) -> dict[str, Any] | None:
        """Infer a belief record from a parsed token.

        Returns a dict suitable for BeliefRevisionEngine.observe().
        """
        parsed = self.parse_token(token, listener_lexicon)
        if not parsed:
            return None

        return {
            "subject": parsed["s"],
            "predicate": parsed["p"],
            "object": parsed["o"],
            "confidence": 0.6,
            "source_agent_id": speaker_id,
        }


class SimpleNLParser:
    """Simple rule-based parser for agent utterances.

    Extracts structured intents from template-based language.
    """

    PATTERNS = {
        "trade": [
            r"(?:trade|exchange|give me|i need)\s+(?P<want>[^.]+?)(?:\s+for\s+|\s+in exchange for\s+)(?P<offer>[^.]+)",
            r"my\s+(?P<offer>[^.]+?)\s+for your\s+(?P<want>[^.]+)",
        ],
        "alliance": [
            r"(?:help me|let's|we should)\s+(?:build|construct|make)\s+(?P<structure>[^.]+)",
            r"build\s+(?P<structure>[^.]+)\s+together",
        ],
        "request_help": [
            r"(?:help|assist)\s+(?:me\s+)?(?:with\s+)?(?P<action>[^.?]+)",
            r"(?:do you need|can you)\s+(?P<action>[^.?]+)",
        ],
        "inform_inventory": [
            r"i have\s+(?P<count>\d+)\s+(?P<item>[^.]+)",
            r"my inventory[:\s]+(?P<count>\d+)\s+(?P<item>[^.]+)",
        ],
        "question": [
            r"(?:where is|do you know where|have you seen)\s+(?P<target>[^.?]+)",
            r"where\s+(?:to find|is)\s+(?P<target>[^.?]+)",
        ],
        "greeting": [
            r"^(hello|greetings|well met|hi)\b",
        ],
        "response_yes": [
            r"\b(yes|agree|accept|sounds good)\b",
        ],
        "response_no": [
            r"\b(no|decline|cannot|not possible)\b",
        ],
    }

    def parse(self, text: str, sender_id: str = "") -> ParsedIntent:
        """Parse text into a structured intent."""
        text_lower = text.lower().strip()

        for intent_type, patterns in self.PATTERNS.items():
            for pattern in patterns:
                match = re.search(pattern, text_lower)
                if match:
                    return self._build_intent(intent_type, match, sender_id, text)

        # Default: unknown intent
        return ParsedIntent(
            intent_type="unknown",
            sender_id=sender_id,
            raw_text=text,
        )

    def _build_intent(
        self,
        intent_type: str,
        match: re.Match,
        sender_id: str,
        raw_text: str,
    ) -> ParsedIntent:
        groups = match.groupdict()

        intent = ParsedIntent(
            intent_type=intent_type,
            sender_id=sender_id,
            raw_text=raw_text,
        )

        if intent_type == "trade":
            want = groups.get("want", "").strip()
            offer = groups.get("offer", "").strip()
            intent.items = [(want, 1), (offer, 1)]

        elif intent_type == "alliance":
            intent.target_structure = groups.get("structure", "").strip()

        elif intent_type == "request_help":
            intent.action = groups.get("action", "").strip()

        elif intent_type == "inform_inventory":
            count = int(groups.get("count", "1"))
            item = groups.get("item", "").strip()
            intent.items = [(item, count)]

        elif intent_type == "question":
            intent.action = "find"
            intent.target_structure = groups.get("target", "").strip()

        return intent


__all__ = [
    "SymbolicNLGenerator",
    "SimpleNLParser",
    "ParsedIntent",
    "TokenParser",
]
