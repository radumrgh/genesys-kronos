from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from village_sim.agents import AgentState


# Phase 35: Type signatures for compositional validation
TYPE_AGENT = "AGENT"
TYPE_LOCATION = "LOCATION"
TYPE_RESOURCE = "RESOURCE"
TYPE_STATE = "STATE"
TYPE_ACTION = "ACTION"
TYPE_RELATION = "RELATION"

# Base atoms with type signatures
SUBJECT_ATOMS = {
    "food": ("food", TYPE_RESOURCE),
    "wood": ("wood", TYPE_RESOURCE),
    "coins": ("coins", TYPE_RESOURCE),
    "water": ("water", TYPE_RESOURCE),
    "field": ("field", TYPE_LOCATION),
    "forest": ("forest", TYPE_LOCATION),
    "tavern": ("tavern", TYPE_LOCATION),
    "house": ("house", TYPE_LOCATION),
    "well": ("well", TYPE_LOCATION),
    "agent": ("agent", TYPE_AGENT),
    "night": ("night", TYPE_STATE),
    "day": ("day", TYPE_STATE),
}

PREDICATE_ATOMS = {
    "is": ("is", TYPE_RELATION),
    "has": ("has", TYPE_RELATION),
    "causes": ("causes", TYPE_RELATION),
    "brings": ("brings", TYPE_RELATION),
    "near": ("near", TYPE_RELATION),
    "safe": ("safe", TYPE_STATE),
    "dangerous": ("dangerous", TYPE_STATE),
    "abundance": ("abundance", TYPE_STATE),
    "scarcity": ("scarcity", TYPE_STATE),
    "trustworthy": ("trustworthy", TYPE_STATE),
    "untrustworthy": ("untrustworthy", TYPE_STATE),
    "divine": ("divine", TYPE_STATE),
    "damnation": ("damnation", TYPE_STATE),
}

OBJECT_ATOMS = {
    "safe": ("safe", TYPE_STATE),
    "dangerous": ("dangerous", TYPE_STATE),
    "abundance": ("abundance", TYPE_STATE),
    "scarcity": ("scarcity", TYPE_STATE),
    "divine": ("divine", TYPE_STATE),
    "damnation": ("damnation", TYPE_STATE),
    "stability": ("stability", TYPE_STATE),
    "hunger": ("hunger", TYPE_STATE),
    "death": ("death", TYPE_STATE),
    "life": ("life", TYPE_STATE),
    "home": ("home", TYPE_LOCATION),
    "warmth": ("warmth", TYPE_STATE),
    "cold": ("cold", TYPE_STATE),
}


@dataclass
class GeneratedToken:
    token: str
    components: dict[str, str]
    origin: str
    confidence: float = 0.5


class CompositionalTokenGenerator:
    """Level 5/35: Semantic token generation for Proto-AGI.

    Generates meaningful tokens from agent experience, not hash-based.
    Supports composition, hypothesis formation, and pattern learning.

    Phase 35: Grounded atoms from beliefs + sensory field, type-checked
    composition, and bidirectional talk integration.
    """

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    # ------------------------------------------------------------------
    # Phase 35: Grounding from agent state
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_grounded_atoms(
        agent: AgentState,
    ) -> dict[str, dict[str, tuple[str, str]]]:
        """Extract candidate atoms from agent beliefs and sensory field.

        Returns dict of {category: {label: (value, type)}}
        """
        atoms: dict[str, dict[str, tuple[str, str]]] = {
            "subjects": dict(SUBJECT_ATOMS),
            "predicates": dict(PREDICATE_ATOMS),
            "objects": dict(OBJECT_ATOMS),
        }

        # Phase 35: Ground subjects from beliefs
        if hasattr(agent, "beliefs") and agent.beliefs:
            for (subj, pred, obj), belief in agent.beliefs.items():
                if hasattr(belief, "confidence") and belief.confidence > 0.3:
                    atoms["subjects"][subj] = (
                        subj,
                        TYPE_LOCATION
                        if subj
                        in {"field", "forest", "tavern", "house", "well", "home"}
                        else TYPE_AGENT
                        if subj.startswith("agent_")
                        else TYPE_RESOURCE,
                    )
                    atoms["objects"][obj] = (obj, TYPE_STATE)

        # Ground from sensory field
        sensory = getattr(agent, "sensory_field", None)
        if sensory is not None and hasattr(sensory, "grid") and sensory.grid:
            for row in sensory.grid:
                for cell in row:
                    if hasattr(cell, "terrain") and cell.terrain:
                        terrain = str(cell.terrain)
                        atoms["subjects"][terrain] = (terrain, TYPE_LOCATION)
                    if hasattr(cell, "resources") and cell.resources:
                        for res in cell.resources:
                            atoms["subjects"][res] = (res, TYPE_RESOURCE)

        # Ground nearby agent names from trust/attachment
        for other_id in set(list(agent.trust.keys()) + list(agent.attachment.keys())):
            atoms["subjects"][other_id] = (other_id, TYPE_AGENT)

        return atoms

    @staticmethod
    def _type_check_composition(
        subject_type: str, predicate_type: str, object_type: str
    ) -> bool:
        """Phase 35: Validate type compatibility for composition.

        Simple grammar: subject (AGENT/LOCATION/RESOURCE) + predicate (RELATION)
        + object (STATE/LOCATION/RESOURCE) is valid.
        """
        if predicate_type != TYPE_RELATION:
            return False
        # Any entity can have a state
        if object_type == TYPE_STATE:
            return True
        # Locations can relate to locations (near)
        if subject_type == TYPE_LOCATION and object_type == TYPE_LOCATION:
            return True
        # Resources can relate to resources
        if subject_type == TYPE_RESOURCE and object_type == TYPE_RESOURCE:
            return True
        return False

    def generate_token(
        self,
        agent: AgentState,
        subject: str,
        predicate: str,
        object_value: str,
        force_new: bool = False,
    ) -> Optional[GeneratedToken]:
        """Main entry point for token generation."""

        components = {"s": subject, "p": predicate, "o": object_value}

        existing_token = self._find_existing_token(agent, components)
        if existing_token and not force_new:
            return existing_token

        composed = self._try_compose(agent, subject, predicate, object_value)
        if composed:
            return composed

        if agent.curiosity > 0.3 or force_new:
            return self._create_semantic_token(agent, subject, predicate, object_value)

        return None

    def _find_existing_token(
        self, agent: AgentState, components: dict[str, str]
    ) -> Optional[GeneratedToken]:
        """Find if agent already has a token for these exact components."""
        for token, comp in agent.lexicon.items():
            if comp == components:
                return GeneratedToken(
                    token=token,
                    components=components,
                    origin="existing",
                    confidence=0.9,
                )
        return None

    def _find_atomic_tokens(
        self, agent: AgentState, subject: str, object_value: str
    ) -> tuple[Optional[str], Optional[str]]:
        """Find atomic tokens for subject and object for composition."""
        sub_token = None
        obj_token = None

        for token, comp in agent.lexicon.items():
            if (
                comp.get("s") == subject
                and comp.get("p") is None
                and comp.get("o") is None
            ):
                if sub_token is None:
                    sub_token = token
            if (
                comp.get("o") == object_value
                and comp.get("p") is None
                and comp.get("s") is None
            ):
                if obj_token is None:
                    obj_token = token

        return sub_token, obj_token

    def _try_compose(
        self, agent: AgentState, subject: str, predicate: str, object_value: str
    ) -> Optional[GeneratedToken]:
        """Try to compose token from atomic tokens with type checking."""
        # Phase 35: Type-check composition
        grounded = self._resolve_grounded_atoms(agent)
        sub_info = grounded["subjects"].get(subject, (subject, TYPE_LOCATION))
        pred_info = grounded["predicates"].get(predicate, (predicate, TYPE_RELATION))
        obj_info = grounded["objects"].get(object_value, (object_value, TYPE_STATE))

        if not self._type_check_composition(sub_info[1], pred_info[1], obj_info[1]):
            return None

        sub_token, obj_token = self._find_atomic_tokens(agent, subject, object_value)

        if sub_token and obj_token:
            short_sub = sub_token.replace("tok-", "")
            short_obj = obj_token.replace("tok-", "")[:4]
            composed_key = f"tok-{short_sub}-{short_obj}"

            if composed_key not in agent.lexicon:
                agent.lexicon[composed_key] = {
                    "s": subject,
                    "p": predicate,
                    "o": object_value,
                }
                return GeneratedToken(
                    token=composed_key,
                    components={"s": subject, "p": predicate, "o": object_value},
                    origin="composed",
                    confidence=0.75,
                )

        if sub_token and predicate in PREDICATE_ATOMS:
            pred_short = predicate[:3]
            composed_key = f"tok-{sub_token.replace('tok-', '')}-{pred_short}"

            if composed_key not in agent.lexicon:
                agent.lexicon[composed_key] = {
                    "s": subject,
                    "p": predicate,
                    "o": object_value,
                }
                return GeneratedToken(
                    token=composed_key,
                    components={"s": subject, "p": predicate, "o": object_value},
                    origin="composed_pred",
                    confidence=0.65,
                )

        return None

    def _create_semantic_token(
        self, agent: AgentState, subject: str, predicate: str, object_value: str
    ) -> GeneratedToken:
        """Create a semantic token based on meaning, not hash."""

        short_subject = self._semantic_abbrev(subject)
        short_predicate = predicate[:4]
        short_object = self._semantic_abbrev(object_value)

        token = f"tok-{short_subject}-{short_predicate}-{short_object}"

        i = 1
        while token in agent.lexicon:
            token = f"tok-{short_subject}-{short_predicate}-{short_object}{i}"
            i += 1

        components = {"s": subject, "p": predicate, "o": object_value}
        agent.lexicon[token] = components

        return GeneratedToken(
            token=token, components=components, origin="generated", confidence=0.55
        )

    def _semantic_abbrev(self, word: str) -> str:
        """Get semantic abbreviation for word."""
        vowels = "aeiou"
        cleaned = "".join(c for c in word.lower() if c not in vowels)

        if len(cleaned) >= 3:
            return cleaned[:3]

        if len(word) >= 3:
            return word[:3]

        return word[:2] + "x"

    def generate_grounded_token(
        self, agent: AgentState, context: str = "talk"
    ) -> Optional[GeneratedToken]:
        """Phase 35: Generate a token grounded in agent's current state.

        Instead of fixed dictionaries, atoms come from beliefs, sensory
        field, and social context.
        """
        grounded = self._resolve_grounded_atoms(agent)

        if not grounded["subjects"] or not grounded["predicates"]:
            return None

        # Pick a subject based on attention focus or top belief
        subjects = list(grounded["subjects"].keys())
        if agent.attention_focus:
            # Prefer subjects matching attention
            matched = [
                s
                for s in subjects
                if any(
                    af.lower() in s.lower() or s.lower() in af.lower()
                    for af in agent.attention_focus
                )
            ]
            if matched:
                subjects = matched

        subject = self.rng.choice(subjects)
        predicate = self.rng.choice(list(grounded["predicates"].keys()))

        # Pick an object compatible with type checking
        objects = list(grounded["objects"].keys())
        sub_type = grounded["subjects"].get(subject, (subject, TYPE_LOCATION))[1]
        pred_type = grounded["predicates"].get(predicate, (predicate, TYPE_RELATION))[1]
        valid_objects = [
            obj
            for obj in objects
            if self._type_check_composition(
                sub_type, pred_type, grounded["objects"].get(obj, (obj, TYPE_STATE))[1]
            )
        ]
        if valid_objects:
            object_value = self.rng.choice(valid_objects)
        else:
            object_value = self.rng.choice(objects)

        return self.generate_token(agent, subject, predicate, object_value)

    def generate_from_pattern(
        self, agent: AgentState, pattern_type: str, context: dict
    ) -> Optional[GeneratedToken]:
        """Generate token from detected pattern in experience."""

        if pattern_type == "location_danger":
            location = context.get("location", "unknown")
            outcome = "dangerous" if context.get("bad_outcome") else "safe"
            return self.generate_token(agent, location, "is", outcome, force_new=True)

        if pattern_type == "resource_pattern":
            resource = context.get("resource", "food")
            state = context.get("state", "abundance")
            return self.generate_token(agent, resource, "has", state, force_new=True)

        if pattern_type == "agent_behavior":
            agent_id = context.get("agent_id", "unknown")
            behavior = context.get("behavior", "unknown")
            return self.generate_token(
                agent, agent_id, "behaves", behavior, force_new=True
            )

        if pattern_type == "temporal_pattern":
            time_period = "night" if context.get("is_night") else "day"
            effect = context.get("effect", "neutral")
            return self.generate_token(
                agent, time_period, "causes", effect, force_new=True
            )

        return None

    def extract_atomic_tokens(self, agent: AgentState) -> dict[str, list[str]]:
        """Extract atomic tokens organized by component type."""
        atoms = {"subjects": [], "predicates": [], "objects": []}

        for token, comp in agent.lexicon.items():
            if comp.get("s") and not comp.get("p") and not comp.get("o"):
                atoms["subjects"].append(token)
            if comp.get("o") and not comp.get("p") and not comp.get("s"):
                atoms["objects"].append(token)
            if comp.get("p"):
                atoms["predicates"].append(token)

        return atoms

    def count_composable_pairs(self, agent: AgentState) -> int:
        """Count how many new compositions are possible."""
        atoms = self.extract_atomic_tokens(agent)
        return len(atoms["subjects"]) * len(atoms["objects"])


class HypothesisTokenBuilder:
    """Generates tokens from hypotheses formed by agents."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def build_hypothesis_token(
        self, agent: AgentState, hypothesis: str, evidence: list
    ) -> Optional[GeneratedToken]:
        """Create token for a hypothesis with supporting evidence."""

        if len(evidence) < 2:
            return None

        parts = hypothesis.split(" ")
        if len(parts) < 3:
            return None

        subject = self._normalize_word(parts[0])
        predicate = self._normalize_word(parts[1])
        object_value = self._normalize_word(parts[-1])

        generator = CompositionalTokenGenerator(self.rng)
        return generator.generate_token(
            agent, subject, predicate, object_value, force_new=True
        )

    def _normalize_word(self, word: str) -> str:
        """Normalize word for token generation."""
        return word.lower().strip(".,!?")

    def build_correlation_token(
        self,
        agent: AgentState,
        event_a_type: str,
        event_b_type: str,
        correlation: float,
    ) -> Optional[GeneratedToken]:
        """Create token for correlated events."""

        if correlation < 0.6:
            return None

        subject = event_a_type.replace("action_", "")
        predicate = "leads_to"
        object_value = event_b_type.replace("action_", "")

        generator = CompositionalTokenGenerator(self.rng)
        return generator.generate_token(
            agent, subject, predicate, object_value, force_new=True
        )
