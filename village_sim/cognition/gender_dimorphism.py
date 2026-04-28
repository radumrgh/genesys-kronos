from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GenderDimorphismConfig:
    """Configuration for gender-based behavioral dimorphism and sexual selection."""

    # Behavioral modifiers per gender (context -> {stat: delta})
    FEMALE_FEAR_MODIFIER: float = -0.05
    FEMALE_CALM_MODIFIER: float = 0.05
    FEMALE_CURIOSITY_MODIFIER: float = 0.03
    MALE_FEAR_MODIFIER: float = 0.03
    MALE_CALM_MODIFIER: float = -0.03
    MALE_CURIOSITY_MODIFIER: float = -0.02

    # Reproduction cost asymmetry (female bears higher biological cost)
    FEMALE_REPRO_HEALTH_COST: float = 0.15
    MALE_REPRO_HEALTH_COST: float = 0.05
    FEMALE_REPRO_ENERGY_COST: float = 0.12
    MALE_REPRO_ENERGY_COST: float = 0.08

    # Sexual selection weights (what makes an agent attractive as a partner)
    SELECTION_ROLE_PRESTIGE_WEIGHT: float = 0.25
    SELECTION_CURIOSITY_WEIGHT: float = 0.20
    SELECTION_ENERGY_WEIGHT: float = 0.20
    SELECTION_TRUST_WEIGHT: float = 0.20
    SELECTION_ATTACHMENT_WEIGHT: float = 0.15

    # Role prestige scores for sexual selection
    ROLE_PRESTIGE: dict[str, float] = (
        None  # Set in post_init via default factory workaround
    )

    def __post_init__(self):
        # Frozen dataclass workaround — we set ROLE_PRESTIGE via object.__setattr__
        object.__setattr__(self, "ROLE_PRESTIGE", GENDER_ROLE_PRESTIGE)


GENDER_ROLE_PRESTIGE: dict[str, float] = {
    "elder": 1.0,
    "guard": 0.75,
    "artisan": 0.70,
    "explorer": 0.65,
    "farmer": 0.55,
    "woodcutter": 0.50,
    "scholar": 0.80,
    "healer": 0.75,
    "balanced": 0.45,
    "skeptic": 0.40,
    "gossip_prone": 0.30,
    "risk_averse": 0.35,
    "social_glue": 0.50,
    "conformist": 0.40,
}

# Module-level default config
GENDER_CONFIG = GenderDimorphismConfig()


def get_role_prestige(role: str) -> float:
    return GENDER_ROLE_PRESTIGE.get(role, 0.45)


def apply_behavior_modifiers(agent) -> dict[str, float]:
    """Return delta modifiers for agent emotions/traits based on gender.

    These are applied per-tick as subtle biases, not hard overrides.
    """
    gender = getattr(agent, "gender", "male")
    if gender == "female":
        return {
            "fear": GENDER_CONFIG.FEMALE_FEAR_MODIFIER,
            "calm": GENDER_CONFIG.FEMALE_CALM_MODIFIER,
            "curiosity": GENDER_CONFIG.FEMALE_CURIOSITY_MODIFIER,
        }
    return {
        "fear": GENDER_CONFIG.MALE_FEAR_MODIFIER,
        "calm": GENDER_CONFIG.MALE_CALM_MODIFIER,
        "curiosity": GENDER_CONFIG.MALE_CURIOSITY_MODIFIER,
    }


def get_reproduction_health_cost(gender: str) -> float:
    if gender == "female":
        return GENDER_CONFIG.FEMALE_REPRO_HEALTH_COST
    return GENDER_CONFIG.MALE_REPRO_HEALTH_COST


def get_reproduction_energy_cost(gender: str) -> float:
    if gender == "female":
        return GENDER_CONFIG.FEMALE_REPRO_ENERGY_COST
    return GENDER_CONFIG.MALE_REPRO_ENERGY_COST


def compute_partner_attractiveness(agent, candidate) -> float:
    """Sexual selection scoring: how attractive is `candidate` to `agent`?

    Incorporates role prestige, curiosity (proxy for genetic fitness),
    energy (vitality), and existing social bond.
    """
    prestige = get_role_prestige(candidate.role)
    curiosity_score = candidate.curiosity
    energy_score = candidate.energy
    trust_score = agent.trust_of(candidate.agent_id)
    attachment_score = agent.attachment_of(candidate.agent_id)

    score = (
        prestige * GENDER_CONFIG.SELECTION_ROLE_PRESTIGE_WEIGHT
        + curiosity_score * GENDER_CONFIG.SELECTION_CURIOSITY_WEIGHT
        + energy_score * GENDER_CONFIG.SELECTION_ENERGY_WEIGHT
        + trust_score * GENDER_CONFIG.SELECTION_TRUST_WEIGHT
        + attachment_score * GENDER_CONFIG.SELECTION_ATTACHMENT_WEIGHT
    )
    return score


def get_gender_complementarity(agent, candidate) -> bool:
    """Return True if genders are complementary for reproduction."""
    agent_gender = getattr(agent, "gender", "male")
    candidate_gender = getattr(candidate, "gender", "male")
    return agent_gender != candidate_gender


def apply_gender_dimorphism_passive(agent) -> None:
    """Apply subtle passive gender modifiers to an agent's biological state.

    Called during the agent's tick init to model baseline dimorphism.
    """
    modifiers = apply_behavior_modifiers(agent)
    # Apply tiny deltas, but clamp afterward
    agent.fear = max(0.0, min(1.0, agent.fear + modifiers["fear"] * 0.01))
    agent.calm = max(0.0, min(1.0, agent.calm + modifiers["calm"] * 0.01))
    agent.curiosity = max(
        0.0, min(1.0, agent.curiosity + modifiers["curiosity"] * 0.01)
    )


class GenderDimorphismEngine:
    """Central engine for gender-based dynamics in the simulation.

    Tracks gender ratios, sexual selection pressures, and family structures.
    """

    def __init__(self):
        self.mate_edges: list[tuple[str, str, int]] = []  # (male_id, female_id, tick)

    def record_mating(self, agent1_id: str, agent2_id: str, tick: int) -> None:
        self.mate_edges.append((agent1_id, agent2_id, tick))

    def get_mates(self, agent_id: str) -> list[str]:
        """Return all agents that have mated with this agent."""
        mates = []
        for a1, a2, _tick in self.mate_edges:
            if a1 == agent_id:
                mates.append(a2)
            elif a2 == agent_id:
                mates.append(a1)
        return mates

    def compute_gender_ratio(self, agents: list) -> dict[str, float]:
        living = [a for a in agents if getattr(a, "is_alive", True)]
        if not living:
            return {"male": 0.5, "female": 0.5}
        male_count = sum(1 for a in living if getattr(a, "gender", "male") == "male")
        female_count = len(living) - male_count
        total = len(living)
        return {
            "male": male_count / total,
            "female": female_count / total,
        }

    def state_dict(self) -> dict:
        return {
            "mate_edges": self.mate_edges,
        }

    def load_state_dict(self, state: dict) -> None:
        self.mate_edges = state.get("mate_edges", [])
