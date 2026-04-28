from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoleProfile:
    key: str
    label: str
    source_weight_observation: float
    source_weight_inference: float
    source_weight_rumor: float
    belief_decay_multiplier: float
    contradiction_tolerance: float
    investigate_bias: float
    talk_bias: float
    caution_bias: float
    rumor_spread_chance: float
    rumor_distortion_multiplier: float
    misclassification_multiplier: float
    majority_alignment: float
    productivity_multipliers: dict[str, float]
    # Gender dimorphism: bias toward male (positive) or female (negative) assignment
    # 0.0 = neutral, +0.5 = strongly male-biased, -0.5 = strongly female-biased
    gender_bias: float = 0.0


ROLE_PROFILES: dict[str, RoleProfile] = {
    "balanced": RoleProfile(
        key="balanced",
        label="Balanced",
        source_weight_observation=1.0,
        source_weight_inference=0.8,
        source_weight_rumor=0.55,
        belief_decay_multiplier=1.0,
        contradiction_tolerance=1.0,
        investigate_bias=0.0,
        talk_bias=0.0,
        caution_bias=0.0,
        rumor_spread_chance=0.58,
        rumor_distortion_multiplier=1.0,
        misclassification_multiplier=1.0,
        majority_alignment=0.0,
        productivity_multipliers={"food": 1.0, "wood": 1.0},
        gender_bias=0.0,
    ),
    "explorer": RoleProfile(
        key="explorer",
        label="Explorer",
        source_weight_observation=1.1,
        source_weight_inference=0.8,
        source_weight_rumor=0.42,
        belief_decay_multiplier=0.95,
        contradiction_tolerance=0.9,
        investigate_bias=0.26,
        talk_bias=-0.04,
        caution_bias=-0.10,
        rumor_spread_chance=0.45,
        rumor_distortion_multiplier=0.95,
        misclassification_multiplier=0.90,
        majority_alignment=-0.05,
        productivity_multipliers={"food": 0.8, "wood": 0.8},
        gender_bias=0.1,
    ),
    "skeptic": RoleProfile(
        key="skeptic",
        label="Skeptic",
        source_weight_observation=1.15,
        source_weight_inference=0.92,
        source_weight_rumor=0.30,
        belief_decay_multiplier=0.88,
        contradiction_tolerance=0.72,
        investigate_bias=0.08,
        talk_bias=-0.06,
        caution_bias=0.08,
        rumor_spread_chance=0.28,
        rumor_distortion_multiplier=0.85,
        misclassification_multiplier=0.92,
        majority_alignment=-0.18,
        productivity_multipliers={"food": 1.0, "wood": 1.0},
        gender_bias=0.0,
    ),
    "gossip_prone": RoleProfile(
        key="gossip_prone",
        label="Gossip Prone",
        source_weight_observation=0.90,
        source_weight_inference=0.74,
        source_weight_rumor=0.72,
        belief_decay_multiplier=1.08,
        contradiction_tolerance=1.18,
        investigate_bias=-0.04,
        talk_bias=0.28,
        caution_bias=-0.04,
        rumor_spread_chance=0.92,
        rumor_distortion_multiplier=1.28,
        misclassification_multiplier=1.05,
        majority_alignment=0.10,
        productivity_multipliers={"food": 0.85, "wood": 0.85},
        gender_bias=-0.15,
    ),
    "risk_averse": RoleProfile(
        key="risk_averse",
        label="Risk Averse",
        source_weight_observation=1.04,
        source_weight_inference=0.86,
        source_weight_rumor=0.58,
        belief_decay_multiplier=0.96,
        contradiction_tolerance=0.88,
        investigate_bias=-0.24,
        talk_bias=-0.02,
        caution_bias=0.26,
        rumor_spread_chance=0.40,
        rumor_distortion_multiplier=0.95,
        misclassification_multiplier=0.95,
        majority_alignment=0.02,
        productivity_multipliers={"food": 1.15, "wood": 1.15},  # Very careful gathering
        gender_bias=-0.1,
    ),
    "social_glue": RoleProfile(
        key="social_glue",
        label="Social Glue",
        source_weight_observation=0.94,
        source_weight_inference=0.78,
        source_weight_rumor=0.60,
        belief_decay_multiplier=1.00,
        contradiction_tolerance=1.05,
        investigate_bias=-0.05,
        talk_bias=0.24,
        caution_bias=-0.02,
        rumor_spread_chance=0.80,
        rumor_distortion_multiplier=0.92,
        misclassification_multiplier=1.0,
        majority_alignment=0.18,
        productivity_multipliers={"food": 0.9, "wood": 0.9},
        gender_bias=-0.2,
    ),
    "conformist": RoleProfile(
        key="conformist",
        label="Conformist",
        source_weight_observation=0.92,
        source_weight_inference=0.76,
        source_weight_rumor=0.64,
        belief_decay_multiplier=1.02,
        contradiction_tolerance=1.12,
        investigate_bias=-0.10,
        talk_bias=0.10,
        caution_bias=0.02,
        rumor_spread_chance=0.62,
        rumor_distortion_multiplier=1.02,
        misclassification_multiplier=1.03,
        majority_alignment=0.28,
        productivity_multipliers={"food": 1.0, "wood": 1.0},
        gender_bias=0.0,
    ),
    "farmer": RoleProfile(
        key="farmer",
        label="Farmer",
        source_weight_observation=1.05,
        source_weight_inference=0.75,
        source_weight_rumor=0.50,
        belief_decay_multiplier=1.0,
        contradiction_tolerance=1.0,
        investigate_bias=-0.10,
        talk_bias=0.0,
        caution_bias=0.0,
        rumor_spread_chance=0.50,
        rumor_distortion_multiplier=1.0,
        misclassification_multiplier=1.0,
        majority_alignment=0.05,
        productivity_multipliers={"food": 2.0, "wood": 0.8},
        gender_bias=-0.1,
    ),
    "woodcutter": RoleProfile(
        key="woodcutter",
        label="Woodcutter",
        source_weight_observation=1.05,
        source_weight_inference=0.75,
        source_weight_rumor=0.50,
        belief_decay_multiplier=1.0,
        contradiction_tolerance=1.0,
        investigate_bias=-0.10,
        talk_bias=0.0,
        caution_bias=0.0,
        rumor_spread_chance=0.50,
        rumor_distortion_multiplier=1.0,
        misclassification_multiplier=1.0,
        majority_alignment=0.05,
        productivity_multipliers={"food": 0.8, "wood": 2.0},
        gender_bias=0.2,
    ),
    "elder": RoleProfile(
        key="elder",
        label="Elder",
        source_weight_observation=1.2,
        source_weight_inference=1.1,
        source_weight_rumor=0.2,
        belief_decay_multiplier=0.7,
        contradiction_tolerance=0.5,
        investigate_bias=0.0,
        talk_bias=0.5,  # Talkative
        caution_bias=0.3,
        rumor_spread_chance=0.1,  # Careful with rumors
        rumor_distortion_multiplier=0.5,
        misclassification_multiplier=0.8,
        majority_alignment=0.2,
        productivity_multipliers={"food": 0.4, "wood": 0.4},
        gender_bias=0.1,
    ),
    "guard": RoleProfile(
        key="guard",
        label="Guard",
        source_weight_observation=1.2,
        source_weight_inference=0.9,
        source_weight_rumor=0.6,
        belief_decay_multiplier=0.9,
        contradiction_tolerance=0.6,
        investigate_bias=0.4,
        talk_bias=-0.1,
        caution_bias=0.2,
        rumor_spread_chance=0.4,
        rumor_distortion_multiplier=0.9,
        misclassification_multiplier=0.9,
        majority_alignment=0.4,  # Aligned with status quo
        productivity_multipliers={"food": 0.8, "wood": 0.8},
        gender_bias=0.3,
    ),
    "artisan": RoleProfile(
        key="artisan",
        label="Artisan",
        source_weight_observation=1.1,
        source_weight_inference=1.2,
        source_weight_rumor=0.4,
        belief_decay_multiplier=0.8,
        contradiction_tolerance=0.7,
        investigate_bias=0.2,
        talk_bias=0.1,
        caution_bias=0.1,
        rumor_spread_chance=0.3,
        rumor_distortion_multiplier=0.7,
        misclassification_multiplier=0.8,
        majority_alignment=0.1,
        productivity_multipliers={"food": 0.6, "wood": 1.5, "stone": 1.5},
        gender_bias=-0.05,
    ),
}

DEFAULT_ROLE_CYCLE = [
    "explorer",
    "farmer",
    "skeptic",
    "woodcutter",
    "gossip_prone",
    "risk_averse",
    "social_glue",
    "conformist",
    "balanced",
]


def get_role_profile(role_key: str) -> RoleProfile:
    return ROLE_PROFILES.get(role_key, ROLE_PROFILES["balanced"])
