from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MovementCoefficients:
    BELIEF_DANGER_WEIGHT: float = 0.55
    TAVERN_TRUST_WEIGHT: float = 0.04
    STIMULUS_CURIOSITY_WEIGHT: float = 0.70
    STIMULUS_INTENSITY_WEIGHT: float = 0.40
    STIMULUS_DANGER_PENALTY: float = 0.20
    STIMULUS_FEAR_PENALTY: float = 0.20


@dataclass(frozen=True)
class EmotionalCoefficients:
    DESPAIR_GROWTH_RATE: float = 0.08
    DESPAIR_RECOVERY_RATE: float = 0.12
    GRIEF_ON_DEATH: float = 0.60
    ANGER_ON_DISSONANCE: float = 0.20
    DISSONANCE_THRESHOLD: float = 0.30


@dataclass(frozen=True)
class SurvivalCoefficients:
    EAT_BASE_SCORE: float = 0.45
    EAT_DANGER_PENALTY: float = 0.35
    EAT_SHORTAGE_PENALTY: float = 0.12
    EAT_SOCIAL_BONUS: float = 0.06

    REST_BASE_SCORE: float = 0.40
    REST_DANGER_PENALTY: float = 0.40
    REST_ENERGY_RECOVERY_WEIGHT: float = 0.75
    REST_CONFLICT_PENALTY: float = 0.15
    REST_FEAR_PENALTY: float = 0.12
    REST_SOCIAL_SAFETY_BONUS: float = 0.08


@dataclass(frozen=True)
class SocialCoefficients:
    TALK_TRUST_BELIEF_WEIGHT: float = 0.45
    TALK_FEAR_RISK_WEIGHT: float = 0.12
    TALK_RESENTMENT_RISK_WEIGHT: float = 0.40
    TALK_CONFLICT_HISTORY_WEIGHT: float = 0.06
    TALK_TRUST_SOCIAL_WEIGHT: float = 0.38
    TALK_FAMILIARITY_SOCIAL_WEIGHT: float = 0.20
    TALK_ATTACHMENT_SOCIAL_WEIGHT: float = 0.18
    TALK_RESENTMENT_SOCIAL_PENALTY: float = 0.50
    TALK_CALM_BASE_WEIGHT: float = 0.85
    TALK_CURIOSITY_BASE_WEIGHT: float = 1.5
    TALK_SOCIAL_GLOBAL_MULTIPLIER: float = 0.85
    TALK_POSITIVE_HISTORY_WEIGHT: float = 0.25
    TALK_CONFLICT_HISTORY_PENALTY: float = 0.14
    TALK_BELIEF_TRUST_WEIGHT: float = 0.45
    TALK_FEAR_WEIGHT: float = 0.12
    TALK_RESENTMENT_RISK_WEIGHT: float = 0.40
    TALK_CONFLICT_RISK_WEIGHT: float = 0.06

    TRADE_GREED_WEALTH_AMBITION: float = 1.5
    TRADE_DESPERATION_THRESHOLD: float = 0.75
    TRADE_PRICE_MULTIPLIER_DESPERATE: float = 2.0
    TRADE_TRIBUTE_TRUST_THRESHOLD: float = 0.80
    TRADE_TRIBUTE_TRUST_PENALTY: float = -0.02
    TRADE_SUCCESS_TRUST_BONUS: float = 0.08
    TRADE_REJECT_RESENTMENT_BONUS: float = 0.05

    ARTIFACT_BASE_VALUE: float = 4.0
    COIN_INITIAL_SUPPLY: int = 20
    WRITE_COIN_COST: int = 2


@dataclass(frozen=True)
class CognitiveCoefficients:
    INVESTIGATE_CURIOSITY_WEIGHT: float = 0.95
    INVESTIGATE_INTENSITY_WEIGHT: float = 0.45
    INVESTIGATE_PRIOR_PENALTY: float = 0.20
    INVESTIGATE_DANGER_PENALTY: float = 0.15
    INVESTIGATE_FEAR_PENALTY: float = 0.22
    INVESTIGATE_TENSION_PENALTY: float = 0.08

    GATHER_NEED_BASE: float = 1.0
    GATHER_HUNGER_WEIGHT: float = 2.5
    GATHER_FATIGUE_WEIGHT: float = 1.5
    GATHER_LOW_STOCK_BONUS_FOOD: float = 2.0
    GATHER_LOW_STOCK_BONUS_WOOD: float = 1.5
    GATHER_ROLE_BONUS: float = 0.3
    GATHER_SURPLUS_BASE_AMOUNT: float = 8.0


@dataclass(frozen=True)
class HTNCoefficients:
    CRITICAL_HUNGER_THRESHOLD: float = 0.65
    CRITICAL_FATIGUE_THRESHOLD: float = 0.70
    HUNGER_TRIGGER_THRESHOLD: float = 0.15
    FATIGUE_TRIGGER_THRESHOLD: float = 0.25
    SOCIALIZE_BASE_WEIGHT: float = 0.3
    EXPLORE_BASE_OFFSET: float = 0.2
    EXPLORE_CURIOSITY_WEIGHT: float = 0.4
    WEALTH_AMBITION_THRESHOLD: int = 10
    WEALTH_AMBITION_WEIGHT_LOW: float = 0.6
    WEALTH_AMBITION_WEIGHT_HIGH: float = 0.1
    KNOWLEDGE_AMBITION_THRESHOLD: int = 15
    KNOWLEDGE_AMBITION_WEIGHT_LOW: float = 0.6
    KNOWLEDGE_AMBITION_WEIGHT_HIGH: float = 0.1
    POWER_AMBITION_SOCIAL_MULTIPLIER: float = 2.0
    MISCHIEF_PRIORITY_MULTIPLIER: float = 0.6


@dataclass(frozen=True)
class AgentCoefficients:
    DEFAULT_HUNGER_WEIGHT: float = 2.5
    DEFAULT_FATIGUE_WEIGHT: float = 2.8
    DEFAULT_FEAR_WEIGHT: float = 1.0
    DEFAULT_CURIOSITY_WEIGHT: float = 0.3
    DEFAULT_SOCIAL_WEIGHT: float = 0.35
    DEFAULT_ALTRUISM_WEIGHT: float = 0.1
    DEFAULT_CALM_WEIGHT: float = 1.0

    HEALTH_DECAY_EXTREME_NEEDS: float = 0.015
    HEALTH_DECAY_OLD_AGE: float = 0.015
    HEALTH_DECAY_SENIOR: float = 0.005

    ENERGY_DECAY_BASE: float = 0.008
    ENERGY_DECAY_HUNGER_PENALTY: float = 0.005
    HUNGER_GROWTH_RATE: float = 0.008
    FATIGUE_GROWTH_NIGHT: float = 0.010
    FATIGUE_GROWTH_DAY: float = 0.018
    REPRODUCTION_COOLDOWN: int = 24


@dataclass(frozen=True)
class AggressionCoefficients:
    ATTACK_BASE_DAMAGE: float = 0.05
    ATTACK_MAX_DAMAGE: float = 0.40
    ATTACK_ENERGY_COST: float = 0.10
    ATTACK_CALM_COST: float = 0.15
    ATTACK_REPUTATION_PENALTY: float = 0.10
    ATTACK_ANGER_THRESHOLD: float = 0.50
    ATTACK_VIOLENCE_TENDENCY_THRESHOLD: float = 0.40
    ATTACK_SCORE_THRESHOLD: float = 0.50


@dataclass(frozen=True)
class SuicideCoefficients:
    SUICIDE_BASE_RATE: float = 0.15
    SUICIDE_THRESHOLD: float = 0.55
    FEAR_SPIKE_ATTACHMENT_HIGH: float = 0.5
    FEAR_SPIKE_ATTACHMENT_LOW: float = 0.3
    DESPAIR_SPIKE: float = 0.4
    GRIEF_SPIKE: float = 0.7
    CASCADE_EGO_PENALTY: float = 0.10


COEFFICIENTS = {
    "move": MovementCoefficients(),
    "survival": SurvivalCoefficients(),
    "social": SocialCoefficients(),
    "cognitive": CognitiveCoefficients(),
    "htn": HTNCoefficients(),
    "agent": AgentCoefficients(),
    "emotional": EmotionalCoefficients(),
    "aggression": AggressionCoefficients(),
    "suicide": SuicideCoefficients(),
}
