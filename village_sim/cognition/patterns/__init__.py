from village_sim.cognition.patterns.danger_patterns import FalseAlarmPattern, NightDangerPattern, RepeatedDangerPattern
from village_sim.cognition.patterns.meta_patterns import OvergeneralizationPattern, RuleFailurePattern
from village_sim.cognition.patterns.resource_patterns import (
    RepeatedSuccessAtLocationPattern,
    ResourceLoopPattern,
    ScarcityPattern,
)
from village_sim.cognition.patterns.social_patterns import SocialGainPattern, UnreliableSourcePattern
from village_sim.cognition.patterns.temporal_patterns import FatigueFailurePattern, TimeWindowPattern


def build_default_patterns():
    return [
        RepeatedDangerPattern(),
        FalseAlarmPattern(),
        NightDangerPattern(),
        RepeatedSuccessAtLocationPattern(),
        ResourceLoopPattern(),
        ScarcityPattern(),
        SocialGainPattern(),
        UnreliableSourcePattern(),
        TimeWindowPattern(),
        FatigueFailurePattern(),
        RuleFailurePattern(),
        OvergeneralizationPattern(),
    ]


__all__ = [
    "FalseAlarmPattern",
    "FatigueFailurePattern",
    "NightDangerPattern",
    "OvergeneralizationPattern",
    "RepeatedDangerPattern",
    "RepeatedSuccessAtLocationPattern",
    "ResourceLoopPattern",
    "RuleFailurePattern",
    "ScarcityPattern",
    "SocialGainPattern",
    "TimeWindowPattern",
    "UnreliableSourcePattern",
    "build_default_patterns",
]
