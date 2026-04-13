from __future__ import annotations
from dataclasses import dataclass

BENIGN_STIMULUS_TYPES = {"quiet_area", "resource_recovery"}
PERCEPTION_TYPES = ["noise_in_forest", "resource_shortage", "agent_conflict", "quiet_area"]
CONTRADICTORY_OBJECTS = {
    "dangerous": "safe",
    "safe": "dangerous",
    "scarcity": "abundance",
    "abundance": "scarcity",
    "trustworthy": "untrustworthy",
    "untrustworthy": "trustworthy",
}

def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))

@dataclass
class PerceptionResult:
    perceived_type: str | None
    confidence: float
    partial: bool
    missed: bool
