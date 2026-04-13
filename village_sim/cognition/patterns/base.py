from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from village_sim.agents.models import AgentState
from village_sim.memory.models import BeliefRecord, MemoryEvent, RuleRecord
from village_sim.memory.store import MemoryStore


@dataclass
class ReflectionContext:
    agent_id: str
    agent_state: AgentState | None
    current_tick: int
    day_length: int
    recent_events: list[MemoryEvent]
    beliefs: list[BeliefRecord]
    rules: list[RuleRecord]
    memory_store: MemoryStore


@dataclass
class PatternFinding:
    pattern_name: str
    summary: str
    belief_payload: dict[str, Any] | None = None
    rule_payload: dict[str, Any] | None = None
    rule_update_payload: dict[str, Any] | None = None
    tags: list[str] = field(default_factory=list)


class ReflectionPattern(Protocol):
    name: str

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        ...
