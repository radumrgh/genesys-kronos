"""Running counts over all events, so that metrics need not reread the history."""

from __future__ import annotations

from dataclasses import dataclass, field

from village_sim.memory.models import MemoryEvent

SIGNALS = frozenset({"noise_in_forest", "resource_shortage", "agent_conflict"})
SIGNAL_MEMORY_TICKS = 3
NOTICEABLE_INFLUENCE = 0.05


@dataclass
class EventTally:
    total_actions: int = 0
    belief_influenced_actions: int = 0
    rule_influenced_actions: int = 0
    context_sensitive_actions: int = 0
    goal_changes: int = 0
    conflicts: int = 0
    # Investigations of a place where something did or did not happen lately
    confirmed_investigations: int = 0
    false_alarms: int = 0
    _last_signal: dict[str, int] = field(default_factory=dict)  # place -> tick
    # Place -> tick and number of false alarms, in case a signal still follows
    _unconfirmed: dict[str, tuple[int, int]] = field(default_factory=dict)

    def add(self, event: MemoryEvent) -> None:
        """Count one event. Events must come in the order of their ticks."""
        if event.event_type == "goal_change":
            self.goal_changes += 1
        elif event.event_type in SIGNALS:
            self.conflicts += event.event_type == "agent_conflict"
            self._add_signal(event)
        elif event.event_type.startswith("action_"):
            self._add_action(event)
            if event.event_type == "action_investigate":
                self._add_investigation(event)

    def _add_action(self, event: MemoryEvent) -> None:
        trace = event.metadata.get("decision_trace", {})
        tags = event.metadata.get("context_tags", {})
        self.total_actions += 1
        self.belief_influenced_actions += (
            abs(float(trace.get("belief_modifier", 0.0))) >= NOTICEABLE_INFLUENCE
        )
        self.rule_influenced_actions += (
            abs(float(trace.get("rule_modifier", 0.0))) >= NOTICEABLE_INFLUENCE
        )
        self.context_sensitive_actions += bool(trace.get("applied_rules")) and bool(
            tags.get("is_night") is not None or tags.get("scenario_name")
        )

    def _add_investigation(self, event: MemoryEvent) -> None:
        last_signal = self._last_signal.get(event.location)
        if last_signal is not None and event.tick - last_signal <= SIGNAL_MEMORY_TICKS:
            self.confirmed_investigations += 1
            return
        self.false_alarms += 1
        tick, count = self._unconfirmed.get(event.location, (event.tick, 0))
        self._unconfirmed[event.location] = (event.tick, count + 1 if tick == event.tick else 1)

    def _add_signal(self, event: MemoryEvent) -> None:
        self._last_signal[event.location] = event.tick
        tick, count = self._unconfirmed.pop(event.location, (event.tick, 0))
        if tick == event.tick:
            self.false_alarms -= count
            self.confirmed_investigations += count
