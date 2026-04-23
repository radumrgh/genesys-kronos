from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MacroAction:
    """A learned sequence of primitive actions that can be executed as a unit."""

    name: str
    sequence: list[str]
    success_rate: float = 0.0
    usage_count: int = 0
    discovered_at: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sequence": list(self.sequence),
            "success_rate": self.success_rate,
            "usage_count": self.usage_count,
            "discovered_at": self.discovered_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MacroAction":
        return cls(
            name=str(data["name"]),
            sequence=list(data.get("sequence", [])),
            success_rate=float(data.get("success_rate", 0.0)),
            usage_count=int(data.get("usage_count", 0)),
            discovered_at=int(data.get("discovered_at", 0)),
            metadata=dict(data.get("metadata", {})),
        )


class ActionInventionTracker:
    """Tracks primitive action sequences and promotes frequently-successful ones to macro-actions.

    Algorithm:
    1. Record every primitive action executed by the agent.
    2. Maintain a sliding window of the last N actions.
    3. Look for repeated contiguous sequences of length >= MIN_SEQUENCE_LENGTH.
    4. If a sequence repeats at least MIN_REPETITIONS times with average
       outcome_score > SUCCESS_THRESHOLD, promote it to a macro-action.
    """

    WINDOW_SIZE = 20
    MIN_SEQUENCE_LENGTH = 3
    MIN_REPETITIONS = 3
    SUCCESS_THRESHOLD = 0.15
    MAX_MACROS = 8

    def __init__(self) -> None:
        self._history: list[tuple[str, float]] = []  # (action_type, outcome_score)
        self.macros: list[MacroAction] = []
        self._candidate_sequences: dict[tuple[str, ...], list[float]] = {}

    def record_primitive(self, action_type: str, outcome_score: float) -> None:
        """Record a primitive action and its outcome."""
        self._history.append((action_type, outcome_score))
        if len(self._history) > self.WINDOW_SIZE:
            self._history.pop(0)

        self._scan_for_candidates()

    def _scan_for_candidates(self) -> None:
        """Scan the action history for candidate macro sequences.

        Only the most recently completed non-overlapping window at the
        tail of the history is examined, so accidental overlapping
        subsequences do not accumulate spurious counts.
        """
        actions = [a for a, _ in self._history]

        for length in range(self.MIN_SEQUENCE_LENGTH, 6):
            if len(actions) < length:
                continue
            # Only consider the last complete non-overlapping window
            # Align to length boundary from the start
            remainder = len(actions) % length
            if remainder != 0:
                continue
            start = len(actions) - length
            seq = tuple(actions[start:])
            scores = [s for _, s in self._history[start:]]
            avg_score = sum(scores) / len(scores) if scores else 0.0

            if avg_score < self.SUCCESS_THRESHOLD:
                continue

            if seq not in self._candidate_sequences:
                self._candidate_sequences[seq] = []
            self._candidate_sequences[seq].append(avg_score)
            # Limit stored scores
            if len(self._candidate_sequences[seq]) > self.MIN_REPETITIONS * 2:
                self._candidate_sequences[seq] = self._candidate_sequences[seq][
                    -self.MIN_REPETITIONS * 2 :
                ]

    def try_promote(self, current_tick: int) -> MacroAction | None:
        """Try to promote the best candidate to a macro-action."""
        if len(self.macros) >= self.MAX_MACROS:
            return None

        best_seq: tuple[str, ...] | None = None
        best_score = -1.0

        for seq, scores in list(self._candidate_sequences.items()):
            if len(scores) < self.MIN_REPETITIONS:
                continue
            # Check if already a macro
            if any(m.sequence == list(seq) for m in self.macros):
                continue
            avg = sum(scores) / len(scores)
            if avg > best_score:
                best_score = avg
                best_seq = seq

        if best_seq is None:
            return None

        macro = MacroAction(
            name=f"macro_{'_'.join(best_seq)}",
            sequence=list(best_seq),
            success_rate=best_score,
            discovered_at=current_tick,
        )
        self.macros.append(macro)
        return macro

    def get_macro_actions(self) -> list[MacroAction]:
        """Return all learned macro-actions."""
        return list(self.macros)

    def state_dict(self) -> dict[str, Any]:
        return {
            "macros": [m.to_dict() for m in self.macros],
            "history": [(a, s) for a, s in self._history[-self.WINDOW_SIZE :]],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.macros = [MacroAction.from_dict(m) for m in state.get("macros", [])]
        self._history = [(str(a), float(s)) for a, s in state.get("history", [])]


class AgentActionInvention:
    """Per-agent action invention registry."""

    def __init__(self) -> None:
        self._trackers: dict[str, ActionInventionTracker] = {}

    def get_or_create(self, agent_id: str) -> ActionInventionTracker:
        if agent_id not in self._trackers:
            self._trackers[agent_id] = ActionInventionTracker()
        return self._trackers[agent_id]

    def get(self, agent_id: str) -> ActionInventionTracker | None:
        return self._trackers.get(agent_id)

    def state_dict(self) -> dict[str, Any]:
        return {
            agent_id: tracker.state_dict()
            for agent_id, tracker in self._trackers.items()
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for agent_id, tracker_state in state.items():
            tracker = ActionInventionTracker()
            tracker.load_state_dict(tracker_state)
            self._trackers[agent_id] = tracker
