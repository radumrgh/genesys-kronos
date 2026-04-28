from __future__ import annotations

import json
import math
import random
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from village_sim.memory.models import MemoryEvent


@dataclass
class SemanticFact:
    fact_id: int | None
    agent_id: str
    subject: str
    predicate: str
    object: str
    confidence: float
    supporting_events: int
    extracted_at: int
    last_reinforced_at: int
    source_event_types: list[str] = field(default_factory=list)


class SemanticConsolidator:
    """Extracts semantic facts from episodic events via simple pattern aggregation.

    This is the 'episodic -> semantic' bridge in the hierarchical memory system.
    Supports forgetting curves: episodic memories decay over time, but semantic
    consolidation can rescue important facts.
    """

    MIN_EVENTS_FOR_FACT = 3
    CONFIDENCE_BOOST_PER_EVENT = 0.08
    MAX_CONFIDENCE = 0.92
    # Tier 2: Forgetting curve parameters
    FORGETTING_DECAY_RATE = 0.02  # per tick
    EMOTIONAL_RESCUE_THRESHOLD = 0.6  # high emotional intensity slows decay
    CONSOLIDATION_RESCUE_BOOST = 0.15  # boost when consolidated to semantic

    # Mapping of event_type patterns -> (subject, predicate, object)
    PATTERNS: dict[str, tuple[str, str, str]] = {
        "noise_in_forest": ("forest", "is", "dangerous"),
        "agent_conflict": ("tavern", "is", "dangerous"),
        "resource_shortage": ("field", "has", "scarcity"),
        "gather_success": ("field", "has", "abundance"),
        "gather_success_forest": ("forest", "has", "abundance"),
        "eat_success": ("food", "is", "available"),
        "rest_success": ("home", "is", "safe"),
        "investigate_success": ("anomaly", "is", "benign"),
        "death": ("world", "is", "dangerous"),
    }

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS semantic_facts (
                    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    "object" TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    supporting_events INTEGER NOT NULL DEFAULT 1,
                    extracted_at INTEGER NOT NULL,
                    last_reinforced_at INTEGER NOT NULL,
                    source_event_types TEXT NOT NULL DEFAULT '[]',
                    UNIQUE(agent_id, subject, predicate, "object")
                );
                CREATE INDEX IF NOT EXISTS idx_semantic_agent ON semantic_facts(agent_id);
                """
            )

    def apply_forgetting(
        self, agent_id: str, events: list[MemoryEvent], current_tick: int
    ) -> list[MemoryEvent]:
        """Tier 2: Apply time-based decay to episodic memories.

        High-emotion events survive longer. Returns events that survived.
        """
        survivors = []
        for event in events:
            age = current_tick - event.tick
            if age <= 0:
                survivors.append(event)
                continue
            # Ebbinghaus-like decay: exponential with emotional rescue
            emotional_rescue = 1.0
            if (
                hasattr(event, "emotional_intensity")
                and event.emotional_intensity > self.EMOTIONAL_RESCUE_THRESHOLD
            ):
                emotional_rescue = 0.5  # half the decay rate
            survival_prob = math.exp(
                -self.FORGETTING_DECAY_RATE * age * emotional_rescue
            )
            if random.random() < survival_prob:
                survivors.append(event)
        return survivors

    def consolidate(
        self, agent_id: str, events: list[MemoryEvent], current_tick: int
    ) -> list[SemanticFact]:
        """Scan recent events and upsert semantic facts."""
        # Tier 2: First apply forgetting to episodic layer
        events = self.apply_forgetting(agent_id, events, current_tick)

        # Count matching events per pattern
        pattern_counts: dict[str, list[MemoryEvent]] = {k: [] for k in self.PATTERNS}
        for event in events:
            if event.event_type in pattern_counts:
                pattern_counts[event.event_type].append(event)
            # Special case: gather success in forest vs field
            if event.event_type == "gather_success":
                loc = event.location
                if loc == "forest":
                    pattern_counts.setdefault("gather_success_forest", []).append(event)
                elif loc == "field":
                    pattern_counts.setdefault("gather_success", []).append(event)

        new_or_updated: list[SemanticFact] = []
        for event_type, (subject, predicate, object_val) in self.PATTERNS.items():
            matched = pattern_counts.get(event_type, [])
            if len(matched) < self.MIN_EVENTS_FOR_FACT:
                continue

            confidence = min(
                self.MAX_CONFIDENCE,
                0.3 + len(matched) * self.CONFIDENCE_BOOST_PER_EVENT,
            )
            # Tier 2: Consolidation rescue boost
            confidence = min(
                self.MAX_CONFIDENCE, confidence + self.CONSOLIDATION_RESCUE_BOOST
            )
            fact = self._upsert_fact(
                agent_id=agent_id,
                subject=subject,
                predicate=predicate,
                object_val=object_val,
                confidence=confidence,
                supporting_events=len(matched),
                current_tick=current_tick,
                source_event_types=[event_type],
            )
            new_or_updated.append(fact)

        return new_or_updated

    def _upsert_fact(
        self,
        agent_id: str,
        subject: str,
        predicate: str,
        object_val: str,
        confidence: float,
        supporting_events: int,
        current_tick: int,
        source_event_types: list[str],
    ) -> SemanticFact:
        cursor = self.connection.execute(
            """
            SELECT fact_id, confidence, supporting_events, source_event_types
            FROM semantic_facts
            WHERE agent_id = ? AND subject = ? AND predicate = ? AND "object" = ?
            """,
            (agent_id, subject, predicate, object_val),
        )
        row = cursor.fetchone()

        if row is not None:
            fact_id = int(row["fact_id"])
            old_conf = float(row["confidence"])
            old_count = int(row["supporting_events"])
            old_types = json.loads(row["source_event_types"] or "[]")

            # Exponential moving average for confidence
            new_conf = old_conf * 0.7 + confidence * 0.3
            new_count = old_count + supporting_events
            new_types = list(dict.fromkeys(old_types + source_event_types))

            self.connection.execute(
                """
                UPDATE semantic_facts
                SET confidence = ?, supporting_events = ?, last_reinforced_at = ?,
                    source_event_types = ?
                WHERE fact_id = ?
                """,
                (new_conf, new_count, current_tick, json.dumps(new_types), fact_id),
            )
            return SemanticFact(
                fact_id=fact_id,
                agent_id=agent_id,
                subject=subject,
                predicate=predicate,
                object=object_val,
                confidence=new_conf,
                supporting_events=new_count,
                extracted_at=current_tick,
                last_reinforced_at=current_tick,
                source_event_types=new_types,
            )
        else:
            cursor = self.connection.execute(
                """
                INSERT INTO semantic_facts
                (agent_id, subject, predicate, "object", confidence, supporting_events,
                 extracted_at, last_reinforced_at, source_event_types)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    subject,
                    predicate,
                    object_val,
                    confidence,
                    supporting_events,
                    current_tick,
                    current_tick,
                    json.dumps(source_event_types),
                ),
            )
            return SemanticFact(
                fact_id=cursor.lastrowid,
                agent_id=agent_id,
                subject=subject,
                predicate=predicate,
                object=object_val,
                confidence=confidence,
                supporting_events=supporting_events,
                extracted_at=current_tick,
                last_reinforced_at=current_tick,
                source_event_types=source_event_types,
            )

    def load_facts(self, agent_id: str, limit: int = 20) -> list[SemanticFact]:
        rows = self.connection.execute(
            """
            SELECT * FROM semantic_facts
            WHERE agent_id = ?
            ORDER BY confidence DESC, last_reinforced_at DESC
            LIMIT ?
            """,
            (agent_id, limit),
        ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def load_all_facts(self, limit: int = 100) -> list[SemanticFact]:
        rows = self.connection.execute(
            """
            SELECT * FROM semantic_facts
            ORDER BY confidence DESC, last_reinforced_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> SemanticFact:
        return SemanticFact(
            fact_id=int(row["fact_id"]),
            agent_id=str(row["agent_id"]),
            subject=str(row["subject"]),
            predicate=str(row["predicate"]),
            object=str(row["object"]),
            confidence=float(row["confidence"]),
            supporting_events=int(row["supporting_events"]),
            extracted_at=int(row["extracted_at"]),
            last_reinforced_at=int(row["last_reinforced_at"]),
            source_event_types=json.loads(row["source_event_types"] or "[]"),
        )


class HierarchicalMemory:
    """Unified facade over the three memory tiers.

    - Episodic: raw event store (existing SQLite events table)
    - Semantic: consolidated facts (semantic_facts table)
    - Procedural: validated rules (existing rules table)
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.consolidator = SemanticConsolidator(connection)

    def query(
        self,
        agent_id: str,
        *,
        episodic_limit: int = 6,
        semantic_limit: int = 10,
        procedural_limit: int = 8,
    ) -> dict[str, Any]:
        """Return a snapshot of all three memory layers for an agent."""
        from village_sim.memory.repositories.event import EventRepository
        from village_sim.memory.repositories.knowledge import KnowledgeRepository

        events_repo = EventRepository(self.connection)
        knowledge_repo = KnowledgeRepository(self.connection)

        return {
            "episodic": events_repo.recent_events_for_agent(
                agent_id, limit=episodic_limit
            ),
            "semantic": self.consolidator.load_facts(agent_id, limit=semantic_limit),
            "procedural": knowledge_repo.list_rules(agent_id, limit=procedural_limit),
        }

    def consolidate_for_agent(
        self, agent_id: str, events: list[MemoryEvent], current_tick: int
    ) -> list[SemanticFact]:
        """Run episodic -> semantic consolidation for a single agent."""
        return self.consolidator.consolidate(agent_id, events, current_tick)
