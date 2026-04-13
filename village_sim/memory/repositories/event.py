from __future__ import annotations

import json
import sqlite3
from typing import Any

from village_sim.memory.models import MemoryEvent
from village_sim.memory.repositories.base import BaseRepository

class EventRepository(BaseRepository):
    def record_event(self, event: MemoryEvent) -> None:
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO events (
                    tick, location, agents_involved, event_type,
                    emotional_intensity, summary, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.tick,
                    event.location,
                    json.dumps(event.agents_involved),
                    event.event_type,
                    event.emotional_intensity,
                    event.summary,
                    json.dumps(event.metadata),
                ),
            )

    def recent_events_for_agent(self, agent_id: str, limit: int = 6) -> list[MemoryEvent]:
        rows = self.connection.execute(
            "SELECT * FROM events ORDER BY tick DESC, id DESC LIMIT ?",
            (max(limit * 10, 30),),
        ).fetchall()
        events: list[MemoryEvent] = []
        for row in rows:
            involved_agents = json.loads(row["agents_involved"])
            if agent_id in involved_agents:
                events.append(self._row_to_event(row, involved_agents))
            if len(events) >= limit:
                break
        return events

    def recent_events_for_location(self, location_key: str, limit: int = 6) -> list[MemoryEvent]:
        rows = self.connection.execute(
            """
            SELECT * FROM events
            WHERE location = ?
            ORDER BY tick DESC, id DESC
            LIMIT ?
            """,
            (location_key, limit),
        ).fetchall()
        return [self._row_to_event(row, json.loads(row["agents_involved"])) for row in rows]

    def recent_relevant_events(self, agent_id: str, location_key: str | None, limit: int = 6) -> list[MemoryEvent]:
        rows = self.connection.execute(
            "SELECT * FROM events ORDER BY tick DESC, id DESC LIMIT ?",
            (max(limit * 12, 40),),
        ).fetchall()
        events: list[MemoryEvent] = []
        for row in rows:
            involved_agents = json.loads(row["agents_involved"])
            is_relevant = agent_id in involved_agents or (location_key is not None and row["location"] == location_key)
            if is_relevant:
                events.append(self._row_to_event(row, involved_agents))
            if len(events) >= limit:
                break
        return events

    def recent_events_for_pair(self, first_agent_id: str, second_agent_id: str, limit: int = 4) -> list[MemoryEvent]:
        rows = self.connection.execute(
            "SELECT * FROM events ORDER BY tick DESC, id DESC LIMIT ?",
            (max(limit * 12, 40),),
        ).fetchall()
        events: list[MemoryEvent] = []
        for row in rows:
            involved_agents = json.loads(row["agents_involved"])
            if first_agent_id in involved_agents and second_agent_id in involved_agents:
                events.append(self._row_to_event(row, involved_agents))
            if len(events) >= limit:
                break
        return events

    def list_recent_events(self, limit: int = 20) -> list[MemoryEvent]:
        rows = self.connection.execute(
            """
            SELECT * FROM events
            ORDER BY tick DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [self._row_to_event(row, json.loads(row["agents_involved"])) for row in rows]

    def list_events(self, event_types: set[str] | None = None) -> list[MemoryEvent]:
        if event_types:
            placeholders = ",".join("?" for _ in event_types)
            rows = self.connection.execute(
                f"""
                SELECT * FROM events
                WHERE event_type IN ({placeholders})
                ORDER BY tick ASC, id ASC
                """,
                tuple(sorted(event_types)),
            ).fetchall()
        else:
            rows = self.connection.execute(
                """
                SELECT * FROM events
                ORDER BY tick ASC, id ASC
                """
            ).fetchall()
        return [self._row_to_event(row, json.loads(row["agents_involved"])) for row in rows]

    @staticmethod
    def _row_to_event(row: sqlite3.Row, involved_agents: list[str]) -> MemoryEvent:
        metadata_json = row["metadata_json"] if "metadata_json" in row.keys() else "{}"
        return MemoryEvent(
            tick=int(row["tick"]),
            location=str(row["location"]),
            agents_involved=involved_agents,
            event_type=str(row["event_type"]),
            emotional_intensity=float(row["emotional_intensity"]),
            summary=str(row["summary"]),
            metadata=json.loads(metadata_json or "{}"),
        )
