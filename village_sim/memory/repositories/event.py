from __future__ import annotations

from collections import deque
import json
import sqlite3
from typing import Any

from village_sim.memory.event_tally import EventTally
from village_sim.memory.models import MemoryEvent
from village_sim.memory.repositories.base import BaseRepository


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, separators=(",", ":"), check_circular=False)


class EventRepository(BaseRepository):
    RECENT_EVENT_CACHE_SIZE = 512

    def __init__(self, connection: sqlite3.Connection) -> None:
        super().__init__(connection)
        self._recent_events: deque[MemoryEvent] = deque(maxlen=self.RECENT_EVENT_CACHE_SIZE)
        self._pending_events: list[MemoryEvent] = []
        self._tally: EventTally | None = None

    def tally(self) -> EventTally:
        """Counts over the whole history; only the first call reads it."""
        if self._tally is None:
            tally = EventTally()
            for row in self.connection.execute("SELECT * FROM events ORDER BY tick, id"):
                tally.add(self._row_to_event(row, []))
            for event in self._pending_events:
                tally.add(event)
            self._tally = tally
        return self._tally

    def prime_recent_cache(self) -> None:
        self._pending_events.clear()
        self._tally = None
        if not self._table_exists("events"):
            self._recent_events.clear()
            return

        rows = self.connection.execute(
            """
            SELECT *
            FROM (
                SELECT * FROM events
                ORDER BY tick DESC, id DESC
                LIMIT ?
            )
            ORDER BY tick ASC, id ASC
            """,
            (self.RECENT_EVENT_CACHE_SIZE,),
        ).fetchall()
        self._recent_events = deque(
            [
                self._row_to_event(row, json.loads(row["agents_involved"] or "[]"))
                for row in rows
            ],
            maxlen=self.RECENT_EVENT_CACHE_SIZE,
        )

    def clear_recent_cache(self) -> None:
        self._recent_events.clear()
        self._pending_events.clear()
        self._tally = None

    def _event_row(self, event: MemoryEvent) -> tuple[int, str, str, str, float, str, str]:
        return (
            event.tick,
            event.location,
            _json_dumps(event.agents_involved),
            event.event_type,
            event.emotional_intensity,
            event.summary,
            "{}" if not event.metadata else _json_dumps(event.metadata),
        )

    def record_event(self, event: MemoryEvent, commit: bool = True) -> None:
        if commit:
            self.connection.execute(
                """
                INSERT INTO events (
                    tick, location, agents_involved, event_type,
                    emotional_intensity, summary, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                self._event_row(event),
            )
        else:
            self._pending_events.append(event)
        self._recent_events.append(event)
        if self._tally is not None:
            self._tally.add(event)
        if commit:
            self.connection.commit()

    def flush_pending_events(self, commit: bool = True) -> None:
        if not self._pending_events:
            return

        self.connection.executemany(
            """
            INSERT INTO events (
                tick, location, agents_involved, event_type,
                emotional_intensity, summary, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [self._event_row(event) for event in self._pending_events],
        )
        self._pending_events.clear()
        if commit:
            self.connection.commit()

    def recent_events_for_agent(self, agent_id: str, limit: int = 6) -> list[MemoryEvent]:
        events: list[MemoryEvent] = []
        for event in reversed(self._recent_events):
            if agent_id in event.agents_involved:
                events.append(event)
            if len(events) >= limit:
                break
        return events

    def recent_events_for_location(self, location_key: str, limit: int = 6) -> list[MemoryEvent]:
        events: list[MemoryEvent] = []
        for event in reversed(self._recent_events):
            if event.location == location_key:
                events.append(event)
            if len(events) >= limit:
                break
        return events

    def recent_relevant_events(self, agent_id: str, location_key: str | None, limit: int = 6) -> list[MemoryEvent]:
        events: list[MemoryEvent] = []
        for event in reversed(self._recent_events):
            is_relevant = agent_id in event.agents_involved or (
                location_key is not None and event.location == location_key
            )
            if is_relevant:
                events.append(event)
            if len(events) >= limit:
                break
        return events

    def recent_events_for_pair(self, first_agent_id: str, second_agent_id: str, limit: int = 4) -> list[MemoryEvent]:
        events: list[MemoryEvent] = []
        for event in reversed(self._recent_events):
            if (
                first_agent_id in event.agents_involved
                and second_agent_id in event.agents_involved
            ):
                events.append(event)
            if len(events) >= limit:
                break
        return events

    def list_recent_events(self, limit: int = 20) -> list[MemoryEvent]:
        return list(reversed(list(self._recent_events)[-limit:]))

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
        return [self._row_to_event(row, json.loads(row["agents_involved"] or "[]")) for row in rows]

    @staticmethod
    def _row_to_event(row: sqlite3.Row, involved_agents: list[str]) -> MemoryEvent:
        metadata_json = row["metadata_json"] or "{}"
        return MemoryEvent(
            tick=int(row["tick"]),
            location=str(row["location"]),
            agents_involved=involved_agents,
            event_type=str(row["event_type"]),
            emotional_intensity=float(row["emotional_intensity"]),
            summary=str(row["summary"]),
            metadata={} if metadata_json == "{}" else json.loads(metadata_json),
        )
