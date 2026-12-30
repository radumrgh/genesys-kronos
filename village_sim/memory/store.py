from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

from village_sim.agents.models import AgentState
from village_sim.memory.event_tally import EventTally
from village_sim.memory.models import (
    MemoryEvent,
)
from village_sim.memory.repositories.event import EventRepository
from village_sim.memory.repositories.knowledge import KnowledgeRepository
from village_sim.memory.repositories.state import StateRepository
from village_sim.world.models import WorldState


def saved_scenario(database_path: Path | str) -> str | None:
    """The scenario of the village in this file, or None if it holds none.

    Reads only: it neither creates nor changes the file.
    """
    path = Path(database_path)
    if not path.is_file():
        return None
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        if not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'village'"
        ).fetchone():
            return None  # saved before the scenario was stored
        row = connection.execute("SELECT scenario FROM village").fetchone()
    finally:
        connection.close()
    return row[0] if row else None


class VillageInUse(RuntimeError):
    """The village is already open, here or in another program."""


class _Claim:
    """Makes sure that a village is open only once, from here until ``release``.

    Two programs would overwrite each other's ticks and mix their events. SQLite
    does not prevent that, because its lock on the village is free after every
    save. So this holds a lock on an empty file next to it, which also ends when
    the process dies. Programs that only read the village are not affected.
    """

    def __init__(self, database_path: Path) -> None:
        path = Path(f"{database_path.resolve()}-lock")
        while True:
            lock = sqlite3.connect(path, timeout=0, isolation_level=None, check_same_thread=False)
            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as error:
                lock.close()
                if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                raise VillageInUse(
                    f"the village {database_path} is already open; close it there first"
                ) from None
            if path.exists():
                break
            lock.close()  # its last owner removed the file in this moment
        # Works once, and by itself if the village could not be opened or was forgotten.
        self.release = weakref.finalize(self, self._release, lock, path)
        self.release.atexit = False

    @staticmethod
    def _release(lock: sqlite3.Connection, path: Path) -> None:
        if os.name == "nt":  # where an open file cannot be removed
            lock.close()
        with contextlib.suppress(OSError):
            path.unlink()
        lock.close()


class MemoryStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        in_memory = str(database_path) == ":memory:"
        self._claim = None if in_memory else _Claim(self.database_path)
        self.connection = sqlite3.connect(self.database_path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON;")
        self.connection.execute("PRAGMA journal_mode=WAL;")
        self.connection.execute("PRAGMA synchronous=NORMAL;")
        self.is_closed = False
        # Called with every recorded event, before it is written to disk.
        self.event_listeners: list[Callable[[MemoryEvent], None]] = []
        self._batch_depth = 0
        self._pending_history_events: list[tuple[int, str, str, float, str]] = []

        # Repositories
        self.events = EventRepository(self.connection)
        self.knowledge = KnowledgeRepository(self.connection)
        self.state = StateRepository(self.connection)

        self.initialize_schema()
        self.events.prime_recent_cache()

    def initialize_schema(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tick INTEGER NOT NULL,
                    location TEXT NOT NULL,
                    agents_involved TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    emotional_intensity REAL NOT NULL,
                    summary TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_events_tick ON events(tick DESC);
                CREATE INDEX IF NOT EXISTS idx_events_location ON events(location);
                CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);

                CREATE TABLE IF NOT EXISTS relationships (
                    agent_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    trust REAL NOT NULL,
                    familiarity REAL NOT NULL DEFAULT 0.0,
                    resentment REAL NOT NULL DEFAULT 0.0,
                    attachment REAL NOT NULL DEFAULT 0.0,
                    updated_tick INTEGER NOT NULL,
                    PRIMARY KEY(agent_id, target_id)
                );

                CREATE TABLE IF NOT EXISTS beliefs (
                    belief_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    "object" TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source_type TEXT NOT NULL,
                    source_agent_id TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    evidence_count INTEGER NOT NULL DEFAULT 1,
                    UNIQUE(agent_id, subject, predicate, "object")
                );
                CREATE INDEX IF NOT EXISTS idx_beliefs_agent ON beliefs(agent_id);

                CREATE TABLE IF NOT EXISTS rules (
                    rule_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    rule_text TEXT NOT NULL,
                    condition_json TEXT NOT NULL,
                    effect_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    usage_count INTEGER NOT NULL DEFAULT 0,
                    last_validated_at INTEGER NOT NULL,
                    tested_count INTEGER NOT NULL DEFAULT 0,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    last_used_at INTEGER,
                    status TEXT NOT NULL DEFAULT 'candidate',
                    supporting_evidence_count INTEGER NOT NULL DEFAULT 0,
                    contradicting_evidence_count INTEGER NOT NULL DEFAULT 0,
                    failure_contexts_json TEXT NOT NULL DEFAULT '[]',
                    priority INTEGER NOT NULL DEFAULT 0,
                    specificity_score REAL NOT NULL DEFAULT 0.0,
                    origin_type TEXT NOT NULL DEFAULT 'reflection',
                    parent_rule_id INTEGER,
                    last_success_at INTEGER,
                    last_failure_at INTEGER,
                    UNIQUE(agent_id, rule_text)
                );

                CREATE TABLE IF NOT EXISTS rule_candidates (
                    candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    candidate_key TEXT NOT NULL,
                    rule_text TEXT NOT NULL,
                    condition_json TEXT NOT NULL,
                    effect_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    origin_type TEXT NOT NULL,
                    support_count INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'candidate',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    UNIQUE(agent_id, candidate_key)
                );

                CREATE TABLE IF NOT EXISTS world_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_state (
                    agent_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL
                );
                
                CREATE TABLE IF NOT EXISTS village_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tick INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    importance REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS village (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    scenario TEXT NOT NULL,
                    newcomer_controller TEXT,
                    run_stats_json TEXT
                );

                CREATE TABLE IF NOT EXISTS checkpoint (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    tick INTEGER NOT NULL,
                    code TEXT NOT NULL,
                    payload BLOB NOT NULL
                );
                """
            )
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        self._migrate_events_table()
        self._migrate_relationships_table()
        self._migrate_beliefs_table()
        self._migrate_rules_table()
        self._migrate_rule_candidates_table()
        self._migrate_village_table()

    def _table_columns(self, table_name: str) -> set[str]:
        rows = self.connection.execute(f"PRAGMA table_info({table_name})").fetchall()
        return {str(row["name"]) for row in rows}

    def _migrate_events_table(self) -> None:
        columns = self._table_columns("events")
        if "metadata_json" in columns:
            return
        with self.connection:
            self.connection.execute(
                "ALTER TABLE events ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'"
            )

    def _migrate_relationships_table(self) -> None:
        columns = self._table_columns("relationships")
        if not columns:
            return
        new_columns = {
            "familiarity": "ALTER TABLE relationships ADD COLUMN familiarity REAL NOT NULL DEFAULT 0.0",
            "resentment": "ALTER TABLE relationships ADD COLUMN resentment REAL NOT NULL DEFAULT 0.0",
            "attachment": "ALTER TABLE relationships ADD COLUMN attachment REAL NOT NULL DEFAULT 0.0",
        }
        with self.connection:
            for column_name, statement in new_columns.items():
                if column_name not in columns:
                    self.connection.execute(statement)

    def _migrate_beliefs_table(self) -> None:
        columns = self._table_columns("beliefs")
        if not columns:
            return
        if "evidence_count" not in columns:
            with self.connection:
                self.connection.execute(
                    "ALTER TABLE beliefs ADD COLUMN evidence_count INTEGER NOT NULL DEFAULT 1"
                )

    def _migrate_rules_table(self) -> None:
        columns = self._table_columns("rules")
        if not columns:
            return
        new_cols = [
            "tested_count",
            "success_count",
            "failure_count",
            "last_used_at",
            "status",
            "supporting_evidence_count",
            "contradicting_evidence_count",
            "failure_contexts_json",
            "priority",
            "specificity_score",
            "origin_type",
            "parent_rule_id",
            "last_success_at",
            "last_failure_at",
        ]
        with self.connection:
            for col in new_cols:
                if col not in columns:
                    # Generic ALTER TABLE (Simplified)
                    sql = f"ALTER TABLE rules ADD COLUMN {col} "
                    if col in [
                        "tested_count",
                        "success_count",
                        "failure_count",
                        "supporting_evidence_count",
                        "contradicting_evidence_count",
                        "priority",
                    ]:
                        sql += "INTEGER NOT NULL DEFAULT 0"
                    elif col in [
                        "last_used_at",
                        "parent_rule_id",
                        "last_success_at",
                        "last_failure_at",
                    ]:
                        sql += "INTEGER"
                    elif col == "specificity_score":
                        sql += "REAL NOT NULL DEFAULT 0.0"
                    elif col == "failure_contexts_json":
                        sql += "TEXT NOT NULL DEFAULT '[]'"
                    else:
                        sql += "TEXT NOT NULL DEFAULT ''"
                    self.connection.execute(sql)

    def _migrate_rule_candidates_table(self) -> None:
        columns = self._table_columns("rule_candidates")
        if not columns:
            return
        new_columns = {
            "origin_type": "ALTER TABLE rule_candidates ADD COLUMN origin_type TEXT NOT NULL DEFAULT 'reflection'",
            "support_count": "ALTER TABLE rule_candidates ADD COLUMN support_count INTEGER NOT NULL DEFAULT 1",
            "status": "ALTER TABLE rule_candidates ADD COLUMN status TEXT NOT NULL DEFAULT 'candidate'",
            "created_at": "ALTER TABLE rule_candidates ADD COLUMN created_at INTEGER NOT NULL DEFAULT 0",
            "updated_at": "ALTER TABLE rule_candidates ADD COLUMN updated_at INTEGER NOT NULL DEFAULT 0",
        }
        with self.connection:
            for column_name, statement in new_columns.items():
                if column_name not in columns:
                    self.connection.execute(statement)

    def _migrate_village_table(self) -> None:
        columns = self._table_columns("village")
        with self.connection:
            for column_name in ("newcomer_controller", "run_stats_json"):
                if column_name not in columns:
                    self.connection.execute(f"ALTER TABLE village ADD COLUMN {column_name} TEXT")

    def reset(self) -> None:
        with self.connection:
            for table in [
                "events",
                "relationships",
                "beliefs",
                "rules",
                "rule_candidates",
                "world_state",
                "agent_state",
                "village_history",
                "village",
                "checkpoint",
            ]:
                self.connection.execute(f"DELETE FROM {table}")
        self.events.clear_recent_cache()
        self.knowledge.clear_caches()
        self._pending_history_events.clear()

    def close(self, keep: bool = True) -> None:
        """Keep or drop what was recorded since the last commit and close the file."""
        if not self.is_closed:
            if keep:
                self.connection.commit()
            else:
                self.connection.rollback()
            # Give back the room of older checkpoints, unless the file is in use
            # or the disk is full: the village is safe either way.
            with contextlib.suppress(sqlite3.OperationalError):
                self.connection.execute("VACUUM")
            self.connection.close()
            if self._claim is not None:
                self._claim.release()
            self.is_closed = True

    @contextlib.contextmanager
    def batch(self):
        """Everything inside happens or nothing does.

        What happened is only durable after ``commit``, so that a crash goes back
        to the last saved village instead of leaving events it knows nothing of.
        """
        if self._batch_depth:
            yield
            return
        if not self.connection.in_transaction:
            self.connection.execute("BEGIN")
        self.connection.execute("SAVEPOINT batch")
        self._batch_depth = 1
        try:
            yield
            self._flush()
        except BaseException:
            self.connection.execute("ROLLBACK TO batch")
            self._pending_history_events.clear()
            self.events.prime_recent_cache()
            self.knowledge.clear_caches()
            raise
        finally:
            self.connection.execute("RELEASE batch")
            self._batch_depth = 0

    def _flush(self) -> None:
        self.events.flush_pending_events(commit=False)
        self._flush_pending_history(commit=False)

    def commit(self) -> None:
        self.connection.commit()

    def _flush_pending_history(self, commit: bool = True) -> None:
        if not self._pending_history_events:
            return
        self.connection.executemany(
            """
            INSERT INTO village_history (tick, event_type, summary, importance, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            self._pending_history_events,
        )
        self._pending_history_events.clear()
        if commit:
            self.connection.commit()

    # --- Delegated API (Backwards Compatibility) ---
    # Events
    def record_event(self, event: MemoryEvent) -> None:
        self.events.record_event(event, commit=self._batch_depth == 0)
        for listener in self.event_listeners:
            listener(event)

    def recent_events_for_agent(
        self, agent_id: str, limit: int = 6
    ) -> list[MemoryEvent]:
        return self.events.recent_events_for_agent(agent_id, limit)

    def recent_events_for_location(
        self, location_key: str, limit: int = 6
    ) -> list[MemoryEvent]:
        return self.events.recent_events_for_location(location_key, limit)

    def recent_relevant_events(
        self, agent_id: str, location_key: str | None, limit: int = 6
    ) -> list[MemoryEvent]:
        return self.events.recent_relevant_events(agent_id, location_key, limit)

    def recent_events_for_pair(
        self, first_agent_id: str, second_agent_id: str, limit: int = 4
    ) -> list[MemoryEvent]:
        return self.events.recent_events_for_pair(
            first_agent_id, second_agent_id, limit
        )

    def list_recent_events(self, limit: int = 20) -> list[MemoryEvent]:
        return self.events.list_recent_events(limit)

    def list_events(self, event_types: set[str] | None = None) -> list[MemoryEvent]:
        return self.events.list_events(event_types)

    def event_tally(self) -> EventTally:
        return self.events.tally()

    # Knowledge
    def upsert_relationship(self, *args, **kwargs):
        kwargs.setdefault("commit", self._batch_depth == 0)
        return self.knowledge.upsert_relationship(*args, **kwargs)

    def load_relationships(self, *args, **kwargs):
        return self.knowledge.load_relationships(*args, **kwargs)

    def find_belief(self, *args, **kwargs):
        return self.knowledge.find_belief(*args, **kwargs)

    def upsert_belief(self, *args, **kwargs):
        kwargs.setdefault("commit", self._batch_depth == 0)
        return self.knowledge.upsert_belief(*args, **kwargs)

    def load_beliefs(self, *args, **kwargs):
        return self.knowledge.load_beliefs(*args, **kwargs)

    def list_beliefs(self, *args, **kwargs):
        return self.knowledge.list_beliefs(*args, **kwargs)

    def save_belief(self, *args, **kwargs):
        kwargs.setdefault("commit", self._batch_depth == 0)
        return self.knowledge.save_belief(*args, **kwargs)

    def delete_belief(self, *args, **kwargs):
        kwargs.setdefault("commit", self._batch_depth == 0)
        return self.knowledge.delete_belief(*args, **kwargs)

    def upsert_rule(self, *args, **kwargs):
        kwargs.setdefault("commit", self._batch_depth == 0)
        return self.knowledge.upsert_rule(*args, **kwargs)

    def upsert_rule_candidate(self, *args, **kwargs):
        kwargs.setdefault("commit", self._batch_depth == 0)
        return self.knowledge.upsert_rule_candidate(*args, **kwargs)

    def list_rule_candidates(self, *args, **kwargs):
        return self.knowledge.list_rule_candidates(*args, **kwargs)

    def list_rules(self, agent_id: str, limit: int = 10):
        return self.knowledge.list_rules(agent_id, limit)

    def save_rule(self, *args, **kwargs):
        kwargs.setdefault("commit", self._batch_depth == 0)
        return self.knowledge.save_rule(*args, **kwargs)

    def delete_rule(self, *args, **kwargs):
        kwargs.setdefault("commit", self._batch_depth == 0)
        return self.knowledge.delete_rule(*args, **kwargs)

    # State
    def save_world_state(self, world: WorldState):
        self.state.save_world_state(world, commit=self._batch_depth == 0)

    def load_world_state(self) -> WorldState | None:
        return self.state.load_world_state()

    def save_agents(self, agents: list[AgentState]):
        self.state.save_agents(agents, commit=self._batch_depth == 0)

    def load_agents(self) -> list[AgentState]:
        return self.state.load_agents()

    def load_scenario(self) -> str | None:
        row = self.connection.execute("SELECT scenario FROM village").fetchone()
        return row[0] if row is not None else None

    def save_village(
        self, scenario: str, newcomer_controller: str, run_stats: dict[str, Any]
    ) -> None:
        """What a run is about; it must outlast a change of the code, unlike a checkpoint."""
        self.connection.execute(
            "INSERT OR REPLACE INTO village (id, scenario, newcomer_controller, run_stats_json) "
            "VALUES (1, ?, ?, ?)",
            (scenario, newcomer_controller, json.dumps(run_stats)),
        )

    def load_controller_and_stats(self) -> tuple[str | None, dict[str, Any] | None]:
        """The controller of newcomers and the run statistics, None where not saved."""
        row = self.connection.execute(
            "SELECT newcomer_controller, run_stats_json FROM village"
        ).fetchone()
        if row is not None:
            return row[0], json.loads(row[1]) if row[1] else None
        if self._table_columns("engine_cognitive_state"):  # before there were checkpoints
            row = self.connection.execute("SELECT payload FROM engine_cognitive_state").fetchone()
            if row is not None:
                state = json.loads(row[0])
                return state.get("newcomer_controller"), state.get("run_stats")
        return None, None

    def save_checkpoint(self, tick: int, code: str, payload: bytes) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO checkpoint (id, tick, code, payload) VALUES (1, ?, ?, ?)",
            (tick, code, payload),
        )

    def load_checkpoint(self) -> tuple[int, str, bytes] | None:
        row = self.connection.execute(
            "SELECT tick, code, payload FROM checkpoint WHERE id = 1"
        ).fetchone()
        return tuple(row) if row is not None else None

    # History (Level 4)
    def record_history_event(
        self,
        tick: int,
        event_type: str,
        summary: str,
        importance: float,
        metadata: dict = None,
    ):
        payload = (
            tick,
            event_type,
            summary,
            importance,
            json.dumps(metadata or {}, separators=(",", ":"), check_circular=False),
        )
        if self._batch_depth == 0:
            self.connection.execute(
                "INSERT INTO village_history (tick, event_type, summary, importance, metadata_json) VALUES (?, ?, ?, ?, ?)",
                payload,
            )
            self.connection.commit()
            return
        self._pending_history_events.append(payload)

    def list_history(self, limit: int = 10):
        rows = self.connection.execute(
            "SELECT * FROM village_history ORDER BY tick DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]
