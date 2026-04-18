from __future__ import annotations

import json
from village_sim.agents.models import AgentState
from village_sim.world.models import WorldState
from village_sim.memory.repositories.base import BaseRepository


def _json_dumps(payload) -> str:
    return json.dumps(payload, separators=(",", ":"), check_circular=False)


class StateRepository(BaseRepository):
    def save_world_state(self, world: WorldState, commit: bool = True) -> None:
        payload = _json_dumps(world.to_persisted_dict())
        self.connection.execute(
            """
            INSERT INTO world_state (id, payload)
            VALUES (1, ?)
            ON CONFLICT(id)
            DO UPDATE SET payload = excluded.payload
            """,
            (payload,),
        )
        if commit:
            self.connection.commit()

    def load_world_state(self) -> WorldState | None:
        row = self.connection.execute("SELECT payload FROM world_state WHERE id = 1").fetchone()
        if row is None:
            return None
        return WorldState.from_dict(json.loads(row["payload"]))

    def save_agents(self, agents: list[AgentState], commit: bool = True) -> None:
        self.connection.executemany(
            """
            INSERT INTO agent_state (agent_id, payload)
            VALUES (?, ?)
            ON CONFLICT(agent_id)
            DO UPDATE SET payload = excluded.payload
            """,
            [(agent.agent_id, _json_dumps(agent.to_persisted_dict())) for agent in agents],
        )
        if commit:
            self.connection.commit()

    def load_agents(self) -> list[AgentState]:
        rows = self.connection.execute("SELECT payload FROM agent_state ORDER BY agent_id").fetchall()
        return [AgentState.from_dict(json.loads(row["payload"])) for row in rows]
