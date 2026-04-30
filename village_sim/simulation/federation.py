from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from village_sim.simulation.engine import SimulationEngine
    from village_sim.agents.models import AgentState


class FederationBus:
    """Central registry for multi-village federations with automatic discovery."""

    _instance: FederationBus | None = None

    def __init__(self):
        self.villages: dict[str, "SimulationEngine"] = {}
        self.logger = logging.getLogger("federation")

    @classmethod
    def get_instance(cls) -> "FederationBus":
        """Singleton pattern for automatic discovery within the same process."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the federation (useful for testing)."""
        cls._instance = None

    def register_village(self, village_id: str, engine: "SimulationEngine") -> None:
        """Automatically discover and register a village."""
        if village_id in self.villages:
            self.logger.warning(
                f"Village {village_id} already registered. Overwriting."
            )
        self.villages[village_id] = engine
        self.logger.info(
            f"Village '{village_id}' joined the federation. Total: {len(self.villages)}"
        )

    def deregister_village(self, village_id: str) -> None:
        if village_id in self.villages:
            del self.villages[village_id]

    def get_peers(self, village_id: str) -> list[str]:
        """Get all other villages in the federation."""
        return [vid for vid in self.villages.keys() if vid != village_id]

    def step_all(self) -> dict[str, list[str]]:
        """Advance all connected villages by one tick."""
        logs = {}
        for vid, engine in self.villages.items():
            logs[vid] = engine.step()

        self._process_inter_village_events()
        return logs

    def _process_inter_village_events(self) -> None:
        """Handle migrations and cultural exchange between villages."""
        for vid, engine in self.villages.items():
            peers = self.get_peers(vid)
            if not peers:
                continue

            for agent in list(engine.agents):
                if not agent.is_alive:
                    continue

                # Check for migration trigger (high despair, low attachment)
                if agent.despair > engine.config.migration_despair_threshold:
                    avg_attachment = sum(agent.attachment.values()) / max(
                        1, len(agent.attachment)
                    )
                    if avg_attachment < 0.3:
                        # Migrate to a random peer
                        target_vid = engine.rng.choice(peers)
                        self.migrate_agent(agent.agent_id, vid, target_vid)

    def migrate_agent(
        self, agent_id: str, source_id: str, target_id: str, is_caravan: bool = False
    ) -> bool:
        """Move an agent and its cognitive state from one village to another."""
        source_engine = self.villages.get(source_id)
        target_engine = self.villages.get(target_id)

        if not source_engine or not target_engine:
            return False

        agent_index = next(
            (i for i, a in enumerate(source_engine.agents) if a.agent_id == agent_id),
            -1,
        )
        if agent_index == -1:
            return False

        agent = source_engine.agents.pop(agent_index)

        # Phase 53b: Caravan metadata
        if is_caravan:
            agent.is_caravan = True
            agent.source_village_id = source_id
            agent.caravan_target_village_id = target_id
        else:
            # permanent migration resets source
            agent.is_caravan = False
            agent.source_village_id = None

        # 1. Extract cognitive state
        from village_sim.cognition.transfer import AgentCognitiveState

        cog_state = AgentCognitiveState.from_agent(agent, source_engine)

        # 2. Re-initialize in target engine
        # Spawn at a random edge location in target world
        target_x = target_engine.rng.choice([0, target_engine.config.width - 1])
        target_z = target_engine.rng.choice([0, target_engine.config.height - 1])
        from village_sim.world.grid import GridPosition

        agent.position = GridPosition(x=target_x, z=target_z, y=agent.position.y)
        agent.home_key = f"{target_x}_{target_z}"

        # Reset local social ties
        agent.trust.clear()
        agent.familiarity.clear()
        agent.resentment.clear()
        agent.attachment.clear()

        if not is_caravan:
            agent.despair = max(0.0, agent.despair - 0.5)  # Hope from a new start
            agent.inner_monologue.append("I have traveled far to find a new home.")
        else:
            agent.inner_monologue.append(f"I have arrived at {target_id} to trade.")

        target_engine.agents.append(agent)
        cog_state.apply_to_agent(agent, target_engine)
        agent.last_action = "migrated"

        # Cultural transmission: share myths
        self._exchange_cultural_artifacts(source_engine, target_engine, agent)

        source_engine.memory_store.record_history_event(
            source_engine.world.tick,
            "migration",
            f"{agent.name} left as {'caravan' if is_caravan else 'migrant'}.",
            0.8,
        )
        target_engine.memory_store.record_history_event(
            target_engine.world.tick,
            "migration",
            f"{agent.name} arrived from {source_id}.",
            0.8,
        )

        return True

    def start_caravan(
        self,
        agent_id: str,
        source_id: str,
        target_id: str,
        items_to_trade: dict[str, int],
    ) -> bool:
        """Begin a trade caravan trip."""
        source_engine = self.villages.get(source_id)
        if not source_engine:
            return False

        agent = next((a for a in source_engine.agents if a.agent_id == agent_id), None)
        if not agent:
            return False

        # Validate and lock items
        for item, qty in items_to_trade.items():
            if agent.inventory.get(item, 0) < qty:
                return False

        agent.caravan_inventory_delta = items_to_trade
        return self.migrate_agent(agent_id, source_id, target_id, is_caravan=True)

    def return_caravan(self, agent_id: str, current_vid: str) -> bool:
        """Return a caravan to its original village."""
        source_engine = self.villages.get(current_vid)
        if not source_engine:
            return False

        agent = next((a for a in source_engine.agents if a.agent_id == agent_id), None)
        if not agent or not agent.is_caravan or not agent.source_village_id:
            return False

        target_vid = agent.source_village_id
        return self.migrate_agent(agent_id, current_vid, target_vid, is_caravan=False)

    def _exchange_cultural_artifacts(
        self,
        source_engine: "SimulationEngine",
        target_engine: "SimulationEngine",
        carrier: "AgentState",
    ) -> None:
        """Pass myths and norms between villages via the migrating agent."""
        # 1. Myths
        source_myths = getattr(source_engine.myth_engine, "active_myths", {})
        target_myths = getattr(target_engine.myth_engine, "active_myths", {})

        for myth_id, myth in source_myths.items():
            if myth_id not in target_myths:
                # Add myth with reduced prevalence
                from village_sim.cognition.myth import ActiveMyth

                target_myths[myth_id] = ActiveMyth(
                    myth_id=myth.myth_id,
                    theme=myth.theme,
                    narrative=myth.narrative,
                    prevalence_score=0.1,  # starts low
                    origin_tick=target_engine.world.tick,
                )

    def get_federation_snapshot(self) -> dict[str, Any]:
        """Aggregate data across all villages for the UI."""
        from village_sim.simulation.snapshot import build_snapshot

        return {
            "villages": {
                vid: build_snapshot(engine) for vid, engine in self.villages.items()
            },
            "total_population": sum(
                len([a for a in e.agents if a.is_alive]) for e in self.villages.values()
            ),
            "total_villages": len(self.villages),
        }
