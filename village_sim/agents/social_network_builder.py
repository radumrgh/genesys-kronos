from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState
    from village_sim.agents.social_network import SocialNetworkGraph


class SocialNetworkBuilder:
    """Rebuilds the social network graph from agent relationship state.

    Called periodically to keep the graph in sync with the agents'
    trust, attachment, resentment, and family relationships.
    """

    @staticmethod
    def rebuild(agents: list[AgentState], graph: SocialNetworkGraph) -> None:
        graph._nodes.clear()
        graph._edges.clear()
        graph._outgoing.clear()
        graph._incoming.clear()
        graph._pagerank = {}
        graph._communities = {}

        for agent in agents:
            if agent.is_alive:
                graph._nodes.add(agent.agent_id)

        for agent in agents:
            if not agent.is_alive:
                continue
            # Trust edges (directed, positive)
            for other_id, trust_val in agent.trust.items():
                if trust_val > 0.1:
                    graph.add_edge(
                        agent.agent_id,
                        other_id,
                        edge_type="trust",
                        weight=trust_val,
                    )
            # Attachment edges (bidirectional, strong positive)
            for other_id, attach_val in agent.attachment.items():
                if attach_val > 0.3:
                    graph.add_edge(
                        agent.agent_id,
                        other_id,
                        edge_type="attachment",
                        weight=attach_val,
                    )
            # Resentment edges (directed, negative)
            for other_id, resent_val in agent.resentment.items():
                if resent_val > 0.3:
                    graph.add_edge(
                        agent.agent_id,
                        other_id,
                        edge_type="resentment",
                        weight=resent_val,
                    )
            # Family edges (from goal_stack or mental_models)
            for other_id, mm in agent.mental_models.items():
                if mm.get("family"):
                    graph.add_edge(
                        agent.agent_id,
                        other_id,
                        edge_type="family",
                        weight=0.9,
                    )
