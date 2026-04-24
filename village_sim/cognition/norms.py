from __future__ import annotations
from typing import TYPE_CHECKING, Any
import collections
from dataclasses import dataclass, field

if TYPE_CHECKING:
    from village_sim.memory.store import MemoryStore
    from village_sim.agents.models import AgentState

@dataclass
class Taboo:
    rule_text: str
    severity: float  # 0 to 1
    fear_weight: float
    disgust_weight: float
    source_agent_id: str | None = None

class NormsEngine:
    """Phase 45: Social Norm Propagation & Taboo Formation.
    
    Manages the emergence of social taboos from observed violations.
    """
    
    def __init__(self, memory_store: MemoryStore):
        self.memory_store = memory_store
        self.active_norms: dict[str, float] = {}  # rule -> prevalence
        self.taboos: dict[str, Taboo] = {}

    def update_norms(self):
        """Identifies rules that have widespread adoption (>60% of population)."""
        all_rules = self.memory_store.connection.execute("SELECT rule_text FROM rules").fetchall()
        rule_texts = [row["rule_text"] for row in all_rules]
        
        if not rule_texts:
            return
            
        counts = collections.Counter(rule_texts)
        total_agents = self.memory_store.connection.execute("SELECT COUNT(DISTINCT agent_id) FROM agent_state").fetchone()[0]
        
        THRESHOLD = 0.5  # Lowered for faster emergence
        for rule, count in counts.items():
            prevalence = count / max(1, total_agents)
            if prevalence >= THRESHOLD:
                self.active_norms[rule] = prevalence
            elif rule in self.active_norms:
                del self.active_norms[rule]

    def observe_violation(self, observer: AgentState, actor: AgentState, action: str) -> str | None:
        """Called when an agent observes another agent's action.
        
        If the action violates an active norm, the observer may form a taboo.
        """
        violated_norm = None
        for norm_text in self.active_norms:
            # Simple keyword matching for norm violations (e.g., "don't gather at night")
            if "don't" in norm_text.lower() and action.lower() in norm_text.lower():
                violated_norm = norm_text
                break
            # Anti-theft norms
            if "steal" in norm_text.lower() and "take" in action.lower():
                violated_norm = norm_text
                break

        if violated_norm:
            # Observer reacts: decrease trust, increase fear
            observer.update_trust(actor.agent_id, -0.2)
            observer.update_emotions(fear_delta=0.05, calm_delta=-0.05)
            
            # Form or strengthen internal taboo
            if violated_norm not in self.taboos:
                self.taboos[violated_norm] = Taboo(
                    rule_text=violated_norm,
                    severity=0.5,
                    fear_weight=0.2,
                    disgust_weight=0.3,
                    source_agent_id=actor.agent_id
                )
            else:
                self.taboos[violated_norm].severity = min(1.0, self.taboos[violated_norm].severity + 0.1)
                
            return f"Observed {actor.name} violate norm: {violated_norm}"
        
        return None

    def get_norm_compliance_bonus(self, agent_id: str, plan_rules: list[str]) -> float:
        """Returns a bonus/penalty based on compliance with active norms."""
        score = 0.1 * len(set(plan_rules) & set(self.active_norms.keys()))
        # Penalize taboos heavily
        taboo_penalty = sum(2.0 for r in plan_rules if r in self.taboos)
        return score - taboo_penalty
