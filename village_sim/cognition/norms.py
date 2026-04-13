from __future__ import annotations
from typing import TYPE_CHECKING
import collections

if TYPE_CHECKING:
    from village_sim.memory.store import MemoryStore

class NormsEngine:
    """Detects and manages emergent social norms. (Level 4)"""
    
    def __init__(self, memory_store: MemoryStore):
        self.memory_store = memory_store
        self.active_norms: set[str] = set()

    def update_norms(self):
        """Identifies rules that have widespread adoption (>60% of population)."""
        all_rules = self.memory_store.connection.execute("SELECT rule_text FROM rules").fetchall()
        rule_texts = [row["rule_text"] for row in all_rules]
        
        if not rule_texts:
            return
            
        counts = collections.Counter(rule_texts)
        total_agents = self.memory_store.connection.execute("SELECT COUNT(DISTINCT agent_id) FROM agent_state").fetchone()[0]
        
        THRESHOLD = 0.6
        new_norms = set()
        for rule, count in counts.items():
            if count / max(1, total_agents) >= THRESHOLD:
                new_norms.add(rule)
        
        self.active_norms = new_norms

    def get_norm_compliance_bonus(self, agent_id: str, plan_rules: list[str]) -> float:
        """Returns a bonus/penalty based on compliance with active norms."""
        # This can be used in the utility engine or planner to encourage prosocial behavior
        return 0.1 * len(set(plan_rules) & self.active_norms)
