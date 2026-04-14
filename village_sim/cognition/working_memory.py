from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from village_sim.agents import AgentState


class WorkingMemoryEngine:
    """Working memory - tracks current tasks and goals in progress."""

    MAX_WORKING_MEMORY = 5

    def push_task(
        self,
        agent: AgentState,
        task: str,
        subtask: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a task to working memory."""
        entry = {
            "task": task,
            "subtask": subtask,
            "tick_started": getattr(agent, "age", 0),
            "metadata": metadata or {},
        }

        if len(agent.working_memory) >= self.MAX_WORKING_MEMORY:
            agent.working_memory.pop(0)

        agent.working_memory.append(entry)

    def get_current_task(self, agent: AgentState) -> dict[str, Any] | None:
        """Get the most recent task."""
        if not agent.working_memory:
            return None
        return agent.working_memory[-1]

    def pop_task(self, agent: AgentState) -> dict[str, Any] | None:
        """Remove and return the current task."""
        if not agent.working_memory:
            return None
        return agent.working_memory.pop()

    def update_task_metadata(self, agent: AgentState, key: str, value: Any) -> None:
        """Update metadata for current task."""
        current = self.get_current_task(agent)
        if current:
            current["metadata"][key] = value

    def is_subtask_of(self, agent: AgentState, task: str) -> bool:
        """Check if current task is a subtask of given task."""
        current = self.get_current_task(agent)
        if not current:
            return False
        return current.get("subtask") == task or current.get("task") == task

    def clear_expired_tasks(
        self, agent: AgentState, current_tick: int, max_age: int = 50
    ) -> None:
        """Clear tasks that have been in memory too long."""
        valid_tasks = []
        for entry in agent.working_memory:
            age = current_tick - entry.get("tick_started", 0)
            if age < max_age:
                valid_tasks.append(entry)
        agent.working_memory = valid_tasks
