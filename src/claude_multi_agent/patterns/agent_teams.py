"""Agent Teams pattern: persistent workers with accumulated context."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Sequence

from claude_multi_agent.agent import Agent
from claude_multi_agent.hooks import AgentHooks, LoggingHooks, PatternEvent
from claude_multi_agent.types import AgentResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TaskItem:
    """A unit of work for a teammate to claim."""

    id: str
    description: str
    context: str = ""


class TaskQueue:
    """Async-safe task queue that teammates claim from."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[TaskItem] = asyncio.Queue()
        self._results: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def push(self, task: TaskItem) -> None:
        await self._queue.put(task)

    async def claim(self) -> TaskItem | None:
        try:
            return self._queue.get_nowait()
        except asyncio.QueueEmpty:
            return None

    async def complete(self, task_id: str, result: str) -> None:
        async with self._lock:
            self._results[task_id] = result

    @property
    def results(self) -> dict[str, str]:
        return dict(self._results)

    @property
    def empty(self) -> bool:
        return self._queue.empty()


@dataclass(frozen=True)
class TeammateSpec:
    """Definition of a persistent team worker."""

    name: str
    agent: Agent
    description: str


@dataclass
class TeamResult:
    """Final result from the agent team."""

    output: str
    task_results: dict[str, str]
    total_tokens: int = 0


class AgentTeam:
    """Agent Teams pattern.

    A coordinator assigns work to persistent teammates that claim tasks
    from a shared queue. Unlike Orchestrator-Subagent where subagents
    terminate after one task, teammates stay alive across multiple
    assignments and accumulate context over time.

    Use when: subtasks benefit from sustained multi-step work, workers
    need to build domain familiarity across related assignments.
    """

    def __init__(
        self,
        coordinator: Agent,
        teammates: Sequence[TeammateSpec],
        *,
        hooks: AgentHooks | None = None,
    ) -> None:
        self.coordinator = coordinator
        self.teammates = {t.name: t for t in teammates}
        self.hooks = hooks or LoggingHooks()

    async def run(self, tasks: list[str]) -> TeamResult:
        """Assign tasks to teammates, collect results, synthesize."""
        total_tokens = 0
        queue = TaskQueue()

        for i, task in enumerate(tasks):
            await queue.push(TaskItem(id=f"task_{i}", description=task))

        # Teammates claim and process tasks, keeping conversation history
        async def run_teammate(spec: TeammateSpec) -> int:
            tokens = 0
            messages: list[dict] = []  # persistent context across tasks

            while True:
                task_item = await queue.claim()
                if task_item is None:
                    break

                await self.hooks.on_pattern_event(
                    PatternEvent(
                        pattern="agent_teams",
                        event_type="task_claimed",
                        agent_name=spec.name,
                        data={"task_id": task_item.id},
                    )
                )

                # Append to existing conversation (context accumulates)
                prompt = f"New task assignment:\n{task_item.description}"
                if task_item.context:
                    prompt = f"Context: {task_item.context}\n\n{prompt}"
                messages.append({"role": "user", "content": prompt})

                result = await spec.agent.run(messages)
                tokens += result.total_tokens

                # Keep assistant response in history for future tasks
                messages.append({"role": "assistant", "content": result.output})

                await queue.complete(task_item.id, result.output)

                await self.hooks.on_pattern_event(
                    PatternEvent(
                        pattern="agent_teams",
                        event_type="task_complete",
                        agent_name=spec.name,
                        data={
                            "task_id": task_item.id,
                            "tokens": result.total_tokens,
                        },
                    )
                )

            return tokens

        worker_results = await asyncio.gather(
            *[run_teammate(spec) for spec in self.teammates.values()],
            return_exceptions=True,
        )

        for r in worker_results:
            if isinstance(r, int):
                total_tokens += r
            elif isinstance(r, Exception):
                logger.error("Teammate failed: %s", r)

        # Coordinator synthesizes all results
        task_results = queue.results
        synthesis_prompt = self._build_synthesis_prompt(tasks, task_results)
        synthesis = await self.coordinator.single_turn(synthesis_prompt)
        total_tokens += synthesis.total_tokens

        return TeamResult(
            output=synthesis.output,
            task_results=task_results,
            total_tokens=total_tokens,
        )

    def _build_synthesis_prompt(
        self, original_tasks: list[str], task_results: dict[str, str]
    ) -> str:
        results_block = "\n\n---\n\n".join(
            f"### Task: {task}\n\n{task_results.get(f'task_{i}', 'No result')}"
            for i, task in enumerate(original_tasks)
        )
        return (
            "## Completed Task Results\n\n"
            f"{results_block}\n\n"
            "## Instructions\n"
            "All tasks have been completed by the team. "
            "Synthesize these results into a coherent final output."
        )
