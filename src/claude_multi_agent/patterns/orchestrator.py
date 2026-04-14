"""Orchestrator-Subagent pattern: dynamic task decomposition with parallel dispatch."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

from anthropic.types import MessageParam

from claude_multi_agent.agent import Agent
from claude_multi_agent.errors import SubagentError
from claude_multi_agent.hooks import AgentHooks, LoggingHooks, PatternEvent
from claude_multi_agent.types import AgentResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubagentSpec:
    """Definition of a specialized subagent."""

    name: str
    agent: Agent
    description: str


@dataclass
class SubtaskAssignment:
    """A task assigned by the orchestrator to a subagent."""

    subagent_name: str
    task_description: str
    context: str = ""


@dataclass
class SubtaskResult:
    """Result from a subagent execution."""

    subagent_name: str
    task_description: str
    output: str
    agent_result: AgentResult


@dataclass
class OrchestratorResult:
    """Final synthesized result."""

    output: str
    plan: list[SubtaskAssignment]
    subtask_results: list[SubtaskResult]
    total_tokens: int = 0


class Orchestrator:
    """Orchestrator-Subagent pattern.

    A lead agent decomposes tasks, dispatches to specialized subagents
    (each with their own context window and tools), and synthesizes results.
    """

    def __init__(
        self,
        orchestrator_agent: Agent,
        subagents: Sequence[SubagentSpec],
        *,
        max_parallel: int | None = None,
        hooks: AgentHooks | None = None,
    ) -> None:
        self.orchestrator = orchestrator_agent
        self.subagents = {s.name: s for s in subagents}
        self.max_parallel = max_parallel
        self.hooks = hooks or LoggingHooks()

    async def run(self, task: str) -> OrchestratorResult:
        """Execute: plan -> dispatch -> synthesize."""
        total_tokens = 0

        # Phase 1: Ask the orchestrator to create a plan
        plan_prompt = self._build_plan_prompt(task)
        plan_result = await self.orchestrator.run(
            [{"role": "user", "content": plan_prompt}], max_turns=1
        )
        total_tokens += plan_result.total_tokens

        assignments = self._parse_plan(plan_result.output)

        await self.hooks.on_pattern_event(
            PatternEvent(
                pattern="orchestrator",
                event_type="plan_complete",
                agent_name=self.orchestrator.config.name,
                data={
                    "num_subtasks": len(assignments),
                    "subagents": [a.subagent_name for a in assignments],
                },
            )
        )

        # Phase 2: Parallel dispatch
        subtask_results = await self._dispatch_all(assignments)
        for sr in subtask_results:
            total_tokens += sr.agent_result.total_tokens

        # Phase 3: Synthesis
        synthesis_prompt = self._build_synthesis_prompt(task, subtask_results)
        synthesis_result = await self.orchestrator.run(
            [{"role": "user", "content": synthesis_prompt}], max_turns=1
        )
        total_tokens += synthesis_result.total_tokens

        return OrchestratorResult(
            output=synthesis_result.output,
            plan=assignments,
            subtask_results=subtask_results,
            total_tokens=total_tokens,
        )

    def _build_plan_prompt(self, task: str) -> str:
        catalog = "\n".join(
            f'- "{name}": {spec.description}'
            for name, spec in self.subagents.items()
        )
        return (
            "## Task\n"
            f"{task}\n\n"
            "## Available Subagents\n"
            f"{catalog}\n\n"
            "## Instructions\n"
            "Decompose this task into subtasks for the available subagents. "
            "Respond with ONLY a JSON array of assignments:\n"
            '[{"subagent_name": "<name>", "task_description": "<what to do>", '
            '"context": "<optional context>"}]'
        )

    def _parse_plan(self, raw: str) -> list[SubtaskAssignment]:
        try:
            text = raw.strip()
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()
            data = json.loads(text)
            assignments = []
            for item in data:
                name = item["subagent_name"]
                if name not in self.subagents:
                    logger.warning("Unknown subagent '%s', skipping", name)
                    continue
                assignments.append(
                    SubtaskAssignment(
                        subagent_name=name,
                        task_description=item["task_description"],
                        context=item.get("context", ""),
                    )
                )
            return assignments
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.error("Failed to parse orchestrator plan: %s", exc)
            return []

    async def _dispatch_all(
        self, assignments: list[SubtaskAssignment]
    ) -> list[SubtaskResult]:
        semaphore = asyncio.Semaphore(
            self.max_parallel or len(assignments) or 1
        )

        async def run_one(assignment: SubtaskAssignment) -> SubtaskResult:
            async with semaphore:
                spec = self.subagents[assignment.subagent_name]

                await self.hooks.on_pattern_event(
                    PatternEvent(
                        pattern="orchestrator",
                        event_type="subagent_dispatched",
                        agent_name=assignment.subagent_name,
                        data={"task": assignment.task_description},
                    )
                )

                prompt = assignment.task_description
                if assignment.context:
                    prompt = f"Context: {assignment.context}\n\nTask: {prompt}"

                try:
                    result = await spec.agent.run(
                        [{"role": "user", "content": prompt}]
                    )
                except Exception as exc:
                    raise SubagentError(
                        assignment.subagent_name, exc
                    ) from exc

                await self.hooks.on_pattern_event(
                    PatternEvent(
                        pattern="orchestrator",
                        event_type="subagent_complete",
                        agent_name=assignment.subagent_name,
                        data={"tokens": result.total_tokens},
                    )
                )

                return SubtaskResult(
                    subagent_name=assignment.subagent_name,
                    task_description=assignment.task_description,
                    output=result.output,
                    agent_result=result,
                )

        results = await asyncio.gather(
            *[run_one(a) for a in assignments], return_exceptions=True
        )

        successful: list[SubtaskResult] = []
        for r in results:
            if isinstance(r, Exception):
                logger.error("Subagent failed: %s", r)
            else:
                successful.append(r)
        return successful

    def _build_synthesis_prompt(
        self, task: str, results: list[SubtaskResult]
    ) -> str:
        results_block = "\n\n---\n\n".join(
            f"### {r.subagent_name}: {r.task_description}\n\n{r.output}"
            for r in results
        )
        return (
            "## Original Task\n"
            f"{task}\n\n"
            "## Subagent Results\n"
            f"{results_block}\n\n"
            "## Instructions\n"
            "Synthesize these results into a single coherent response "
            "that fully addresses the original task."
        )
