"""Shared State pattern: autonomous agents coordinating through a shared store."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from claude_multi_agent.agent import Agent
from claude_multi_agent.errors import ConflictError
from claude_multi_agent.hooks import AgentHooks, LoggingHooks, PatternEvent
from claude_multi_agent.tools import Tool
from claude_multi_agent.types import AgentResult

logger = logging.getLogger(__name__)


# --- Shared State Store ---


@dataclass
class StateEntry:
    """A single entry in the shared state store."""

    key: str
    value: Any
    author: str
    timestamp: float
    version: int


class SharedStateStore:
    """Thread-safe shared key-value store with versioned writes."""

    def __init__(
        self,
        conflict_strategy: str = "version_check",
    ) -> None:
        self._data: dict[str, StateEntry] = {}
        self._lock = asyncio.Lock()
        self._history: list[StateEntry] = []
        self.conflict_strategy = conflict_strategy

    async def read(self, key: str) -> StateEntry | None:
        async with self._lock:
            return self._data.get(key)

    async def read_all(self) -> dict[str, StateEntry]:
        async with self._lock:
            return dict(self._data)

    async def write(
        self,
        key: str,
        value: Any,
        author: str,
        expected_version: int | None = None,
    ) -> StateEntry:
        async with self._lock:
            existing = self._data.get(key)
            if (
                self.conflict_strategy == "version_check"
                and existing is not None
                and expected_version is not None
                and existing.version != expected_version
            ):
                raise ConflictError(
                    key=key,
                    expected_version=expected_version,
                    actual_version=existing.version,
                    author=author,
                )
            new_version = (existing.version + 1) if existing else 1
            entry = StateEntry(
                key=key,
                value=value,
                author=author,
                timestamp=time.time(),
                version=new_version,
            )
            self._data[key] = entry
            self._history.append(entry)
        return entry

    async def keys(self) -> list[str]:
        async with self._lock:
            return list(self._data.keys())

    @property
    def history(self) -> list[StateEntry]:
        return list(self._history)


# --- Termination Conditions ---


class TerminationCondition(Protocol):
    async def should_terminate(
        self, store: SharedStateStore, iteration: int, elapsed: float
    ) -> bool: ...


@dataclass
class TimeBudget:
    """Terminate after a time limit."""

    max_seconds: float

    async def should_terminate(
        self, store: SharedStateStore, iteration: int, elapsed: float
    ) -> bool:
        return elapsed >= self.max_seconds


@dataclass
class MaxIterations:
    """Terminate after a fixed number of iterations."""

    max_iterations: int

    async def should_terminate(
        self, store: SharedStateStore, iteration: int, elapsed: float
    ) -> bool:
        return iteration >= self.max_iterations


@dataclass
class ConvergenceThreshold:
    """Terminate when no new keys are written for N iterations."""

    stable_iterations: int = 2
    _prev_key_count: int = field(default=0, init=False)
    _stable_count: int = field(default=0, init=False)

    async def should_terminate(
        self, store: SharedStateStore, iteration: int, elapsed: float
    ) -> bool:
        current_keys = await store.keys()
        current_count = len(current_keys)
        if current_count == self._prev_key_count:
            self._stable_count += 1
        else:
            self._stable_count = 0
            self._prev_key_count = current_count
        return self._stable_count >= self.stable_iterations


@dataclass
class EvaluatorTermination:
    """An evaluator agent decides when to stop."""

    evaluator: Agent

    async def should_terminate(
        self, store: SharedStateStore, iteration: int, elapsed: float
    ) -> bool:
        state = await store.read_all()
        summary = "\n".join(
            f"- {k}: {v.value!r} (by {v.author}, v{v.version})"
            for k, v in state.items()
        )
        result = await self.evaluator.single_turn(
            f"Current shared state after {iteration} iterations "
            f"({elapsed:.1f}s elapsed):\n\n{summary}\n\n"
            "Should the agents stop? Respond with exactly 'STOP' or 'CONTINUE'."
        )
        return "STOP" in result.output.upper()


# --- Iteration Log ---


@dataclass
class IterationLog:
    iteration: int
    agent_outputs: dict[str, str]
    state_snapshot: dict[str, StateEntry]


@dataclass
class SharedStateResult:
    """Final result from the shared state pattern."""

    final_state: dict[str, StateEntry]
    iterations: int
    elapsed: float
    iteration_logs: list[IterationLog]
    termination_reason: str
    total_tokens: int = 0


# --- Pattern ---


class SharedStatePattern:
    """Shared State pattern: autonomous agents reading/writing a shared store.

    No central coordinator. Each agent runs in a loop, reading state,
    doing work, writing results. Termination is driven by conditions.
    """

    def __init__(
        self,
        agents: Sequence[Agent],
        store: SharedStateStore | None = None,
        termination_conditions: Sequence[TerminationCondition] = (),
        *,
        agent_instructions: dict[str, str] | None = None,
        max_agent_turns: int = 5,
        hooks: AgentHooks | None = None,
    ) -> None:
        if not termination_conditions:
            raise ValueError("At least one termination condition is required")
        self.agents = {a.config.name: a for a in agents}
        self.store = store or SharedStateStore()
        self.termination_conditions = list(termination_conditions)
        self.agent_instructions = agent_instructions or {}
        self.max_agent_turns = max_agent_turns
        self.hooks = hooks or LoggingHooks()

        self._inject_state_tools()

    def _inject_state_tools(self) -> None:
        """Add read_state, write_state, list_state_keys tools to each agent."""
        for agent in self.agents.values():
            agent_name = agent.config.name

            async def _read(key: str, _name: str = agent_name) -> str:
                entry = await self.store.read(key)
                if entry is None:
                    return f"Key '{key}' not found"
                return (
                    f"key={entry.key}, value={entry.value!r}, "
                    f"author={entry.author}, version={entry.version}"
                )

            async def _write(
                key: str, value: str, _name: str = agent_name
            ) -> str:
                entry = await self.store.write(key, value, author=_name)
                return f"Written key='{key}', version={entry.version}"

            async def _list_keys(_name: str = agent_name) -> str:
                keys = await self.store.keys()
                return ", ".join(keys) if keys else "(empty)"

            read_tool = Tool(
                _read,
                name="read_state",
                description="Read a key from the shared state store.",
            )
            write_tool = Tool(
                _write,
                name="write_state",
                description="Write a key-value pair to the shared state store.",
            )
            list_tool = Tool(
                _list_keys,
                name="list_state_keys",
                description="List all keys in the shared state store.",
            )
            agent.tools.update(
                {t.name: t for t in [read_tool, write_tool, list_tool]}
            )

    async def run(self) -> SharedStateResult:
        """Run all agents concurrently until a termination condition is met."""
        start_time = time.time()
        iteration = 0
        logs: list[IterationLog] = []
        total_tokens = 0

        while True:
            iteration += 1
            elapsed = time.time() - start_time

            # Check termination
            for condition in self.termination_conditions:
                if await condition.should_terminate(
                    self.store, iteration, elapsed
                ):
                    return SharedStateResult(
                        final_state=await self.store.read_all(),
                        iterations=iteration - 1,
                        elapsed=elapsed,
                        iteration_logs=logs,
                        termination_reason=type(condition).__name__,
                        total_tokens=total_tokens,
                    )

            await self.hooks.on_pattern_event(
                PatternEvent(
                    pattern="shared_state",
                    event_type="iteration_start",
                    agent_name="*",
                    data={"iteration": iteration},
                )
            )

            # Run all agents concurrently
            async def run_agent(name: str, agent: Agent) -> tuple[str, str, int]:
                instruction = self.agent_instructions.get(name, "")
                prompt = (
                    f"Iteration {iteration}. {instruction}\n\n"
                    "Use read_state, write_state, and list_state_keys tools "
                    "to collaborate with other agents through the shared state."
                )
                try:
                    result = await agent.run(
                        [{"role": "user", "content": prompt}],
                        max_turns=self.max_agent_turns,
                    )
                    return name, result.output, result.total_tokens
                except Exception as exc:
                    logger.error("Agent '%s' failed: %s", name, exc)
                    return name, f"Error: {exc}", 0

            tasks = [
                run_agent(name, agent)
                for name, agent in self.agents.items()
            ]
            results = await asyncio.gather(*tasks)

            agent_outputs: dict[str, str] = {}
            for name, output, tokens in results:
                agent_outputs[name] = output
                total_tokens += tokens

            logs.append(
                IterationLog(
                    iteration=iteration,
                    agent_outputs=agent_outputs,
                    state_snapshot=await self.store.read_all(),
                )
            )
