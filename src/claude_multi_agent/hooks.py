"""Observability hooks for monitoring agent behavior."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from claude_multi_agent.types import Turn


@dataclass
class PatternEvent:
    """Structured event emitted by pattern implementations."""

    pattern: str
    event_type: str
    agent_name: str
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class AgentHooks:
    """Base hooks with no-op defaults. Subclass and override what you need."""

    async def on_turn_start(self, agent_name: str, messages: list[Any]) -> None:
        pass

    async def on_turn_end(self, agent_name: str, turn: Turn) -> None:
        pass

    async def on_tool_start(self, tool_name: str, tool_input: dict[str, Any]) -> None:
        pass

    async def on_tool_end(self, tool_name: str, output: str) -> None:
        pass

    async def on_pattern_event(self, event: PatternEvent) -> None:
        pass


class LoggingHooks(AgentHooks):
    """Reference implementation: logs all events via stdlib logging."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger("claude_multi_agent")

    async def on_turn_start(self, agent_name: str, messages: list[Any]) -> None:
        self.logger.info("[%s] Turn start (%d messages)", agent_name, len(messages))

    async def on_turn_end(self, agent_name: str, turn: Turn) -> None:
        self.logger.info(
            "[%s] Turn end: %d+%d tokens, stop=%s",
            agent_name,
            turn.usage.input_tokens,
            turn.usage.output_tokens,
            turn.stop_reason,
        )

    async def on_tool_start(self, tool_name: str, tool_input: dict[str, Any]) -> None:
        self.logger.debug("[tool] %s called with %s", tool_name, tool_input)

    async def on_tool_end(self, tool_name: str, output: str) -> None:
        self.logger.debug("[tool] %s returned (%d chars)", tool_name, len(output))

    async def on_pattern_event(self, event: PatternEvent) -> None:
        self.logger.info(
            "[%s:%s] %s: %s",
            event.pattern,
            event.agent_name,
            event.event_type,
            event.data,
        )
