"""Shared types for claude-multi-agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from anthropic.types import ToolParam

ModelName = str


@dataclass(frozen=True)
class AgentConfig:
    """Immutable configuration for an agent."""

    name: str
    model: ModelName = "claude-sonnet-4-20250514"
    system_prompt: str = ""
    tools: Sequence[ToolParam] = ()
    max_tokens: int = 4096
    temperature: float = 0.0


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool call from a response."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    """Token usage for a single turn."""

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


@dataclass
class Turn:
    """One request-response cycle with the API."""

    response_text: str
    tool_calls: list[ToolCall]
    usage: Usage
    stop_reason: str


@dataclass
class AgentResult:
    """Final output from any agent run."""

    output: str
    turns: list[Turn]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return sum(
            t.usage.input_tokens + t.usage.output_tokens for t in self.turns
        )
