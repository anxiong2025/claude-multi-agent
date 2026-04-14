"""Custom exceptions for claude-multi-agent."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from claude_multi_agent.patterns.generator_verifier import IterationRecord


class ClaudeMultiAgentError(Exception):
    """Base exception for the framework."""


class MaxIterationsExceeded(ClaudeMultiAgentError):
    """Generator-Verifier exhausted all iterations without acceptance."""

    def __init__(self, history: list[IterationRecord]) -> None:
        self.history = history
        super().__init__(
            f"Max iterations ({len(history)}) reached without passing verification"
        )


class ConflictError(ClaudeMultiAgentError):
    """Optimistic concurrency conflict in SharedStateStore."""

    def __init__(
        self,
        key: str,
        expected_version: int,
        actual_version: int,
        author: str,
    ) -> None:
        self.key = key
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.author = author
        super().__init__(
            f"Conflict on key '{key}': expected version {expected_version}, "
            f"found {actual_version} (write by '{author}')"
        )


class SubagentError(ClaudeMultiAgentError):
    """A subagent failed during orchestrator dispatch."""

    def __init__(self, subagent_name: str, original_error: Exception) -> None:
        self.subagent_name = subagent_name
        self.original_error = original_error
        super().__init__(f"Subagent '{subagent_name}' failed: {original_error}")
