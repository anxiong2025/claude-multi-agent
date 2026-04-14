"""Shared test fixtures and mock helpers."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from anthropic import AsyncAnthropic
from anthropic.types import Message, TextBlock, ToolUseBlock
from anthropic.types import Usage as APIUsage


@pytest.fixture
def mock_client() -> AsyncMock:
    """AsyncAnthropic client with mocked messages.create."""
    client = AsyncMock(spec=AsyncAnthropic)
    client.messages = AsyncMock()
    return client


def make_text_response(
    text: str,
    stop_reason: str = "end_turn",
    input_tokens: int = 100,
    output_tokens: int = 50,
) -> Message:
    """Create a mock Message with text content."""
    return Message(
        id="msg_test_001",
        type="message",
        role="assistant",
        content=[TextBlock(type="text", text=text)],
        model="claude-sonnet-4-20250514",
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=APIUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def make_tool_use_response(
    tool_name: str,
    tool_input: dict,
    tool_use_id: str = "toolu_test_001",
    text: str = "",
    input_tokens: int = 100,
    output_tokens: int = 50,
) -> Message:
    """Create a mock Message with tool_use content."""
    content: list = []
    if text:
        content.append(TextBlock(type="text", text=text))
    content.append(
        ToolUseBlock(
            type="tool_use",
            id=tool_use_id,
            name=tool_name,
            input=tool_input,
        )
    )
    return Message(
        id="msg_test_002",
        type="message",
        role="assistant",
        content=content,
        model="claude-sonnet-4-20250514",
        stop_reason="tool_use",
        stop_sequence=None,
        usage=APIUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )
