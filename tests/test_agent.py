"""Tests for the base Agent class."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from claude_multi_agent import Agent, AgentConfig, Tool
from tests.conftest import make_text_response, make_tool_use_response


@pytest.mark.asyncio
async def test_single_turn_text_response(mock_client: AsyncMock) -> None:
    mock_client.messages.create = AsyncMock(
        return_value=make_text_response("Hello!")
    )
    agent = Agent(AgentConfig(name="test"), client=mock_client)
    result = await agent.single_turn("Hi")

    assert result.output == "Hello!"
    assert len(result.turns) == 1
    assert result.turns[0].stop_reason == "end_turn"
    assert result.total_tokens == 150


@pytest.mark.asyncio
async def test_tool_use_loop(mock_client: AsyncMock) -> None:
    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_tool_use_response("add", {"a": 1, "b": 2}),
            make_text_response("The answer is 3"),
        ]
    )

    add_tool = Tool(lambda a, b: str(int(a) + int(b)), name="add", description="Add")
    agent = Agent(AgentConfig(name="calc"), tools=[add_tool], client=mock_client)
    result = await agent.single_turn("What is 1+2?")

    assert result.output == "The answer is 3"
    assert len(result.turns) == 2
    assert result.turns[0].tool_calls[0].name == "add"


@pytest.mark.asyncio
async def test_unknown_tool_returns_error(mock_client: AsyncMock) -> None:
    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_tool_use_response("nonexistent", {}),
            make_text_response("OK"),
        ]
    )
    agent = Agent(AgentConfig(name="test"), client=mock_client)
    result = await agent.single_turn("Do something")

    assert len(result.turns) == 2
    # The second API call should have received an error tool_result
    call_args = mock_client.messages.create.call_args_list[1]
    messages = call_args.kwargs["messages"]
    # Find the user message containing the tool_result
    tool_result_msgs = [m for m in messages if m["role"] == "user" and isinstance(m["content"], list)]
    assert len(tool_result_msgs) == 1
    assert tool_result_msgs[0]["content"][0]["is_error"] is True


@pytest.mark.asyncio
async def test_max_turns_limit(mock_client: AsyncMock) -> None:
    # Always return tool_use to test the max_turns limit
    mock_client.messages.create = AsyncMock(
        return_value=make_tool_use_response("noop", {})
    )

    noop_tool = Tool(lambda: "ok", name="noop", description="No-op")
    agent = Agent(AgentConfig(name="test"), tools=[noop_tool], client=mock_client)
    result = await agent.run(
        [{"role": "user", "content": "loop"}], max_turns=3
    )

    assert len(result.turns) == 3


@pytest.mark.asyncio
async def test_with_config_returns_new_agent(mock_client: AsyncMock) -> None:
    agent = Agent(AgentConfig(name="original", model="claude-sonnet-4-20250514"), client=mock_client)
    new_agent = agent.with_config(name="modified", temperature=0.5)

    assert new_agent.config.name == "modified"
    assert new_agent.config.temperature == 0.5
    assert new_agent.config.model == "claude-sonnet-4-20250514"
    assert agent.config.name == "original"  # original unchanged
