"""Tests for the Orchestrator-Subagent pattern."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from claude_multi_agent import Agent, AgentConfig, Orchestrator, SubagentSpec
from tests.conftest import make_text_response


def _plan_json(assignments: list[dict]) -> str:
    return json.dumps(assignments)


@pytest.mark.asyncio
async def test_plan_dispatch_synthesize(mock_client: AsyncMock) -> None:
    plan = _plan_json(
        [
            {
                "subagent_name": "security",
                "task_description": "Check for SQL injection",
            },
            {
                "subagent_name": "performance",
                "task_description": "Check query complexity",
            },
        ]
    )

    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_text_response(plan),                    # orchestrator plan
            make_text_response("No SQL injection found"),  # security subagent
            make_text_response("O(n) complexity"),         # performance subagent
            make_text_response("Review complete: all good"),  # synthesis
        ]
    )

    orch = Orchestrator(
        orchestrator_agent=Agent(AgentConfig(name="lead"), client=mock_client),
        subagents=[
            SubagentSpec(
                name="security",
                agent=Agent(AgentConfig(name="security"), client=mock_client),
                description="Security review",
            ),
            SubagentSpec(
                name="performance",
                agent=Agent(AgentConfig(name="performance"), client=mock_client),
                description="Performance review",
            ),
        ],
    )
    result = await orch.run("Review this code")

    assert result.output == "Review complete: all good"
    assert len(result.plan) == 2
    assert len(result.subtask_results) == 2


@pytest.mark.asyncio
async def test_unknown_subagent_skipped(mock_client: AsyncMock) -> None:
    plan = _plan_json(
        [
            {
                "subagent_name": "real_agent",
                "task_description": "Do work",
            },
            {
                "subagent_name": "nonexistent",
                "task_description": "Should be skipped",
            },
        ]
    )

    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_text_response(plan),
            make_text_response("Work done"),
            make_text_response("Synthesized"),
        ]
    )

    orch = Orchestrator(
        orchestrator_agent=Agent(AgentConfig(name="lead"), client=mock_client),
        subagents=[
            SubagentSpec(
                name="real_agent",
                agent=Agent(AgentConfig(name="real"), client=mock_client),
                description="A real agent",
            ),
        ],
    )
    result = await orch.run("Do something")

    assert len(result.plan) == 1  # nonexistent was filtered
    assert result.plan[0].subagent_name == "real_agent"


@pytest.mark.asyncio
async def test_empty_plan(mock_client: AsyncMock) -> None:
    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_text_response("[]"),               # empty plan
            make_text_response("Nothing to review"),  # synthesis
        ]
    )

    orch = Orchestrator(
        orchestrator_agent=Agent(AgentConfig(name="lead"), client=mock_client),
        subagents=[
            SubagentSpec(
                name="agent_a",
                agent=Agent(AgentConfig(name="a"), client=mock_client),
                description="Agent A",
            ),
        ],
    )
    result = await orch.run("Review this")

    assert len(result.plan) == 0
    assert len(result.subtask_results) == 0


@pytest.mark.asyncio
async def test_subagent_failure_handled(mock_client: AsyncMock) -> None:
    """When a subagent raises, it should be logged but not crash the system."""
    plan = _plan_json(
        [
            {"subagent_name": "good", "task_description": "Work"},
            {"subagent_name": "bad", "task_description": "Fail"},
        ]
    )

    call_count = 0

    async def side_effect(**kwargs):
        nonlocal call_count
        call_count += 1
        messages = kwargs.get("messages", [])
        content = messages[0]["content"] if messages else ""

        if call_count == 1:
            return make_text_response(plan)
        if "Fail" in str(content):
            raise RuntimeError("Subagent crashed")
        if call_count >= 3:
            return make_text_response("Partial synthesis")
        return make_text_response("Good result")

    mock_client.messages.create = AsyncMock(side_effect=side_effect)

    orch = Orchestrator(
        orchestrator_agent=Agent(AgentConfig(name="lead"), client=mock_client),
        subagents=[
            SubagentSpec(
                name="good",
                agent=Agent(AgentConfig(name="good"), client=mock_client),
                description="Works fine",
            ),
            SubagentSpec(
                name="bad",
                agent=Agent(AgentConfig(name="bad"), client=mock_client),
                description="Will fail",
            ),
        ],
    )
    result = await orch.run("Do stuff")

    # Should still get a result despite one subagent failing
    assert len(result.subtask_results) == 1
    assert result.subtask_results[0].subagent_name == "good"
