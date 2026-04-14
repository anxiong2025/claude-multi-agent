"""Tests for the Generator-Verifier pattern."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from claude_multi_agent import (
    Agent,
    AgentConfig,
    GeneratorVerifier,
    MaxIterationsExceeded,
    VerificationCriterion,
)
from tests.conftest import make_text_response


def _verification_json(passed: bool, score: float = 1.0) -> str:
    return json.dumps(
        {
            "passed": passed,
            "criteria_results": {
                "correctness": {
                    "passed": passed,
                    "score": score,
                    "reasoning": "Looks good" if passed else "Has issues",
                }
            },
            "feedback": "" if passed else "Please fix the issues",
            "confidence": 0.9,
        }
    )


@pytest.mark.asyncio
async def test_passes_on_first_try(mock_client: AsyncMock) -> None:
    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_text_response("def sieve(n): pass"),
            make_text_response(_verification_json(True)),
        ]
    )
    gv = GeneratorVerifier(
        generator=Agent(AgentConfig(name="gen"), client=mock_client),
        verifier=Agent(AgentConfig(name="ver"), client=mock_client),
        criteria=[
            VerificationCriterion(name="correctness", description="Code is correct")
        ],
    )
    result = await gv.run("write a sieve")

    assert result.accepted is True
    assert result.iterations == 1
    assert len(result.history) == 1


@pytest.mark.asyncio
async def test_retries_then_passes(mock_client: AsyncMock) -> None:
    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_text_response("def sieve(n): return []"),       # gen attempt 1
            make_text_response(_verification_json(False, 0.3)),  # ver reject
            make_text_response("def sieve(n): ...correct..."),   # gen attempt 2
            make_text_response(_verification_json(True, 1.0)),   # ver accept
        ]
    )
    gv = GeneratorVerifier(
        generator=Agent(AgentConfig(name="gen"), client=mock_client),
        verifier=Agent(AgentConfig(name="ver"), client=mock_client),
        criteria=[
            VerificationCriterion(name="correctness", description="Code is correct")
        ],
        max_iterations=3,
    )
    result = await gv.run("write a sieve")

    assert result.accepted is True
    assert result.iterations == 2


@pytest.mark.asyncio
async def test_exhausts_iterations_best_effort(mock_client: AsyncMock) -> None:
    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_text_response("attempt 1"),
            make_text_response(_verification_json(False, 0.2)),
            make_text_response("attempt 2"),
            make_text_response(_verification_json(False, 0.5)),
        ]
    )
    gv = GeneratorVerifier(
        generator=Agent(AgentConfig(name="gen"), client=mock_client),
        verifier=Agent(AgentConfig(name="ver"), client=mock_client),
        criteria=[
            VerificationCriterion(name="correctness", description="Code is correct")
        ],
        max_iterations=2,
        fallback="best_effort",
    )
    result = await gv.run("write something")

    assert result.accepted is False
    assert result.iterations == 2
    assert result.output == "attempt 2"  # higher score


@pytest.mark.asyncio
async def test_raise_fallback(mock_client: AsyncMock) -> None:
    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_text_response("bad code"),
            make_text_response(_verification_json(False, 0.1)),
        ]
    )
    gv = GeneratorVerifier(
        generator=Agent(AgentConfig(name="gen"), client=mock_client),
        verifier=Agent(AgentConfig(name="ver"), client=mock_client),
        criteria=[
            VerificationCriterion(name="correctness", description="Code is correct")
        ],
        max_iterations=1,
        fallback="raise",
    )
    with pytest.raises(MaxIterationsExceeded):
        await gv.run("write something")


@pytest.mark.asyncio
async def test_handles_unparseable_verification(mock_client: AsyncMock) -> None:
    mock_client.messages.create = AsyncMock(
        side_effect=[
            make_text_response("some code"),
            make_text_response("I can't parse this as JSON!"),  # bad verifier output
        ]
    )
    gv = GeneratorVerifier(
        generator=Agent(AgentConfig(name="gen"), client=mock_client),
        verifier=Agent(AgentConfig(name="ver"), client=mock_client),
        criteria=[
            VerificationCriterion(name="correctness", description="Code is correct")
        ],
        max_iterations=1,
        fallback="last",
    )
    result = await gv.run("write something")

    assert result.accepted is False
    assert result.output == "some code"
