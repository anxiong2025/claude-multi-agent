"""Tests for the Tool definition helper."""

from __future__ import annotations

import pytest

from claude_multi_agent import Tool, tool


def test_tool_from_function() -> None:
    def greet(name: str, excited: bool) -> str:
        """Say hello."""
        return f"Hello, {name}{'!' if excited else '.'}"

    t = Tool(greet)
    assert t.name == "greet"
    assert t.description == "Say hello."

    param = t.to_param()
    assert param["name"] == "greet"
    schema = param["input_schema"]
    assert "name" in schema["properties"]
    assert "excited" in schema["properties"]
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["excited"]["type"] == "boolean"
    assert "name" in schema["required"]
    assert "excited" in schema["required"]


def test_tool_with_defaults() -> None:
    def search(query: str, limit: int = 10) -> str:
        return f"Searching: {query} (limit={limit})"

    t = Tool(search)
    schema = t.to_param()["input_schema"]
    assert "query" in schema["required"]
    assert "limit" not in schema["required"]


@pytest.mark.asyncio
async def test_tool_execute_sync_function() -> None:
    def add(a: int, b: int) -> int:
        return a + b

    t = Tool(add, name="add")
    result = await t.execute(a=1, b=2)
    assert result == "3"  # JSON serialized


@pytest.mark.asyncio
async def test_tool_execute_async_function() -> None:
    async def fetch(url: str) -> str:
        return f"fetched: {url}"

    t = Tool(fetch)
    result = await t.execute(url="https://example.com")
    assert result == "fetched: https://example.com"


def test_tool_decorator() -> None:
    @tool(name="my_tool", description="A custom tool")
    def do_work(input: str) -> str:
        return input.upper()

    assert isinstance(do_work, Tool)
    assert do_work.name == "my_tool"
    assert do_work.description == "A custom tool"
