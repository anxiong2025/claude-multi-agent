"""Tests for the Shared State pattern."""

from __future__ import annotations

import pytest

from claude_multi_agent import (
    ConflictError,
    MaxIterations,
    SharedStateStore,
    TimeBudget,
)


# --- SharedStateStore tests ---


@pytest.mark.asyncio
async def test_basic_read_write() -> None:
    store = SharedStateStore()
    entry = await store.write("key1", "value1", author="agent_a")

    assert entry.key == "key1"
    assert entry.value == "value1"
    assert entry.version == 1

    read = await store.read("key1")
    assert read is not None
    assert read.value == "value1"


@pytest.mark.asyncio
async def test_read_nonexistent_returns_none() -> None:
    store = SharedStateStore()
    assert await store.read("missing") is None


@pytest.mark.asyncio
async def test_version_increments() -> None:
    store = SharedStateStore(conflict_strategy="last_write_wins")
    await store.write("k", "v1", author="a")
    entry = await store.write("k", "v2", author="b")
    assert entry.version == 2


@pytest.mark.asyncio
async def test_version_check_conflict() -> None:
    store = SharedStateStore(conflict_strategy="version_check")
    await store.write("k", "v1", author="agent_a")

    with pytest.raises(ConflictError) as exc_info:
        await store.write("k", "v2", author="agent_b", expected_version=0)

    assert exc_info.value.expected_version == 0
    assert exc_info.value.actual_version == 1


@pytest.mark.asyncio
async def test_version_check_passes_with_correct_version() -> None:
    store = SharedStateStore(conflict_strategy="version_check")
    await store.write("k", "v1", author="a")
    entry = await store.write("k", "v2", author="b", expected_version=1)
    assert entry.version == 2


@pytest.mark.asyncio
async def test_last_write_wins_no_conflict() -> None:
    store = SharedStateStore(conflict_strategy="last_write_wins")
    await store.write("k", "v1", author="a")
    entry = await store.write("k", "v2", author="b", expected_version=0)
    assert entry.value == "v2"


@pytest.mark.asyncio
async def test_keys() -> None:
    store = SharedStateStore()
    await store.write("a", 1, author="x")
    await store.write("b", 2, author="x")
    keys = await store.keys()
    assert sorted(keys) == ["a", "b"]


@pytest.mark.asyncio
async def test_read_all() -> None:
    store = SharedStateStore()
    await store.write("x", 10, author="a")
    await store.write("y", 20, author="b")
    state = await store.read_all()
    assert len(state) == 2
    assert state["x"].value == 10
    assert state["y"].value == 20


@pytest.mark.asyncio
async def test_history_is_append_only() -> None:
    store = SharedStateStore(conflict_strategy="last_write_wins")
    await store.write("k", "v1", author="a")
    await store.write("k", "v2", author="b")
    await store.write("k", "v3", author="a")

    assert len(store.history) == 3
    assert [e.value for e in store.history] == ["v1", "v2", "v3"]


# --- Termination condition tests ---


@pytest.mark.asyncio
async def test_time_budget() -> None:
    store = SharedStateStore()
    tb = TimeBudget(max_seconds=10.0)

    assert await tb.should_terminate(store, 1, 5.0) is False
    assert await tb.should_terminate(store, 2, 10.0) is True
    assert await tb.should_terminate(store, 3, 15.0) is True


@pytest.mark.asyncio
async def test_max_iterations() -> None:
    store = SharedStateStore()
    mi = MaxIterations(max_iterations=3)

    assert await mi.should_terminate(store, 1, 0.0) is False
    assert await mi.should_terminate(store, 2, 0.0) is False
    assert await mi.should_terminate(store, 3, 0.0) is True
