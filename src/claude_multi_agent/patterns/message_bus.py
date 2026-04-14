"""Message Bus pattern: event-driven agent coordination via publish/subscribe."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Sequence

from claude_multi_agent.agent import Agent
from claude_multi_agent.hooks import AgentHooks, LoggingHooks, PatternEvent
from claude_multi_agent.tools import Tool

logger = logging.getLogger(__name__)


@dataclass
class Event:
    """A message on the bus."""

    topic: str
    payload: str
    source: str
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class BusAgentSpec:
    """An agent wired to the message bus."""

    name: str
    agent: Agent
    subscribes: tuple[str, ...]  # topics this agent listens to
    publishes: tuple[str, ...] = ()  # topics this agent may emit


@dataclass
class MessageBusResult:
    """Result of running the message bus pipeline."""

    all_events: list[Event]
    rounds: int
    total_tokens: int = 0


class MessageBus:
    """Message Bus pattern.

    Agents interact through publish and subscribe. A router delivers
    matching events to subscribed agents. Agents process events and
    may publish new ones, creating an event-driven pipeline.

    Use when: workflows emerge from events rather than predetermined
    sequences, and the agent ecosystem is likely to grow.
    """

    def __init__(
        self,
        agents: Sequence[BusAgentSpec],
        *,
        max_rounds: int = 10,
        hooks: AgentHooks | None = None,
    ) -> None:
        self.agents = {a.name: a for a in agents}
        self.max_rounds = max_rounds
        self.hooks = hooks or LoggingHooks()

    async def run(self, initial_events: list[Event]) -> MessageBusResult:
        """Run the event pipeline until no new events or max rounds."""
        total_tokens = 0
        all_events = list(initial_events)
        pending = list(initial_events)

        for round_num in range(self.max_rounds):
            if not pending:
                break

            await self.hooks.on_pattern_event(
                PatternEvent(
                    pattern="message_bus",
                    event_type="round_start",
                    agent_name="*",
                    data={"round": round_num + 1, "pending": len(pending)},
                )
            )

            # Route pending events to subscribed agents
            dispatches: dict[str, list[Event]] = {}
            for event in pending:
                for name, spec in self.agents.items():
                    if event.topic in spec.subscribes:
                        dispatches.setdefault(name, []).append(event)

            if not dispatches:
                break

            # Collect new events from this round
            new_events: list[Event] = []
            new_events_lock = asyncio.Lock()

            async def process_agent(
                name: str, events: list[Event]
            ) -> int:
                spec = self.agents[name]

                # Build publish tool that captures new events
                async def _publish(topic: str, payload: str) -> str:
                    if topic not in spec.publishes:
                        return (
                            f"Cannot publish to '{topic}'. "
                            f"Allowed topics: {list(spec.publishes)}"
                        )
                    event = Event(
                        topic=topic, payload=payload, source=name
                    )
                    async with new_events_lock:
                        new_events.append(event)
                    return f"Published to '{topic}'"

                publish_tool = Tool(
                    _publish,
                    name="publish_event",
                    description=(
                        "Publish an event to a topic on the message bus. "
                        f"Allowed topics: {list(spec.publishes)}"
                    ),
                )
                # Temporarily inject the tool
                spec.agent.tools["publish_event"] = publish_tool

                events_text = "\n\n".join(
                    f"**[{e.topic}]** from {e.source}:\n{e.payload}"
                    for e in events
                )
                prompt = (
                    f"You received the following events:\n\n{events_text}\n\n"
                    "Process these events. If your analysis produces findings "
                    "that other agents should see, use the publish_event tool "
                    "to emit new events."
                )

                await self.hooks.on_pattern_event(
                    PatternEvent(
                        pattern="message_bus",
                        event_type="agent_processing",
                        agent_name=name,
                        data={"num_events": len(events)},
                    )
                )

                result = await spec.agent.single_turn(prompt)
                return result.total_tokens

            tasks = [
                process_agent(name, events)
                for name, events in dispatches.items()
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for r in results:
                if isinstance(r, int):
                    total_tokens += r
                elif isinstance(r, Exception):
                    logger.error("Bus agent failed: %s", r)

            all_events.extend(new_events)
            pending = new_events

        return MessageBusResult(
            all_events=all_events,
            rounds=round_num + 1 if pending or dispatches else round_num,
            total_tokens=total_tokens,
        )
