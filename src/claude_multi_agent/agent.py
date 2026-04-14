"""Base Agent: wraps the Anthropic API with an agentic tool-use loop."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from anthropic import AsyncAnthropic
from anthropic.types import Message, MessageParam, TextBlock, ToolUseBlock

from claude_multi_agent.hooks import AgentHooks
from claude_multi_agent.tools import Tool
from claude_multi_agent.types import AgentConfig, AgentResult, ToolCall, Turn, Usage


class Agent:
    """A single Claude agent with tools and a system prompt.

    This is a composable unit, not a base class. Pattern classes
    (GeneratorVerifier, Orchestrator, SharedStatePattern) compose agents.
    """

    def __init__(
        self,
        config: AgentConfig,
        tools: Sequence[Tool] = (),
        client: AsyncAnthropic | None = None,
        hooks: AgentHooks | None = None,
    ) -> None:
        self.config = config
        self.tools: dict[str, Tool] = {t.name: t for t in tools}
        self.client = client or AsyncAnthropic()
        self.hooks = hooks or AgentHooks()

    def with_config(self, **overrides: object) -> Agent:
        """Return a new Agent with updated config fields."""
        new_config = replace(self.config, **overrides)  # type: ignore[arg-type]
        return Agent(
            config=new_config,
            tools=list(self.tools.values()),
            client=self.client,
            hooks=self.hooks,
        )

    async def run(
        self,
        messages: list[MessageParam],
        *,
        max_turns: int = 10,
    ) -> AgentResult:
        """Execute the agent loop: call API, handle tool use, repeat."""
        messages = list(messages)  # don't mutate caller's list
        turns: list[Turn] = []
        tool_params = [t.to_param() for t in self.tools.values()]

        for _ in range(max_turns):
            await self.hooks.on_turn_start(self.config.name, messages)

            kwargs: dict = dict(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                messages=messages,
                temperature=self.config.temperature,
            )
            if self.config.system_prompt:
                kwargs["system"] = self.config.system_prompt
            if tool_params:
                kwargs["tools"] = tool_params

            response: Message = await self.client.messages.create(**kwargs)

            turn = _parse_turn(response)
            turns.append(turn)
            await self.hooks.on_turn_end(self.config.name, turn)

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                break

            if response.stop_reason == "tool_use":
                tool_results = await self._execute_tools(response)
                messages.append({"role": "user", "content": tool_results})

        output = turns[-1].response_text if turns else ""
        return AgentResult(output=output, turns=turns)

    async def single_turn(self, prompt: str) -> AgentResult:
        """Convenience: single user message, full tool loop."""
        return await self.run([{"role": "user", "content": prompt}])

    async def _execute_tools(self, response: Message) -> list[dict]:
        results: list[dict] = []
        for block in response.content:
            if not isinstance(block, ToolUseBlock):
                continue
            tool_obj = self.tools.get(block.name)
            if tool_obj is None:
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"Error: unknown tool '{block.name}'",
                        "is_error": True,
                    }
                )
                continue
            try:
                await self.hooks.on_tool_start(block.name, block.input)
                output = await tool_obj.execute(**block.input)
                await self.hooks.on_tool_end(block.name, output)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"Error: {exc}",
                        "is_error": True,
                    }
                )
        return results


def _parse_turn(response: Message) -> Turn:
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in response.content:
        if isinstance(block, TextBlock):
            text_parts.append(block.text)
        elif isinstance(block, ToolUseBlock):
            tool_calls.append(
                ToolCall(id=block.id, name=block.name, input=block.input)
            )
    return Turn(
        response_text="\n".join(text_parts),
        tool_calls=tool_calls,
        usage=Usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        ),
        stop_reason=response.stop_reason or "unknown",
    )
