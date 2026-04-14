"""Tool definition helper: Python function -> Anthropic ToolParam."""

from __future__ import annotations

import inspect
import json
from typing import Any, Awaitable, Callable, get_type_hints

from anthropic.types import ToolParam

_TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


class Tool:
    """Wraps a Python callable as an Anthropic tool definition + executor."""

    def __init__(
        self,
        fn: Callable[..., Any] | Callable[..., Awaitable[Any]],
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> None:
        self.fn = fn
        self.name = name or fn.__name__
        self.description = description or inspect.getdoc(fn) or ""
        self.is_async = inspect.iscoroutinefunction(fn)
        self._schema = self._build_schema(fn)

    def to_param(self) -> ToolParam:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self._schema,
        }

    async def execute(self, **kwargs: Any) -> str:
        if self.is_async:
            result = await self.fn(**kwargs)
        else:
            result = self.fn(**kwargs)
        return result if isinstance(result, str) else json.dumps(result)

    @staticmethod
    def _build_schema(fn: Callable[..., Any]) -> dict[str, Any]:
        """Build JSON Schema from function type hints."""
        hints = get_type_hints(fn)
        sig = inspect.signature(fn)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param_name, param in sig.parameters.items():
            if param_name == "return":
                continue
            hint = hints.get(param_name, str)
            properties[param_name] = {
                "type": _TYPE_MAP.get(hint, "string"),
            }
            if param.default is inspect.Parameter.empty:
                required.append(param_name)
        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }


def tool(
    name: str | None = None,
    description: str | None = None,
) -> Callable[[Callable[..., Any]], Tool]:
    """Decorator to define a tool from a function."""

    def decorator(fn: Callable[..., Any]) -> Tool:
        return Tool(fn, name=name, description=description)

    return decorator
