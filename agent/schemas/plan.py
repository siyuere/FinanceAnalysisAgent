"""Schema for the planner's tool plan."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class PlannedToolCall(BaseModel):
    """A single tool invocation in the plan."""

    name: Literal["retrieve", "memory_lookup", "extract", "compute"]
    args: dict[str, Any] = Field(default_factory=dict)


class ToolPlan(BaseModel):
    """The planner's full output: reasoning plus an ordered list of tool calls."""

    reasoning: str = ""
    tools: list[PlannedToolCall] = Field(default_factory=list)
