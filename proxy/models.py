"""Pydantic models for the Messages API and proxy configuration."""

from typing import Any

from pydantic import BaseModel, Field

# Default model identifier — used when none is specified in the request
GEMMA_MODEL = "gemma-4-26b-a4b-it"


class Message(BaseModel):
    """A single message in the conversation."""

    role: str  # "user" | "assistant"
    content: str | list[dict]  # plain string or structured content blocks


class ToolDefinition(BaseModel):
    """A custom function-calling tool definition (Anthropic-compatible shape)."""

    name: str
    description: str | None = None
    input_schema: dict[str, Any] = Field(default_factory=dict)


class MessagesRequest(BaseModel):
    """Inbound request matching the Anthropic Messages API, with proxy extras."""

    model_config = {"extra": "ignore"}  # silently ignore fields Claude Code may send (tool_choice, etc.)

    model: str = GEMMA_MODEL
    messages: list[Message]
    max_tokens: int = 4096
    stream: bool = False
    system: str | list[dict] | None = None
    tools: list[ToolDefinition] | None = None
    temperature: float | None = None
    thinking: dict | None = None
    enable_google_search: bool = True

    @property
    def effective_max_tokens(self) -> int:
        """Cap max_tokens to avoid stalls at high values on certain models."""
        return min(self.max_tokens, 8192)
