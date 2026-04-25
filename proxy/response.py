"""Convert GenAI SDK responses to Anthropic Messages API format."""

import uuid
from google.genai import types

from .models import GEMMA_MODEL


def gemma_response_to_standard(
    response,
    request_id: str,
    model: str = GEMMA_MODEL,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> dict:
    """Convert a GenAI SDK response to the Anthropic Messages API format.

    Handles both text content and function calls (tool_use blocks).
    """
    content_blocks: list[dict] = []

    for candidate in response.candidates:
        for part in candidate.content.parts:
            # Function call → tool_use block
            if hasattr(part, "function_call") and part.function_call:
                fc = part.function_call
                content_blocks.append({
                    "type": "tool_use",
                    "id": f"toolu_{uuid.uuid4().hex[:24]}",
                    "name": fc.name,
                    "input": dict(fc.args) if fc.args else {},
                })
            # Text content
            elif hasattr(part, "text") and part.text:
                content_blocks.append({
                    "type": "text",
                    "text": part.text,
                })

    # Fallback for empty responses
    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    # Determine stop_reason
    stop_reason = "end_turn"
    if any(b["type"] == "tool_use" for b in content_blocks):
        stop_reason = "tool_use"

    return {
        "id": request_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }
