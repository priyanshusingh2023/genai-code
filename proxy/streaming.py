"""SSE streaming for GenAI responses, with client-disconnect detection."""

import json
import uuid
import asyncio
import logging
from typing import AsyncIterator
from concurrent.futures import ThreadPoolExecutor

from fastapi import Request
from google import genai
from google.genai import types

from .models import GEMMA_MODEL

log = logging.getLogger("genai-code.streaming")

# Dedicated thread pool — avoids exhausting the default asyncio pool on long streams
_executor = ThreadPoolExecutor(max_workers=20, thread_name_prefix="gemma-stream")


async def stream_gemma(
    request: Request,
    client: genai.Client,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
    request_id: str,
    model: str = GEMMA_MODEL,
) -> AsyncIterator[str]:
    """Stream Gemma/GenAI responses as Anthropic-style SSE events.

    Handles both text content and function call (tool_use) blocks with
    correct block indexing to match Claude Code's expectations.
    """
    loop = asyncio.get_event_loop()

    yield _sse("message_start", {
        "message": {
            "id": request_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
    })

    output_tokens = 0
    content_blocks: list[dict] = []
    block_index = 0
    current_block_type: str | None = None

    try:
        gen = await loop.run_in_executor(
            _executor,
            lambda: client.models.generate_content_stream(
                model=model,
                contents=contents,
                config=config,
            ),
        )

        for chunk in gen:
            if await request.is_disconnected():
                log.info(f"[{request_id}] Client disconnected — stopping stream.")
                return

            for candidate in chunk.candidates:
                for part in candidate.content.parts:
                    # Handle function call → tool_use block
                    if hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call

                        # Close previous block if transitioning
                        if current_block_type is not None:
                            yield _sse("content_block_stop", {"index": block_index})
                            block_index += 1

                        tool_id = f"toolu_{uuid.uuid4().hex[:24]}"
                        tool_input = dict(fc.args) if fc.args else {}

                        content_blocks.append({
                            "type": "tool_use",
                            "id": tool_id,
                            "name": fc.name,
                            "input": tool_input,
                        })

                        yield _sse("content_block_start", {
                            "index": block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": tool_id,
                                "name": fc.name,
                                "input": {},
                            },
                        })
                        yield _sse("content_block_delta", {
                            "index": block_index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": json.dumps(tool_input),
                            },
                        })

                        current_block_type = "tool_use"

                    # Handle text content → text block
                    elif hasattr(part, "text") and part.text:
                        text = part.text

                        if current_block_type != "text":
                            if current_block_type is not None:
                                yield _sse("content_block_stop", {"index": block_index})
                                block_index += 1

                            yield _sse("content_block_start", {
                                "index": block_index,
                                "content_block": {"type": "text", "text": ""},
                            })
                            content_blocks.append({"type": "text", "text": ""})
                            current_block_type = "text"

                        output_tokens += len(text.split())

                        yield _sse("content_block_delta", {
                            "index": block_index,
                            "delta": {"type": "text_delta", "text": text},
                        })

                        # Update the accumulated text block
                        if content_blocks and content_blocks[-1]["type"] == "text":
                            content_blocks[-1]["text"] += text

    except asyncio.CancelledError:
        log.info(f"[{request_id}] Stream cancelled.")
        return
    except Exception as e:
        log.error(f"[{request_id}] Stream error: {e}")
        yield _sse("error", {"error": {"type": "api_error", "message": str(e)}})
        return

    # Close the last content block
    if current_block_type is not None:
        yield _sse("content_block_stop", {"index": block_index})

    # Determine stop_reason
    has_tool_use = any(b["type"] == "tool_use" for b in content_blocks)
    stop_reason = "tool_use" if has_tool_use else "end_turn"

    yield _sse("message_delta", {
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    })
    yield _sse("message_stop", {})
    yield "data: [DONE]\n\n"

    log.info(f"[{request_id}] Stream complete — tool_use={has_tool_use} blocks={len(content_blocks)}")


def _sse(event_type: str, data: dict) -> str:
    """Format an Anthropic-style SSE event."""
    return f"data: {json.dumps({'type': event_type, **data})}\n\n"
