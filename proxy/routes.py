"""Route handler functions for genai-code."""

import os
import json
import time
import uuid
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from .models import MessagesRequest, GEMMA_MODEL
from .converter import build_contents, build_tools, build_config
from .streaming import stream_gemma
from .response import gemma_response_to_standard
from .utils import get_client, _with_retry

log = logging.getLogger("genai-code.routes")


async def root():
    return {"status": "ok", "model": GEMMA_MODEL, "version": "2.0.0"}


async def health():
    return {
        "status": "ok",
        "gemini_api_key_set": bool(os.environ.get("GEMINI_API_KEY")),
        "model": GEMMA_MODEL,
    }


async def list_models():
    return {
        "data": [
            {
                "id": GEMMA_MODEL,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "google",
                "display_name": "Gemma 4 26B",
            }
        ]
    }


async def create_message(req: MessagesRequest, raw_request: Request):
    client = get_client()
    request_id = f"msg_{uuid.uuid4().hex}"
    log.info(
        f"[{request_id}] model={req.model}  {len(req.messages)} messages  "
        f"stream={req.stream}  max_tokens={req.max_tokens}"
    )

    contents = build_contents(req.messages)
    tools = build_tools(req.tools, req.enable_google_search)
    config = build_config(req, tools)

    # Streaming path
    if req.stream:
        return StreamingResponse(
            stream_gemma(raw_request, client, contents, config, request_id, req.model),
            media_type="text/event-stream",
            headers={
                "X-Request-Id": request_id,
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "anthropic-version": "2023-06-01",
            },
        )

    # Non-streaming path
    async def _call():
        loop = asyncio.get_event_loop()
        executor = ThreadPoolExecutor(max_workers=10)
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(
                    executor,
                    lambda: client.models.generate_content(
                        model=req.model, contents=contents, config=config
                    ),
                ),
                timeout=120.0,
            )
        finally:
            executor.shutdown(wait=False)

    try:
        response = await _with_retry(_call)

        standard_response = gemma_response_to_standard(
            response,
            request_id,
            model=req.model,
            input_tokens=0,
            output_tokens=0,
        )

        has_tool_use = any(b["type"] == "tool_use" for b in standard_response["content"])
        log.info(f"[{request_id}] OK — tool_use={has_tool_use} blocks={len(standard_response['content'])}")

    except Exception as e:
        log.error(f"[{request_id}] Failed after retries: {e}")
        return JSONResponse(
            status_code=502,
            content={
                "type": "error",
                "error": {"type": "api_error", "message": f"GenAI error: {e}"},
            },
            headers={"anthropic-version": "2023-06-01", "X-Request-Id": request_id},
        )

    return JSONResponse(
        content=standard_response,
        headers={"anthropic-version": "2023-06-01", "X-Request-Id": request_id},
    )


async def create_message_stream(req: MessagesRequest, raw_request: Request):
    req.stream = True
    return await create_message(req, raw_request)


async def list_builtin_tools():
    return {
        "builtin_tools": [
            {
                "name": "google_search",
                "description": (
                    "Google Search grounding. Enabled by default. "
                    "Disable with enable_google_search: false."
                ),
            }
        ],
        "custom_tools": "Pass tool definitions in the `tools` array of your request.",
    }


async def catch_all(path: str, request: Request):
    body = await request.body()
    log.warning(f"Unknown route: {request.method} /{path}  body={body[:200]}")
    return JSONResponse({"ok": False, "path": path}, status_code=404)
