"""Shared utilities: GenAI client creation and retry logic."""

import os
import asyncio
import logging

from fastapi import HTTPException
from google import genai

log = logging.getLogger("genai-code.utils")


def get_client() -> genai.Client:
    """Create a GenAI client using the GEMINI_API_KEY environment variable."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY env var not set")
    return genai.Client(api_key=api_key)


async def _with_retry(coro_factory, retries: int = 3, base_delay: float = 1.0):
    """Execute a coroutine factory with exponential-backoff retry."""
    for attempt in range(retries):
        try:
            return await coro_factory()
        except Exception as e:
            if attempt == retries - 1:
                raise
            delay = base_delay * (2**attempt)
            log.warning(
                f"GenAI error (attempt {attempt+1}/{retries}): "
                f"{type(e).__name__}: {e or repr(e)}. Retrying in {delay}s"
            )
            await asyncio.sleep(delay)
