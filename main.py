"""
genai-code — FastAPI proxy for using Google GenAI models with Claude Code.

Exposes an Anthropic Messages API-compatible endpoint so Claude Code
can talk to Gemma 4, Gemini, or any Google GenAI model transparently.

Run:
    # Create .env with: GEMINI_API_KEY=your_key
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

import logging

from dotenv import load_dotenv
from proxy.app import create_app

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = create_app()
