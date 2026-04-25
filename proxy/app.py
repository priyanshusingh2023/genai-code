"""FastAPI application factory for genai-code."""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import routes

log = logging.getLogger("genai-code")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="genai-code",
        description="Claude Code proxy for Gemma 4, Gemini, and Google GenAI models",
        version="2.0.0",
    )

    # Claude Code makes preflight CORS requests — allow everything
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Register routes
    # ------------------------------------------------------------------
    app.get("/")(routes.root)
    app.get("/health")(routes.health)
    app.get("/v1/models")(routes.list_models)
    app.post("/v1/messages")(routes.create_message)
    app.post("/v1/messages/stream")(routes.create_message_stream)
    app.get("/v1/tools")(routes.list_builtin_tools)
    app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"])(
        routes.catch_all
    )

    return app
