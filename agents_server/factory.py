"""Application factory - creates and configures the FastAPI app."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

import httpx

from fastapi import FastAPI

from agents_server.config import get_settings
from agents_server.logger import logger
from agents_server.routers import health, jobs, webhooks


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application lifecycle - startup and shutdown."""
    settings = get_settings()
    logger.info(
        f"Starting agents-server in {settings.env.value} mode "
        f"on {settings.host}:{settings.port}"
    )

    # Initialize shared HTTP client
    app.state.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(300.0, connect=10.0),
        limits=httpx.Limits(max_connections=50, max_keepalive_connections=10),
    )

    yield

    # Shutdown: close shared resources
    await app.state.http_client.aclose()
    logger.info("Agents server shut down gracefully.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="AI Agents Server",
        description="LangGraph-powered agentic service for restaurant intelligence",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if not settings.is_production else None,
        redoc_url=None,
    )

    # Register routers
    app.include_router(health.router)
    app.include_router(jobs.router, prefix="/jobs", tags=["Jobs"])
    app.include_router(webhooks.router, prefix="/webhooks", tags=["Webhooks"])

    return app
