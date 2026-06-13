"""Dependency injection for FastAPI."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

import httpx

from fastapi import Request

from agents_server.config import Settings, get_settings
from agents_server.tools.mcp_client import MCPClient


async def get_http_client(request: Request) -> httpx.AsyncClient:
    """Get the shared HTTP client from app state."""
    return request.app.state.http_client


def get_app_settings() -> Settings:
    """Get application settings dependency."""
    return get_settings()


async def get_mcp_client(request: Request) -> MCPClient:
    """Get an MCP client instance with shared HTTP client."""
    settings = get_settings()
    client = request.app.state.http_client
    return MCPClient(
        server_url=settings.mcp_server_url,
        jwt_secret=settings.jwt_secret,
        http_client=client,
    )


@asynccontextmanager
async def http_client_ctx() -> AsyncGenerator[httpx.AsyncClient, None]:
    """Context manager for standalone HTTP client usage (e.g., in background tasks)."""
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(300.0, connect=10.0),
    ) as client:
        yield client
