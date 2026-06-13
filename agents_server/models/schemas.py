"""Pydantic models and schemas."""

from typing import Any

from pydantic import BaseModel, Field


class JobRequest(BaseModel):
    """Request body for job trigger endpoints."""

    params: dict[str, Any] = Field(default_factory=dict)


class JobResponse(BaseModel):
    """Response for job trigger - returned immediately (202)."""

    job_id: str
    status: str


class JobStatus(BaseModel):
    """Status of a background job."""

    job_id: str
    agent_name: str
    status: str = "accepted"  # accepted | running | completed | failed
    result: Any | None = None
    error: str | None = None


class WebhookRequest(BaseModel):
    """Request body for webhook (synchronous) agent invocation."""

    params: dict[str, Any] = Field(default_factory=dict)


class WebhookResponse(BaseModel):
    """Response from a synchronous webhook invocation."""

    agent_name: str
    result: Any | None = None


class MCPToolCall(BaseModel):
    """Represents a tool call to the MCP server."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class MCPToolResult(BaseModel):
    """Result from an MCP tool call."""

    success: bool
    data: Any | None = None
    error: str | None = None


class AgentResult(BaseModel):
    """Standard result envelope from any agent execution."""

    agent_name: str
    session_id: str
    success: bool
    data: Any | None = None
    error: str | None = None
    tool_calls_count: int = 0
