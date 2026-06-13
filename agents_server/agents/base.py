"""Base agent - abstract LangGraph agent skeleton.

All agents inherit from this and implement their specific graph.
"""

import uuid

from abc import ABC, abstractmethod
from typing import Any

import httpx

from agents_server.config import get_settings
from agents_server.logger import logger
from agents_server.models import AgentResult
from agents_server.tools.mcp_client import MCPClient
from agents_server.tools.notifications import send_agent_completion_notification


class BaseAgent(ABC):
    """Abstract base class for all LangGraph agents.

    Provides common lifecycle: session setup, MCP client init,
    graph execution, error handling, and notifications.
    """

    # Subclasses must define these
    name: str = "base"
    description: str = ""
    # Tools this agent is allowed to use (None = all)
    tool_claims: list[str] | None = None

    async def run(
        self,
        params: dict[str, Any],
        http_client: Any = None,
    ) -> dict[str, Any]:
        """Execute the agent.

        This is the main entry point called by routers.
        Handles session setup, MCP client creation, graph execution,
        and result packaging.

        Args:
            params: Input parameters for the agent.
            http_client: Shared httpx.AsyncClient.

        Returns:
            Serialized AgentResult dictionary.
        """
        session_id = str(uuid.uuid4())
        settings = get_settings()

        logger.info(
            f"Agent '{self.name}' starting | session={session_id} | params={params}"
        )

        # Ensure we have an HTTP client
        if http_client is None:
            http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(300.0, connect=10.0)
            )
            should_close = True
        else:
            should_close = False

        try:
            # Initialize MCP client and create session
            mcp_client = MCPClient(
                server_url=settings.mcp_server_url,
                jwt_secret=settings.jwt_secret,
                http_client=http_client,
            )
            mcp_client.create_session(
                customer_id=params.get("id_customer"),
                tool_claims=self.tool_claims,
            )

            # Execute the agent-specific graph
            result_data = await self.execute(
                params=params,
                mcp_client=mcp_client,
                http_client=http_client,
                session_id=session_id,
            )

            result = AgentResult(
                agent_name=self.name,
                session_id=session_id,
                success=True,
                data=result_data,
            )

            logger.info(f"Agent '{self.name}' completed | session={session_id}")

            # Notify on completion (non-blocking)
            await send_agent_completion_notification(
                agent_name=self.name,
                success=True,
                http_client=http_client,
            )

            return result.model_dump()

        except Exception as e:
            logger.error(
                f"Agent '{self.name}' failed | session={session_id} | error={e}"
            )
            result = AgentResult(
                agent_name=self.name,
                session_id=session_id,
                success=False,
                error=str(e),
            )

            await send_agent_completion_notification(
                agent_name=self.name,
                success=False,
                details=str(e),
                http_client=http_client,
            )

            return result.model_dump()

        finally:
            if should_close:
                await http_client.aclose()

    @abstractmethod
    async def execute(
        self,
        params: dict[str, Any],
        mcp_client: MCPClient,
        http_client: httpx.AsyncClient,
        session_id: str,
    ) -> Any:
        """Execute the agent-specific logic.

        Subclasses implement this with their LangGraph graph.

        Args:
            params: Input parameters.
            mcp_client: Initialized MCP client with active session.
            http_client: Shared HTTP client.
            session_id: Unique session identifier.

        Returns:
            Agent-specific result data.
        """
        ...
