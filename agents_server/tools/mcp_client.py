"""MCP Client - communicates with the Pleez MCP Server via HTTP."""

import time
import uuid

from typing import Any

import httpx
import jwt

from agents_server.logger import logger


class MCPClient:
    """Async client for the Pleez MCP Server.

    Handles JWT generation, session management, and tool invocation
    via the MCP Streamable HTTP transport.
    """

    def __init__(
        self,
        server_url: str,
        jwt_secret: str,
        http_client: httpx.AsyncClient,
    ) -> None:
        """Initialize MCP client.

        Args:
            server_url: Full URL to the MCP endpoint (e.g., https://.../mcp).
            jwt_secret: Secret key for signing JWT tokens.
            http_client: Shared async HTTP client.
        """
        self._server_url = server_url
        self._jwt_secret = jwt_secret
        self._http_client = http_client
        self._session_id: str = ""

    def create_session(
        self,
        customer_id: int | None = None,
        tool_claims: list[str] | None = None,
    ) -> str:
        """Create a new session and generate a JWT token.

        Args:
            customer_id: Optional customer ID to scope the session.
            tool_claims: Optional list of allowed tool names.

        Returns:
            The session ID.
        """
        self._session_id = str(uuid.uuid4())
        self._token = self._generate_jwt(
            session_id=self._session_id,
            customer_id=customer_id,
            tool_claims=tool_claims,
        )
        return self._session_id

    def _generate_jwt(
        self,
        session_id: str,
        customer_id: int | None = None,
        tool_claims: list[str] | None = None,
    ) -> str:
        """Generate a signed JWT for MCP server authentication.

        Args:
            session_id: Unique session identifier.
            customer_id: Optional customer/restaurant scope.
            tool_claims: Optional tool access whitelist.

        Returns:
            Encoded JWT string.
        """
        now = int(time.time())
        payload: dict[str, Any] = {
            "sessionId": session_id,
            "iat": now,
            "exp": now + 3600,  # 1 hour expiry
        }
        if customer_id is not None:
            payload["customerId"] = customer_id
        if tool_claims:
            payload["toolClaims"] = tool_claims

        return jwt.encode(payload, self._jwt_secret, algorithm="HS256")

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call a tool on the MCP server.

        Args:
            tool_name: Name of the MCP tool to invoke.
            arguments: Tool arguments as a dictionary.

        Returns:
            Tool result as a dictionary.

        Raises:
            MCPError: If the MCP server returns an error.
        """
        if not self._session_id:
            raise MCPError("No active session. Call create_session() first.")

        request_body = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments or {},
            },
        }

        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

        logger.info(f"MCP tool call: {tool_name} | session: {self._session_id}")

        response = await self._http_client.post(
            self._server_url,
            json=request_body,
            headers=headers,
        )

        if response.status_code != 200:
            error_msg = (
                f"MCP server returned {response.status_code}: {response.text}"
            )
            logger.error(error_msg)
            raise MCPError(error_msg)

        result = response.json()

        if "error" in result:
            error_msg = f"MCP tool error: {result['error']}"
            logger.error(error_msg)
            raise MCPError(error_msg)

        return result.get("result", {})

    async def list_tools(self) -> list[dict[str, Any]]:
        """List available tools from the MCP server.

        Returns:
            List of tool definitions.
        """
        if not self._session_id:
            raise MCPError("No active session. Call create_session() first.")

        request_body = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/list",
            "params": {},
        }

        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

        response = await self._http_client.post(
            self._server_url,
            json=request_body,
            headers=headers,
        )

        if response.status_code != 200:
            raise MCPError(
                f"MCP list_tools failed: {response.status_code}: {response.text}"
            )

        result = response.json()
        return result.get("result", {}).get("tools", [])


class MCPError(Exception):
    """Error from MCP server communication."""
