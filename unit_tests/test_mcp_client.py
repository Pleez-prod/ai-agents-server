"""Tests for the MCP client."""

from unittest.mock import AsyncMock

import httpx
import pytest

from agents_server.tools.mcp_client import MCPClient, MCPError


@pytest.fixture
def mcp_client() -> MCPClient:
    """Create an MCP client with a mock HTTP client."""
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    return MCPClient(
        server_url="https://mcp.example.com/mcp",
        jwt_secret="test-secret-key-for-jwt",
        http_client=mock_http,
    )


class TestMCPClientSession:
    """Tests for session management."""

    def test_create_session_generates_uuid(self, mcp_client: MCPClient) -> None:
        """Session ID should be a valid UUID string."""
        session_id = mcp_client.create_session()
        assert session_id
        assert len(session_id) == 36  # UUID format

    def test_create_session_with_customer_id(self, mcp_client: MCPClient) -> None:
        """Session should accept customer ID."""
        session_id = mcp_client.create_session(customer_id=123)
        assert session_id

    def test_create_session_with_tool_claims(self, mcp_client: MCPClient) -> None:
        """Session should accept tool claims."""
        session_id = mcp_client.create_session(
            tool_claims=["follow_football_team", "list_restaurants"]
        )
        assert session_id


class TestMCPClientToolCall:
    """Tests for tool invocation."""

    @pytest.mark.asyncio
    async def test_call_tool_without_session_raises(
        self, mcp_client: MCPClient
    ) -> None:
        """Calling a tool without a session should raise MCPError."""
        with pytest.raises(MCPError, match="No active session"):
            await mcp_client.call_tool("some_tool")

    @pytest.mark.asyncio
    async def test_call_tool_success(self, mcp_client: MCPClient) -> None:
        """Successful tool call should return result dict."""
        mcp_client.create_session()

        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "jsonrpc": "2.0",
            "id": "test",
            "result": {"data": "success"},
        }
        mcp_client._http_client.post = AsyncMock(return_value=mock_response)

        result = await mcp_client.call_tool("test_tool", {"arg1": "value1"})
        assert result == {"data": "success"}

    @pytest.mark.asyncio
    async def test_call_tool_server_error(self, mcp_client: MCPClient) -> None:
        """Server error should raise MCPError."""
        mcp_client.create_session()

        mock_response = AsyncMock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mcp_client._http_client.post = AsyncMock(return_value=mock_response)

        with pytest.raises(MCPError, match="500"):
            await mcp_client.call_tool("test_tool")

    @pytest.mark.asyncio
    async def test_call_tool_mcp_error_response(
        self, mcp_client: MCPClient
    ) -> None:
        """MCP error in response body should raise MCPError."""
        mcp_client.create_session()

        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "jsonrpc": "2.0",
            "id": "test",
            "error": {"code": -32600, "message": "Invalid request"},
        }
        mcp_client._http_client.post = AsyncMock(return_value=mock_response)

        with pytest.raises(MCPError, match="MCP tool error"):
            await mcp_client.call_tool("test_tool")


class TestMCPClientListTools:
    """Tests for tool listing."""

    @pytest.mark.asyncio
    async def test_list_tools_success(self, mcp_client: MCPClient) -> None:
        """Should return list of tool definitions."""
        mcp_client.create_session()

        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "jsonrpc": "2.0",
            "id": "test",
            "result": {
                "tools": [
                    {"name": "tool1", "description": "First tool"},
                    {"name": "tool2", "description": "Second tool"},
                ]
            },
        }
        mcp_client._http_client.post = AsyncMock(return_value=mock_response)

        tools = await mcp_client.list_tools()
        assert len(tools) == 2
        assert tools[0]["name"] == "tool1"
