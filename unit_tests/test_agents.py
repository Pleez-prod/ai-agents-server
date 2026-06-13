"""Tests for the agent registry and base agent."""

from unittest.mock import AsyncMock, patch

import pytest

from agents_server.agents.base import BaseAgent
from agents_server.agents.registry import AgentRegistry
from agents_server.tools.mcp_client import MCPClient


class TestAgentRegistry:
    """Tests for the agent registry."""

    def test_registry_lists_all_agents(self) -> None:
        """Registry should contain all expected agents."""
        registry = AgentRegistry()
        agents = registry.list_agents()
        assert "ronaldo" in agents
        assert "atena" in agents
        assert "eva" in agents
        assert "oscar" in agents
        assert "lina" in agents
        assert "rita" in agents

    def test_registry_has_agent(self) -> None:
        """has_agent should return True for registered agents."""
        registry = AgentRegistry()
        assert registry.has_agent("ronaldo") is True
        assert registry.has_agent("nonexistent") is False

    def test_registry_get_agent(self) -> None:
        """get_agent should return the correct agent instance."""
        registry = AgentRegistry()
        agent = registry.get_agent("ronaldo")
        assert agent.name == "ronaldo"

    def test_registry_get_nonexistent_raises(self) -> None:
        """get_agent for unknown name should raise KeyError."""
        registry = AgentRegistry()
        with pytest.raises(KeyError):
            registry.get_agent("nonexistent")


class TestBaseAgent:
    """Tests for the base agent lifecycle."""

    @pytest.mark.asyncio
    async def test_run_returns_result_dict(self) -> None:
        """Agent.run() should return a well-formed result dict."""

        class MockAgent(BaseAgent):
            name = "mock"
            description = "Test agent"

            async def execute(self, params, mcp_client, http_client, session_id):
                return {"test": "data"}

        agent = MockAgent()

        with patch(
            "agents_server.agents.base.send_agent_completion_notification",
            new_callable=AsyncMock,
        ):
            result = await agent.run(params={}, http_client=AsyncMock())

        assert result["agent_name"] == "mock"
        assert result["success"] is True
        assert result["data"] == {"test": "data"}
        assert "session_id" in result

    @pytest.mark.asyncio
    async def test_run_handles_exception(self) -> None:
        """Agent.run() should catch exceptions and return error result."""

        class FailingAgent(BaseAgent):
            name = "failing"
            description = "Always fails"

            async def execute(self, params, mcp_client, http_client, session_id):
                raise ValueError("Something went wrong")

        agent = FailingAgent()

        with patch(
            "agents_server.agents.base.send_agent_completion_notification",
            new_callable=AsyncMock,
        ):
            result = await agent.run(params={}, http_client=AsyncMock())

        assert result["agent_name"] == "failing"
        assert result["success"] is False
        assert "Something went wrong" in result["error"]
