"""Agent registry - central registry of all available agents."""

from functools import lru_cache

from agents_server.agents.atena import AtenaAgent
from agents_server.agents.base import BaseAgent
from agents_server.agents.eva import EvaAgent
from agents_server.agents.lina import LinaAgent
from agents_server.agents.oscar import OscarAgent
from agents_server.agents.rita import RitaAgent
from agents_server.agents.ronaldo import RonaldoAgent


class AgentRegistry:
    """Central registry mapping agent names to their implementations."""

    def __init__(self) -> None:
        """Initialize registry with all agents."""
        self._agents: dict[str, BaseAgent] = {}
        self._register_all()

    def _register_all(self) -> None:
        """Register all available agents."""
        agents: list[BaseAgent] = [
            AtenaAgent(),
            RonaldoAgent(),
            EvaAgent(),
            OscarAgent(),
            LinaAgent(),
            RitaAgent(),
        ]
        for agent in agents:
            self._agents[agent.name] = agent

    def has_agent(self, name: str) -> bool:
        """Check if an agent exists."""
        return name in self._agents

    def get_agent(self, name: str) -> BaseAgent:
        """Get an agent by name."""
        if name not in self._agents:
            raise KeyError(f"Agent '{name}' not registered")
        return self._agents[name]

    def list_agents(self) -> list[str]:
        """List all registered agent names."""
        return list(self._agents.keys())


@lru_cache(maxsize=1)
def get_agent_registry() -> AgentRegistry:
    """Get the singleton agent registry."""
    return AgentRegistry()
