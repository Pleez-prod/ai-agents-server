"""Ronaldo Agent - Football Team Discovery.

Simplest agent: links relevant football teams to a restaurant
for event-based promotion triggers.
"""

from typing import Annotated, Any

import httpx

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from typing_extensions import TypedDict

from agents_server.agents.base import BaseAgent
from agents_server.config import get_settings
from agents_server.logger import logger
from agents_server.tools.langchain_bridge import create_mcp_tool
from agents_server.tools.mcp_client import MCPClient

SYSTEM_PROMPT = """You are Ronaldo, a football discovery agent.

Your task: Link relevant football teams to a restaurant for event-based 
promotion triggers (watch-party demand signals).

Rules:
- Choose 2-4 teams total
- ALWAYS include the national team of the restaurant's country
- Only select teams that can realistically drive watch-party ordering behavior
- Avoid youth/amateur/women's teams — focus on men's first division teams
- Use common API-Football naming conventions
- You MUST call the `follow_football_team` tool exactly once with all selected teams

Output: Return only the JSON from the tool response. No markdown, no extra text.
"""

# Map country codes to full names for context
COUNTRY_MAP = {
    "PT": "Portugal",
    "ES": "Spain",
    "GB": "United Kingdom",
    "FR": "France",
    "IT": "Italy",
    "DE": "Germany",
    "NL": "Netherlands",
    "BE": "Belgium",
    "BR": "Brazil",
}


class RonaldoState(TypedDict):
    """State schema for the Ronaldo agent graph."""

    messages: Annotated[list[Any], add_messages]
    restaurant_context: dict[str, Any]
    result: dict[str, Any] | None


class RonaldoAgent(BaseAgent):
    """Football team discovery agent."""

    name = "ronaldo"
    description = "Discovers relevant football teams for event-based promotions"
    tool_claims = ["follow_football_team"]

    async def execute(
        self,
        params: dict[str, Any],
        mcp_client: MCPClient,
        http_client: httpx.AsyncClient,
        session_id: str,
    ) -> Any:
        """Execute the Ronaldo agent graph.

        Args:
            params: Must contain 'id_restaurant_source' and 'country_code'.
            mcp_client: MCP client with active session.
            http_client: Shared HTTP client.
            session_id: Session identifier.

        Returns:
            Result from follow_football_team tool call.
        """
        id_restaurant_source = params.get("id_restaurant_source")
        country_code = params.get("country_code", "PT")

        if not id_restaurant_source:
            raise ValueError("'id_restaurant_source' is required")

        country_name = COUNTRY_MAP.get(country_code, country_code)

        # Create the LangChain tool wrapping the MCP tool
        follow_team_tool = create_mcp_tool(
            tool_name="follow_football_team",
            description=(
                "Follow football teams for a restaurant. "
                "Arguments: id_restaurant_source (int), teams (array of team names)."
            ),
            mcp_client=mcp_client,
        )

        # Create the LLM
        settings = get_settings()
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=settings.google_genai_api_key,
            temperature=0.1,
        )
        llm_with_tools = llm.bind_tools([follow_team_tool])

        # Build the graph
        tool_node = ToolNode([follow_team_tool])

        def should_continue(state: RonaldoState) -> str:
            """Determine if agent should continue or end."""
            last_message = state["messages"][-1]
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                return "tools"
            return "end"

        async def agent_node(state: RonaldoState) -> dict[str, Any]:
            """LLM reasoning node."""
            response = await llm_with_tools.ainvoke(state["messages"])
            return {"messages": [response]}

        # Build graph
        graph = StateGraph(RonaldoState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tool_node)
        graph.set_entry_point("agent")
        graph.add_conditional_edges(
            "agent", should_continue, {"tools": "tools", "end": END}
        )
        graph.add_edge("tools", "agent")

        compiled_graph = graph.compile()

        # Prepare initial state
        context_message = (
            f"Restaurant ID: {id_restaurant_source}\n"
            f"Country: {country_name} ({country_code})\n"
            f"Find relevant football teams for this restaurant."
        )

        initial_state: RonaldoState = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=context_message),
            ],
            "restaurant_context": {
                "id_restaurant_source": id_restaurant_source,
                "country_code": country_code,
                "country_name": country_name,
            },
            "result": None,
        }

        # Execute graph
        final_state = await compiled_graph.ainvoke(initial_state)

        # Extract result from last message
        messages = final_state["messages"]
        last_message = messages[-1]

        logger.info(
            f"Ronaldo completed for restaurant {id_restaurant_source} | "
            f"messages: {len(messages)}"
        )

        return {"content": last_message.content if hasattr(last_message, "content") else str(last_message)}
