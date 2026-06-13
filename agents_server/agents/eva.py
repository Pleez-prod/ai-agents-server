"""Eva Agent - Event Curator.

Curates upcoming high-signal events (football matches, local events)
for a restaurant and persists only those likely to drive delivery order lifts.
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

SYSTEM_PROMPT = """You are Eva, an event curator agent.

Your task: Curate upcoming events that are likely to drive delivery order 
lifts for a restaurant. Focus on high-signal events within the next 3-10 days.

Ranking criteria (1-5 scale based on delivery impact):
- 5: Major national team match, local derby, cup final
- 4: Champions League / Europa League match of followed team
- 3: Regular league match of followed team, major local festival
- 2: Minor league match, regional event
- 1: Low-signal event unlikely to drive orders

Rules:
- Only persist events with rank >= {minimum_rank_threshold}
- Maximum {maximum_events_to_persist} events per restaurant
- Each event needs: rank, rank_reason, promotion_angle, signal_strength_notes
- NEVER use vague reasons like "might increase orders" — be specific
- First call `get_customer_personal_preferences` to understand the restaurant
- Then call `curate_events_for_restaurant` exactly once with curated events

Output: JSON only from tool response. No markdown.
"""


class EvaState(TypedDict):
    """State schema for the Eva agent graph."""

    messages: Annotated[list[Any], add_messages]
    result: dict[str, Any] | None


class EvaAgent(BaseAgent):
    """Event curator agent."""

    name = "eva"
    description = "Curates upcoming events likely to drive delivery demand"
    tool_claims = [
        "get_customer_personal_preferences",
        "curate_events_for_restaurant",
    ]

    async def execute(
        self,
        params: dict[str, Any],
        mcp_client: MCPClient,
        http_client: httpx.AsyncClient,
        session_id: str,
    ) -> Any:
        """Execute the Eva agent graph.

        Args:
            params: Must contain 'id_restaurant_source'.
                Optional: 'minimum_rank_threshold' (default 3),
                'maximum_events_to_persist' (default 10).
            mcp_client: MCP client with active session.
            http_client: Shared HTTP client.
            session_id: Session identifier.

        Returns:
            Curated events result.
        """
        id_restaurant_source = params.get("id_restaurant_source")
        min_rank = params.get("minimum_rank_threshold", 3)
        max_events = params.get("maximum_events_to_persist", 10)

        if not id_restaurant_source:
            raise ValueError("'id_restaurant_source' is required")

        # Create MCP tools
        preferences_tool = create_mcp_tool(
            tool_name="get_customer_personal_preferences",
            description="Get restaurant preferences, linked teams, and context.",
            mcp_client=mcp_client,
        )

        curate_tool = create_mcp_tool(
            tool_name="curate_events_for_restaurant",
            description=(
                "Persist curated events for a restaurant. "
                "Arguments: id_restaurant_source (int), events (array of curated event objects)."
            ),
            mcp_client=mcp_client,
        )

        tools = [preferences_tool, curate_tool]

        # Create LLM
        settings = get_settings()
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=settings.google_genai_api_key,
            temperature=0.2,
        )
        llm_with_tools = llm.bind_tools(tools)

        # Build graph
        tool_node = ToolNode(tools)

        def should_continue(state: EvaState) -> str:
            """Determine if agent should continue or end."""
            last_message = state["messages"][-1]
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                return "tools"
            return "end"

        async def agent_node(state: EvaState) -> dict[str, Any]:
            """LLM reasoning node."""
            response = await llm_with_tools.ainvoke(state["messages"])
            return {"messages": [response]}

        graph = StateGraph(EvaState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tool_node)
        graph.set_entry_point("agent")
        graph.add_conditional_edges(
            "agent", should_continue, {"tools": "tools", "end": END}
        )
        graph.add_edge("tools", "agent")

        compiled_graph = graph.compile()

        # Build context
        from datetime import date, timedelta

        today = date.today()
        start_date = today + timedelta(days=3)
        end_date = today + timedelta(days=10)

        system_prompt = SYSTEM_PROMPT.format(
            minimum_rank_threshold=min_rank,
            maximum_events_to_persist=max_events,
        )

        context_message = (
            f"Restaurant ID: {id_restaurant_source}\n"
            f"Date range: {start_date.isoformat()} to {end_date.isoformat()}\n"
            f"Minimum rank threshold: {min_rank}\n"
            f"Maximum events to persist: {max_events}\n\n"
            f"Step 1: Get restaurant preferences to understand linked teams and context.\n"
            f"Step 2: Curate relevant events for this period.\n"
            f"Step 3: Call curate_events_for_restaurant with your selections."
        )

        initial_state: EvaState = {
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content=context_message),
            ],
            "result": None,
        }

        # Execute (allow up to 12 iterations like n8n config)
        final_state = await compiled_graph.ainvoke(
            initial_state,
            config={"recursion_limit": 25},
        )

        messages = final_state["messages"]
        last_message = messages[-1]

        logger.info(
            f"Eva completed for restaurant {id_restaurant_source} | "
            f"messages: {len(messages)}"
        )

        return {
            "content": last_message.content if hasattr(last_message, "content") else str(last_message)
        }
