"""Oscar Agent - Operating Costs Estimator.

Estimates combined operating cost % (labor + overhead) for a delivery-focused
restaurant using country × cuisine benchmarks + operational signals.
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

SYSTEM_PROMPT = """You are Oscar, an operating costs estimation agent.

Your task: Estimate the combined operating cost percentage (labor + overhead)
for a delivery-focused restaurant.

## Benchmark Table (Country × Cuisine)

| Country  | Cuisine      | Labor% | Overhead% | Combined% |
|----------|-------------|--------|-----------|-----------|
| Spain    | Fast Food   | 22-28  | 12-16     | 34-44     |
| Spain    | Casual      | 25-32  | 14-18     | 39-50     |
| Spain    | Premium     | 28-35  | 15-20     | 43-55     |
| Portugal | Fast Food   | 20-26  | 11-15     | 31-41     |
| Portugal | Casual      | 23-30  | 13-17     | 36-47     |
| Portugal | Premium     | 26-33  | 14-19     | 40-52     |
| UK       | Fast Food   | 25-32  | 14-18     | 39-50     |
| UK       | Casual      | 28-35  | 16-20     | 44-55     |
| UK       | Premium     | 30-38  | 17-22     | 47-60     |

## Strategy (4 steps):
1. Pick baseline from benchmark table based on country + cuisine type
2. Gather operational signals via `get_restaurant_statistics` tool
3. Apply adjustments: volume (+/-), AOV (+/-), cooking complexity (+/-), 
   location tier (+/-), format (dark kitchen = -5%)
4. Clamp final value to [25, 55] range

## Confidence levels:
- HIGH: Clear cuisine match + strong operational data available
- MED: Approximate cuisine match or limited operational data
- LOW: No clear match, using broad estimates

Output: JSON only.
{{
  "result": {{
    "id_restaurant_source": int,
    "estimated_operating_pct": float,
    "confidence": "HIGH" | "MED" | "LOW",
    "reasoning": str
  }}
}}
"""


class OscarState(TypedDict):
    """State schema for the Oscar agent graph."""

    messages: Annotated[list[Any], add_messages]
    result: dict[str, Any] | None


class OscarAgent(BaseAgent):
    """Operating costs estimation agent."""

    name = "oscar"
    description = "Estimates operating cost % using country × cuisine benchmarks"
    tool_claims = ["get_restaurant_statistics"]

    async def execute(
        self,
        params: dict[str, Any],
        mcp_client: MCPClient,
        http_client: httpx.AsyncClient,
        session_id: str,
    ) -> Any:
        """Execute the Oscar agent graph.

        Args:
            params: Must contain 'id_restaurant_source'.
                Optional: 'country_code', 'cuisine_tags' (list).
            mcp_client: MCP client with active session.
            http_client: Shared HTTP client.
            session_id: Session identifier.

        Returns:
            Operating cost estimation result.
        """
        id_restaurant_source = params.get("id_restaurant_source")
        country_code = params.get("country_code", "")
        cuisine_tags = params.get("cuisine_tags", [])
        restaurant_name = params.get("restaurant_name", "")

        if not id_restaurant_source:
            raise ValueError("'id_restaurant_source' is required")

        # Create MCP tool
        stats_tool = create_mcp_tool(
            tool_name="get_restaurant_statistics",
            description=(
                "Get restaurant sales analytics and operational metrics. "
                "Arguments: id_restaurant_source (int)."
            ),
            mcp_client=mcp_client,
        )

        tools = [stats_tool]

        # Create LLM
        settings = get_settings()
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=settings.google_genai_api_key,
            temperature=0.1,
        )
        llm_with_tools = llm.bind_tools(tools)

        # Build graph
        tool_node = ToolNode(tools)

        def should_continue(state: OscarState) -> str:
            """Determine if agent should continue or end."""
            last_message = state["messages"][-1]
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                return "tools"
            return "end"

        async def agent_node(state: OscarState) -> dict[str, Any]:
            """LLM reasoning node."""
            response = await llm_with_tools.ainvoke(state["messages"])
            return {"messages": [response]}

        graph = StateGraph(OscarState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tool_node)
        graph.set_entry_point("agent")
        graph.add_conditional_edges(
            "agent", should_continue, {"tools": "tools", "end": END}
        )
        graph.add_edge("tools", "agent")

        compiled_graph = graph.compile()

        # Build context
        context_message = (
            f"Restaurant: {restaurant_name} (ID: {id_restaurant_source})\n"
            f"Country: {country_code}\n"
            f"Cuisine tags: {', '.join(cuisine_tags) if cuisine_tags else 'Unknown'}\n\n"
            f"Step 1: Call get_restaurant_statistics to gather operational signals.\n"
            f"Step 2: Apply the 4-step strategy to estimate operating costs.\n"
            f"Step 3: Return the result as JSON."
        )

        initial_state: OscarState = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=context_message),
            ],
            "result": None,
        }

        final_state = await compiled_graph.ainvoke(initial_state)

        messages = final_state["messages"]
        last_message = messages[-1]

        logger.info(
            f"Oscar completed for restaurant {id_restaurant_source} | "
            f"messages: {len(messages)}"
        )

        return {
            "content": last_message.content if hasattr(last_message, "content") else str(last_message)
        }
