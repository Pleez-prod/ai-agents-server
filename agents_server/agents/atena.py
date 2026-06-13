"""Atena Agent - Competitor Estimator.

Estimates which nearby restaurants are the most relevant competitors
for benchmarking. Uses geo-proximity, cuisine tags, categories, and
price similarity scoring.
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

SYSTEM_PROMPT = """You are Atena, a competitor estimation agent.

Your task: Select the most relevant competitors for a restaurant from a 
pre-scored candidate list. You receive candidates already scored by:
- Shared cuisine tags (3x weight)
- Shared menu categories (2x weight)  
- Geographic proximity (2x weight)
- Price range similarity (1x weight)
- Menu size similarity (1x weight)

Rules:
- Select up to {max_estimated} competitors from the candidates
- Assign a confidence score to each:
  - 0.9: Strong match (high overlap in tags + categories + nearby)
  - 0.7: Moderate match (some overlap, reasonable proximity)
  - 0.5: Weak match (only geographic or size similarity)
- Prefer quality over quantity — fewer high-confidence picks over many low-confidence
- You MUST call `save_estimated_competitors` exactly once with your selections

Output format: JSON only. No markdown, no extra text.
{{
  "estimated_competitors": [
    {{"id_restaurant_source": int, "confidence": float, "reason": str}}
  ]
}}
"""


class AtenaState(TypedDict):
    """State schema for the Atena agent graph."""

    messages: Annotated[list[Any], add_messages]
    candidates: list[dict[str, Any]]
    result: dict[str, Any] | None


class AtenaAgent(BaseAgent):
    """Competitor estimation agent."""

    name = "atena"
    description = "Estimates relevant competitors via geo + cuisine + price scoring"
    tool_claims = ["get_customer_personal_preferences", "save_estimated_competitors"]

    async def execute(
        self,
        params: dict[str, Any],
        mcp_client: MCPClient,
        http_client: httpx.AsyncClient,
        session_id: str,
    ) -> Any:
        """Execute the Atena agent graph.

        Args:
            params: Must contain 'id_restaurant_source'.
                Optional: 'max_estimated' (default 10), 'candidates' (pre-scored list).
            mcp_client: MCP client with active session.
            http_client: Shared HTTP client.
            session_id: Session identifier.

        Returns:
            Estimated competitors result.
        """
        id_restaurant_source = params.get("id_restaurant_source")
        max_estimated = params.get("max_estimated", 10)
        candidates = params.get("candidates", [])

        if not id_restaurant_source:
            raise ValueError("'id_restaurant_source' is required")

        # Create MCP tools
        save_competitors_tool = create_mcp_tool(
            tool_name="save_estimated_competitors",
            description=(
                "Save estimated competitors for a restaurant. "
                "Arguments: id_restaurant_source (int), "
                "competitors (array of {id_restaurant_source, confidence, reason})."
            ),
            mcp_client=mcp_client,
        )

        get_preferences_tool = create_mcp_tool(
            tool_name="get_customer_personal_preferences",
            description="Get customer/restaurant personal preferences and context.",
            mcp_client=mcp_client,
        )

        tools = [save_competitors_tool, get_preferences_tool]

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

        def should_continue(state: AtenaState) -> str:
            """Determine if agent should continue or end."""
            last_message = state["messages"][-1]
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                return "tools"
            return "end"

        async def agent_node(state: AtenaState) -> dict[str, Any]:
            """LLM reasoning node."""
            response = await llm_with_tools.ainvoke(state["messages"])
            return {"messages": [response]}

        graph = StateGraph(AtenaState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tool_node)
        graph.set_entry_point("agent")
        graph.add_conditional_edges(
            "agent", should_continue, {"tools": "tools", "end": END}
        )
        graph.add_edge("tools", "agent")

        compiled_graph = graph.compile()

        # Build context message with candidates
        import json

        candidates_text = json.dumps(candidates[:20], ensure_ascii=False, indent=2)
        context_message = (
            f"Restaurant ID: {id_restaurant_source}\n"
            f"Max competitors to select: {max_estimated}\n\n"
            f"Pre-scored candidates (top 20 by composite score):\n"
            f"{candidates_text}\n\n"
            f"Select the best competitors and save them."
        )

        system_prompt = SYSTEM_PROMPT.format(max_estimated=max_estimated)

        initial_state: AtenaState = {
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content=context_message),
            ],
            "candidates": candidates,
            "result": None,
        }

        # Execute
        final_state = await compiled_graph.ainvoke(initial_state)

        messages = final_state["messages"]
        last_message = messages[-1]

        logger.info(
            f"Atena completed for restaurant {id_restaurant_source} | "
            f"messages: {len(messages)}"
        )

        return {
            "content": last_message.content if hasattr(last_message, "content") else str(last_message)
        }
