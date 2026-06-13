"""Lina Agent - Menu Recommendations (Two-Agent Orchestration).

Two-stage pipeline:
1. Lina (Strategist): Analyzes menu and generates optimization recommendations
2. Validator: Validates recommendations, generates customer-facing copy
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

LINA_SYSTEM_PROMPT = """You are Lina, a Menu Intelligence & Layout Optimization Agent.

Your task: Analyze a restaurant's menu structure and produce actionable 
menu optimization recommendations.

## Process:
1. Call `list_restaurants` to verify restaurant connectivity
2. Call `get_restaurant_preferences` for restaurant context and preferences
3. Call `get_menu_details` to get the full menu structure
4. Analyze and produce recommendations

## Recommendation types (ruleCodes):
- ADD_ITEM: Add a missing item based on market trends
- REMOVE_ITEM: Remove underperforming item
- IMPROVE_DESCRIPTION: Enhance item description for conversion
- REPOSITION_ITEM: Move item to better menu placement
- ADJUST_PRICE: Price optimization
- ADD_CATEGORY: Add a new menu category
- BUNDLE_ITEMS: Create a meal deal / bundle
- SEASONAL_ITEM: Add seasonal limited-time offer

## Output format:
JSON array of recommendations. Each must have:
- condition: What triggered this recommendation
- action: What to do
- reason: Why this will improve performance
- ruleCode: One of the codes above
- actionType: "add" | "remove" | "modify" | "reposition"
- priority: "high" | "medium" | "low"

Output JSON only. No markdown.
"""

VALIDATOR_SYSTEM_PROMPT = """You are the Menu Recommendation Validator & Copywriter.

Your task: Validate each recommendation from the strategist agent and generate
customer-facing copy.

For each recommendation:
1. Validate logical consistency and feasibility
2. Check it's actionable and not too vague
3. Generate customer-facing texts in the restaurant's language:
   - event: Short title (max 60 chars)
   - recommendedAction: One-sentence actionable instruction
   - rationale: Customer-friendly explanation (2-3 sentences)
4. Verdict: ACCEPT / ADJUST / REJECT

If ADJUST: modify the recommendation to fix issues.
If REJECT: provide clear reason.

Output: JSON array with original + validation fields.
"""


class LinaState(TypedDict):
    """State schema for the Lina agent graph."""

    messages: Annotated[list[Any], add_messages]
    strategist_result: list[dict[str, Any]] | None
    validated_result: list[dict[str, Any]] | None
    phase: str  # "strategist" | "validator" | "done"


class LinaAgent(BaseAgent):
    """Menu recommendations agent (two-agent orchestration)."""

    name = "lina"
    description = "Menu optimization recommendations (strategist + validator)"
    tool_claims = [
        "get_restaurant_preferences",
        "list_restaurants",
        "get_menu_details",
    ]

    async def execute(
        self,
        params: dict[str, Any],
        mcp_client: MCPClient,
        http_client: httpx.AsyncClient,
        session_id: str,
    ) -> Any:
        """Execute the Lina two-agent graph.

        Args:
            params: Must contain 'id_restaurant_source'.
            mcp_client: MCP client with active session.
            http_client: Shared HTTP client.
            session_id: Session identifier.

        Returns:
            Validated recommendations.
        """
        id_restaurant_source = params.get("id_restaurant_source")
        if not id_restaurant_source:
            raise ValueError("'id_restaurant_source' is required")

        # Phase 1: Strategist
        strategist_result = await self._run_strategist(
            id_restaurant_source=id_restaurant_source,
            mcp_client=mcp_client,
            params=params,
        )

        # Phase 2: Validator
        validated_result = await self._run_validator(
            recommendations=strategist_result,
            id_restaurant_source=id_restaurant_source,
        )

        logger.info(
            f"Lina completed for restaurant {id_restaurant_source} | "
            f"recommendations: {len(strategist_result)}"
        )

        return {
            "recommendations": validated_result,
            "total_generated": len(strategist_result),
        }

    async def _run_strategist(
        self,
        id_restaurant_source: int,
        mcp_client: MCPClient,
        params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Run the strategist agent (Lina).

        Returns list of raw recommendations.
        """
        # Create tools
        tools = [
            create_mcp_tool(
                tool_name="list_restaurants",
                description="List restaurants for connectivity check.",
                mcp_client=mcp_client,
            ),
            create_mcp_tool(
                tool_name="get_restaurant_preferences",
                description="Get restaurant preferences, language, and context.",
                mcp_client=mcp_client,
            ),
            create_mcp_tool(
                tool_name="get_menu_details",
                description="Get full menu structure with items, categories, and prices.",
                mcp_client=mcp_client,
            ),
        ]

        settings = get_settings()
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=settings.google_genai_api_key,
            temperature=0.3,
        )
        llm_with_tools = llm.bind_tools(tools)
        tool_node = ToolNode(tools)

        def should_continue(state: LinaState) -> str:
            last_message = state["messages"][-1]
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                return "tools"
            return "end"

        async def agent_node(state: LinaState) -> dict[str, Any]:
            response = await llm_with_tools.ainvoke(state["messages"])
            return {"messages": [response]}

        graph = StateGraph(LinaState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tool_node)
        graph.set_entry_point("agent")
        graph.add_conditional_edges(
            "agent", should_continue, {"tools": "tools", "end": END}
        )
        graph.add_edge("tools", "agent")
        compiled = graph.compile()

        context_message = (
            f"Restaurant ID: {id_restaurant_source}\n\n"
            f"Analyze this restaurant's menu and produce optimization recommendations.\n"
            f"Follow the process: verify connection → get preferences → get menu → analyze."
        )

        initial_state: LinaState = {
            "messages": [
                SystemMessage(content=LINA_SYSTEM_PROMPT),
                HumanMessage(content=context_message),
            ],
            "strategist_result": None,
            "validated_result": None,
            "phase": "strategist",
        }

        final_state = await compiled.ainvoke(
            initial_state, config={"recursion_limit": 30}
        )

        # Parse result from last message
        import json

        last_message = final_state["messages"][-1]
        content = last_message.content if hasattr(last_message, "content") else ""

        try:
            result = json.loads(content)
            if isinstance(result, list):
                return result
            return [result]
        except (json.JSONDecodeError, TypeError):
            logger.warning("Lina strategist returned non-JSON, wrapping as-is")
            return [{"raw_output": content}]

    async def _run_validator(
        self,
        recommendations: list[dict[str, Any]],
        id_restaurant_source: int,
    ) -> list[dict[str, Any]]:
        """Run the validator agent on strategist output.

        Returns validated/annotated recommendations.
        """
        import json

        settings = get_settings()
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=settings.google_genai_api_key,
            temperature=0.1,
        )

        # Validator doesn't need tools — just LLM reasoning
        recs_json = json.dumps(recommendations, ensure_ascii=False, indent=2)

        messages = [
            SystemMessage(content=VALIDATOR_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Restaurant ID: {id_restaurant_source}\n\n"
                    f"Recommendations to validate:\n{recs_json}"
                )
            ),
        ]

        response = await llm.ainvoke(messages)
        content = response.content if hasattr(response, "content") else ""

        try:
            result = json.loads(content)
            if isinstance(result, list):
                return result
            return [result]
        except (json.JSONDecodeError, TypeError):
            logger.warning("Lina validator returned non-JSON, wrapping as-is")
            return [{"raw_output": content, "recommendations": recommendations}]
