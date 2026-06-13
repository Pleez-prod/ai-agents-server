"""Rita Agent - Promotions (Two-Agent Orchestration).

Most complex agent. Two-stage pipeline:
1. Rita (Strategist): Analyzes context signals and produces promotion configs
2. Validator: Validates overlap, compliance, generates customer-facing copy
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

RITA_SYSTEM_PROMPT = """You are Rita, a Promotions Strategy Agent.

Your task: Analyze restaurant data and context signals to produce concrete, 
implementable promotion setups for delivery platforms.

## Promotion Archetypes (ruleCodes):
- BOGO_SAME_ITEM: Buy one get one free (same item)
- BOGO_CROSS_ITEM: Buy one get one free (different item)
- FREE_ITEM_WITH_THRESHOLD: Free item when order exceeds threshold
- SXPY_EURO: Spend X pay Y (euro discount)
- SXPY_PCT: Spend X get Y% off
- FREE_DELIVERY: Free delivery promotion
- PERCENTAGE_OFF: Flat percentage discount
- HAPPY_HOUR: Time-limited discount window
- BUNDLE_DEAL: Multi-item bundle at reduced price
- FLASH_SALE: Short-duration deep discount
- NEW_CUSTOMER: First-order discount
- LOYALTY_REWARD: Repeat customer incentive

## Decision Process:
1. Call `list_restaurants` to verify connection
2. Call `get_restaurant_preferences` for context
3. Call `list_active_promotions` to check current state
4. Call `list_promotions_history` for past performance
5. Call `list_products_statistics` for item-level data
6. Call `get_restaurant_statistics` for overall metrics
7. Call `get_weather_forecast` for weather signals
8. Call `list_upcoming_demand_events` for event triggers
9. Call `list_competitor_promotions` for competitive context
10. Synthesize and produce promotion recommendations

## Hard Rules:
- Default stance = NO promotion unless specific trigger exists
- Minimum 5-day duration for any promotion
- AOV must not be cannibalized (guard against basket-size erosion)
- No overlapping promotions of same type on same platform
- Respect cooldown periods (7 days between same ruleCode)
- Omnibus compliance: reference price must be valid 30-day low

Output: JSON array of promotion configs. No markdown.
"""

RITA_VALIDATOR_SYSTEM_PROMPT = """You are the Promotion Recommendation Validator & Copywriter.

Validate each promotion recommendation:
1. Check for overlap with active promotions
2. Verify cooldown compliance (7 days since last same type)
3. Validate AOV impact won't be negative
4. Check duration >= 5 days
5. Generate customer-facing texts in restaurant's language:
   - event: Promo title (max 60 chars)
   - recommendedAction: Setup instruction
   - rationale: Why this promotion makes sense (2-3 sentences)
6. Verdict: ACCEPT / ADJUST / REJECT

Output: JSON array with validation annotations.
"""


class RitaState(TypedDict):
    """State schema for the Rita agent graph."""

    messages: Annotated[list[Any], add_messages]
    strategist_result: list[dict[str, Any]] | None
    validated_result: list[dict[str, Any]] | None
    phase: str


class RitaAgent(BaseAgent):
    """Promotions strategy agent (two-agent orchestration)."""

    name = "rita"
    description = "Promotion strategy and setup (strategist + validator)"
    tool_claims = [
        "get_restaurant_preferences",
        "list_restaurants",
        "list_products_in_active_promotions",
        "list_promotions_history",
        "list_active_promotions",
        "get_weather_forecast",
        "list_upcoming_demand_events",
        "list_competitor_promotions",
        "list_recommendations",
        "list_products_statistics",
        "list_promotions_statistics",
        "get_promotion_statistics",
        "get_restaurant_statistics",
        "list_active_promotion_triggers",
    ]

    async def execute(
        self,
        params: dict[str, Any],
        mcp_client: MCPClient,
        http_client: httpx.AsyncClient,
        session_id: str,
    ) -> Any:
        """Execute the Rita two-agent graph.

        Args:
            params: Must contain 'id_restaurant_source'.
            mcp_client: MCP client with active session.
            http_client: Shared HTTP client.
            session_id: Session identifier.

        Returns:
            Validated promotion recommendations.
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

        if not strategist_result:
            logger.info(
                f"Rita: No promotions recommended for {id_restaurant_source}"
            )
            return {"recommendations": [], "total_generated": 0}

        # Phase 2: Validator
        validated_result = await self._run_validator(
            recommendations=strategist_result,
            id_restaurant_source=id_restaurant_source,
        )

        logger.info(
            f"Rita completed for restaurant {id_restaurant_source} | "
            f"generated: {len(strategist_result)} | "
            f"validated: {len(validated_result)}"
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
        """Run Rita strategist agent."""
        tool_definitions = [
            ("list_restaurants", "List restaurants for connectivity check."),
            ("get_restaurant_preferences", "Get restaurant preferences and context."),
            ("list_active_promotions", "List currently active promotions."),
            ("list_promotions_history", "Get historical promotion performance data."),
            ("list_products_statistics", "Get product-level performance statistics."),
            ("get_restaurant_statistics", "Get overall restaurant sales metrics."),
            ("get_weather_forecast", "Get weather forecast for the restaurant location."),
            ("list_upcoming_demand_events", "List upcoming events that may drive demand."),
            ("list_competitor_promotions", "List competitor promotions for context."),
            ("list_active_promotion_triggers", "List active promotion trigger rules."),
        ]

        tools = [
            create_mcp_tool(
                tool_name=name,
                description=desc,
                mcp_client=mcp_client,
            )
            for name, desc in tool_definitions
        ]

        settings = get_settings()
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=settings.google_genai_api_key,
            temperature=0.3,
        )
        llm_with_tools = llm.bind_tools(tools)
        tool_node = ToolNode(tools)

        def should_continue(state: RitaState) -> str:
            last_message = state["messages"][-1]
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                return "tools"
            return "end"

        async def agent_node(state: RitaState) -> dict[str, Any]:
            response = await llm_with_tools.ainvoke(state["messages"])
            return {"messages": [response]}

        graph = StateGraph(RitaState)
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
            f"Analyze this restaurant and determine if any promotions are warranted.\n"
            f"Follow the 10-step decision process. Remember: default stance is NO promotion\n"
            f"unless a specific trigger justifies it."
        )

        initial_state: RitaState = {
            "messages": [
                SystemMessage(content=RITA_SYSTEM_PROMPT),
                HumanMessage(content=context_message),
            ],
            "strategist_result": None,
            "validated_result": None,
            "phase": "strategist",
        }

        final_state = await compiled.ainvoke(
            initial_state, config={"recursion_limit": 40}
        )

        # Parse result
        import json

        last_message = final_state["messages"][-1]
        content = last_message.content if hasattr(last_message, "content") else ""

        try:
            result = json.loads(content)
            if isinstance(result, list):
                return result
            if isinstance(result, dict) and "recommendations" in result:
                return result["recommendations"]
            return [result]
        except (json.JSONDecodeError, TypeError):
            logger.warning("Rita strategist returned non-JSON")
            return []

    async def _run_validator(
        self,
        recommendations: list[dict[str, Any]],
        id_restaurant_source: int,
    ) -> list[dict[str, Any]]:
        """Run the validator agent on strategist output."""
        import json

        settings = get_settings()
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=settings.google_genai_api_key,
            temperature=0.1,
        )

        recs_json = json.dumps(recommendations, ensure_ascii=False, indent=2)

        messages = [
            SystemMessage(content=RITA_VALIDATOR_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Restaurant ID: {id_restaurant_source}\n\n"
                    f"Promotion recommendations to validate:\n{recs_json}"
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
            logger.warning("Rita validator returned non-JSON")
            return [{"raw_output": content, "recommendations": recommendations}]
