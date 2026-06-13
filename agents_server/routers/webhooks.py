"""Webhook endpoints - for direct agent invocation (single restaurant)."""

from fastapi import APIRouter, HTTPException, Request

from agents_server.agents.registry import get_agent_registry
from agents_server.logger import logger
from agents_server.models.schemas import WebhookRequest, WebhookResponse

router = APIRouter()


@router.post("/{agent_name}", response_model=WebhookResponse)
async def invoke_agent_webhook(
    agent_name: str,
    request: Request,
    body: WebhookRequest,
) -> WebhookResponse:
    """Invoke an agent synchronously for a single restaurant.

    Used for on-demand invocations (e.g., from backoffice or other services).
    Waits for completion and returns the result directly.
    """
    registry = get_agent_registry()

    if not registry.has_agent(agent_name):
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_name}' not found. "
            f"Available: {registry.list_agents()}",
        )

    try:
        agent = registry.get_agent(agent_name)
        result = await agent.run(
            params=body.params,
            http_client=request.app.state.http_client,
        )
        return WebhookResponse(agent_name=agent_name, result=result)

    except Exception as e:
        logger.error(f"Webhook invocation failed for '{agent_name}': {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
