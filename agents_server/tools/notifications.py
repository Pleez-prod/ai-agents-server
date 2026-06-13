"""Notification tools - Google Chat, WhatsApp."""

import httpx

from agents_server.config import get_settings
from agents_server.logger import logger


async def send_google_chat_message(
    message: str,
    webhook_url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> bool:
    """Send a message to Google Chat via webhook.

    Args:
        message: The message text to send.
        webhook_url: Override webhook URL. Defaults to settings.
        http_client: Optional shared HTTP client.

    Returns:
        True if sent successfully.
    """
    settings = get_settings()
    url = webhook_url or settings.google_chat_webhook_url

    if not url:
        logger.warning("Google Chat webhook URL not configured, skipping.")
        return False

    payload = {"text": message}

    try:
        if http_client:
            response = await http_client.post(url, json=payload)
        else:
            async with httpx.AsyncClient() as client:
                response = await client.post(url, json=payload)

        if response.status_code == 200:
            return True
        logger.error(f"Google Chat error: {response.status_code} - {response.text}")
        return False

    except Exception as e:
        logger.error(f"Failed to send Google Chat message: {e}")
        return False


async def send_agent_completion_notification(
    agent_name: str,
    success: bool,
    details: str = "",
    http_client: httpx.AsyncClient | None = None,
) -> None:
    """Send a standardized agent completion notification.

    Args:
        agent_name: Name of the agent that completed.
        success: Whether the agent succeeded.
        details: Additional context.
        http_client: Optional shared HTTP client.
    """
    emoji = "✅" if success else "❌"
    status = "completed" if success else "failed"
    message = f"{emoji} Agent *{agent_name}* {status}"
    if details:
        message += f"\n{details}"

    await send_google_chat_message(message, http_client=http_client)
