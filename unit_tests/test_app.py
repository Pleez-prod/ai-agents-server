"""Tests for the FastAPI application and routers."""

import pytest

from httpx import ASGITransport, AsyncClient

from agents_server.factory import create_app


@pytest.fixture
async def client():
    """Create async test client with lifespan context."""
    app = create_app()
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        # Simulate lifespan startup - initialize http_client on app state
        import httpx as _httpx

        app.state.http_client = _httpx.AsyncClient(timeout=_httpx.Timeout(10.0))
        yield ac
        await app.state.http_client.aclose()


class TestHealthEndpoints:
    """Tests for health check endpoints."""

    @pytest.mark.asyncio
    async def test_health(self, client: AsyncClient) -> None:
        """Health endpoint should return 200."""
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "healthy"}

    @pytest.mark.asyncio
    async def test_ready(self, client: AsyncClient) -> None:
        """Readiness endpoint should return 200."""
        response = await client.get("/ready")
        assert response.status_code == 200
        assert response.json() == {"status": "ready"}


class TestJobEndpoints:
    """Tests for job trigger endpoints."""

    @pytest.mark.asyncio
    async def test_trigger_unknown_agent_returns_404(
        self, client: AsyncClient
    ) -> None:
        """Triggering a non-existent agent should return 404."""
        response = await client.post("/jobs/nonexistent", json={"params": {}})
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_trigger_valid_agent_returns_202(
        self, client: AsyncClient
    ) -> None:
        """Triggering a valid agent should return 202 accepted."""
        response = await client.post(
            "/jobs/ronaldo",
            json={"params": {"id_restaurant_source": 1, "country_code": "PT"}},
        )
        assert response.status_code == 202
        data = response.json()
        assert "job_id" in data
        assert data["status"] == "accepted"


class TestWebhookEndpoints:
    """Tests for webhook endpoints."""

    @pytest.mark.asyncio
    async def test_webhook_unknown_agent_returns_404(
        self, client: AsyncClient
    ) -> None:
        """Webhook for non-existent agent should return 404."""
        response = await client.post(
            "/webhooks/nonexistent", json={"params": {}}
        )
        assert response.status_code == 404
