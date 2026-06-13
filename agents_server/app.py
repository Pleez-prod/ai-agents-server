"""FastAPI application entry point."""

import uvicorn

from agents_server.config import get_settings
from agents_server.factory import create_app

app = create_app()

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "agents_server.app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.env.value == "development",
        log_level=settings.log_level.lower(),
    )
