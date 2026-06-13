"""Application configuration using Pydantic Settings."""

from enum import Enum
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    """Application environment."""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8080
    env: Environment = Environment.DEVELOPMENT
    log_level: str = "INFO"

    # LLM Providers
    google_genai_api_key: str = ""
    openai_api_key: str = ""

    # MCP Server
    mcp_server_url: str = (
        "https://mcp-server-1061648321677.europe-west1.run.app/mcp"
    )
    jwt_secret: str = ""

    # Tech Database (MySQL)
    tech_db_user: str = ""
    tech_db_password: str = ""
    tech_db_host: str = ""
    tech_db_port: int = 3306

    # AI Database (PostgreSQL)
    ai_db_user: str = ""
    ai_db_password: str = ""
    ai_db_host: str = ""
    ai_db_port: int = 5432
    ai_database: str = ""

    # Redis (optional)
    redis_url: str = ""

    # Notifications
    google_chat_webhook_url: str = ""

    @property
    def is_production(self) -> bool:
        """Check if running in production."""
        return self.env == Environment.PRODUCTION


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached application settings singleton."""
    return Settings()
