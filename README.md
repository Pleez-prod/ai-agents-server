# ai-agents-server

LangGraph-powered agentic AI service for restaurant intelligence. Replaces n8n workflow agents with a production-grade Python service deployed on Cloud Run.

## Agents

| Agent | Purpose | Schedule |
|-------|---------|----------|
| **Atena** | Estimates relevant competitors via geo + cuisine + price scoring | Daily 4am |
| **Ronaldo** | Discovers relevant football teams for event-based promotions | Daily |
| **Eva** | Curates upcoming events likely to drive delivery demand | Weekly Monday 11am |
| **Oscar** | Estimates operating cost % using country × cuisine benchmarks | Daily |
| **Lina** | Menu optimization recommendations (two-agent: strategist + validator) | On-demand |
| **Rita** | Promotion strategy and setup (two-agent: strategist + validator) | On-demand |

## Architecture

```
Cloud Scheduler → POST /jobs/{agent_name}
                       ↓
              FastAPI (async, returns 202)
                       ↓
              LangGraph Agent Graph
                       ↓
              MCP Server Tools (HTTP)
                       ↓
              Database / Notifications
```

## Setup

```bash
poetry install
cp .env.example .env  # Fill in values
make run
```

## Development

```bash
make ruff          # Format + lint
make mypy          # Type checking
make unit_test     # Run tests
make package       # Build wheel
```

## Deployment

Deployed via Cloud Build on git tag push → Cloud Run.

```bash
git tag 0.1.0
git push origin 0.1.0
```
