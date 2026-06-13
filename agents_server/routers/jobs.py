"""Job scheduler endpoints - triggered by Cloud Scheduler."""

import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from agents_server.agents.registry import get_agent_registry
from agents_server.logger import logger
from agents_server.models.schemas import (
    JobRequest,
    JobResponse,
    JobStatus,
)

router = APIRouter()

# In-memory job status tracking (replace with Redis in production)
_job_statuses: dict[str, JobStatus] = {}


@router.post("/{agent_name}", response_model=JobResponse, status_code=202)
async def trigger_agent_job(
    agent_name: str,
    request: Request,
    background_tasks: BackgroundTasks,
    body: JobRequest | None = None,
) -> JobResponse:
    """Trigger an agent job asynchronously.

    Cloud Scheduler POSTs here on cron schedule.
    Returns 202 immediately, processes in background.
    """
    registry = get_agent_registry()

    if not registry.has_agent(agent_name):
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_name}' not found. "
            f"Available: {registry.list_agents()}",
        )

    job_id = str(uuid.uuid4())
    _job_statuses[job_id] = JobStatus(
        job_id=job_id,
        agent_name=agent_name,
        status="accepted",
    )

    background_tasks.add_task(
        _execute_agent_job,
        job_id=job_id,
        agent_name=agent_name,
        http_client=request.app.state.http_client,
        params=body.params if body else {},
    )

    logger.info(f"Job {job_id} accepted for agent '{agent_name}'")
    return JobResponse(job_id=job_id, status="accepted")


@router.get("/{agent_name}/status/{job_id}")
async def get_job_status(agent_name: str, job_id: str) -> JobStatus:
    """Check the status of a background job."""
    if job_id not in _job_statuses:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return _job_statuses[job_id]


async def _execute_agent_job(
    job_id: str,
    agent_name: str,
    http_client: object,
    params: dict,
) -> None:
    """Execute an agent job in the background."""
    try:
        _job_statuses[job_id].status = "running"
        registry = get_agent_registry()
        agent = registry.get_agent(agent_name)

        result = await agent.run(params=params, http_client=http_client)

        _job_statuses[job_id].status = "completed"
        _job_statuses[job_id].result = result
        logger.info(f"Job {job_id} completed for agent '{agent_name}'")

    except Exception as e:
        _job_statuses[job_id].status = "failed"
        _job_statuses[job_id].error = str(e)
        logger.error(f"Job {job_id} failed for agent '{agent_name}': {e}")
