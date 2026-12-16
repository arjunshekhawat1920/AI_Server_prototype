import asyncio
import uuid

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from gateway.config import get_ai_servers, get_health_timeout, get_request_timeout
from gateway.load_balancer import RoundRobin

app = FastAPI(
    title="Centralized AI Inference Gateway",
    description="Routes application prompts to replicated inference servers.",
    version="1.0.0",
)
load_balancer = RoundRobin()


class GenerateRequest(BaseModel):
    client_name: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=8000)
    max_tokens: int = Field(default=128, ge=1, le=2048)

    @field_validator("client_name", "prompt")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


class ServerGenerateRequest(GenerateRequest):
    request_id: str


async def check_server(
    client: httpx.AsyncClient, server: tuple[str, str]
) -> bool:
    _, base_url = server
    try:
        response = await client.get(
            f"{base_url}/health",
            timeout=get_health_timeout(),
        )
        return response.status_code == 200
    except httpx.HTTPError:
        return False


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ready", "service": "gateway"}


@app.get("/servers")
async def servers_status() -> dict[str, dict[str, dict[str, bool]]]:
    configured_servers = get_ai_servers()
    async with httpx.AsyncClient() as client:
        statuses = await asyncio.gather(
            *(check_server(client, server) for server in configured_servers)
        )
    return {
        "servers": {
            server_id: {"healthy": is_healthy}
            for (server_id, _), is_healthy in zip(
                configured_servers, statuses, strict=True
            )
        }
    }


@app.post("/v1/generate")
async def generate(request: GenerateRequest) -> JSONResponse:
    request_id = str(uuid.uuid4())
    configured_servers = get_ai_servers()

    async with httpx.AsyncClient(timeout=get_request_timeout()) as client:
        health_checks = await asyncio.gather(
            *(check_server(client, server) for server in configured_servers)
        )
        healthy_servers = [
            server
            for server, is_healthy in zip(
                configured_servers, health_checks, strict=True
            )
            if is_healthy
        ]

        if not healthy_servers:
            raise HTTPException(
                status_code=503,
                detail={
                    "message": "No AI servers are available",
                    "request_id": request_id,
                },
            )

        first_server = await load_balancer.choose(healthy_servers)
        first_index = healthy_servers.index(first_server)
        ordered_servers = (
            healthy_servers[first_index:] + healthy_servers[:first_index]
        )
        server_request = ServerGenerateRequest(
            **request.model_dump(),
            request_id=request_id,
        )
        failures: list[str] = []

        for server_id, base_url in ordered_servers:
            try:
                response = await client.post(
                    f"{base_url}/v1/generate",
                    json=server_request.model_dump(),
                )
                if response.status_code >= 500:
                    failures.append(f"{server_id} returned HTTP {response.status_code}")
                    continue
                return JSONResponse(
                    status_code=response.status_code,
                    content=response.json(),
                )
            except httpx.HTTPError as error:
                failures.append(f"{server_id} could not complete the request: {error}")

    raise HTTPException(
        status_code=502,
        detail={
            "message": "All healthy AI servers failed to process the request",
            "request_id": request_id,
            "failures": failures,
        },
    )
