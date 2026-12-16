import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from gateway.cache import ResponseCache
from gateway.config import (
    get_api_keys,
    get_health_timeout,
    get_rate_limit,
    get_request_timeout,
    get_routing_strategy,
    get_server_configs,
)
from gateway.health_monitor import HealthMonitor
from gateway.load_balancer import LoadBalancer
from gateway.metrics import (
    active_requests,
    cache_hits,
    cache_misses,
    failovers,
    gateway_latency,
    gateway_requests,
    inference_latency,
    metrics_response,
    requests_per_model,
    requests_per_server,
    server_health,
)
from gateway.models import GenerateRequest, ServerGenerateRequest
from gateway.security import ApiKeyAuth, RateLimiter
from gateway.server_registry import ServerRegistry

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ai-gateway")

registry = ServerRegistry(get_server_configs())
load_balancer = LoadBalancer(get_routing_strategy())
cache = ResponseCache()
auth = ApiKeyAuth(get_api_keys())
rate_requests, rate_window = get_rate_limit()
rate_limiter = RateLimiter(rate_requests, rate_window)
health_monitor = HealthMonitor(
    registry,
    interval_seconds=float(os.getenv("HEALTH_CHECK_INTERVAL_SECONDS", "5")),
)


@asynccontextmanager
async def lifespan(application: FastAPI):
    await health_monitor.start()
    yield
    await health_monitor.stop()
    await cache.close()


app = FastAPI(
    title="Centralized AI Inference Gateway",
    description="Routes application prompts to independently configured AI servers.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    started = time.monotonic()
    max_bytes = int(os.getenv("MAX_REQUEST_BYTES", "65536"))
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > max_bytes:
        response = JSONResponse(
            status_code=413,
            content={
                "detail": {
                    "message": "Request body is too large",
                    "request_id": request_id,
                }
            },
        )
        response.headers["X-Request-ID"] = request_id
        return response

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_completed request_id=%s method=%s path=%s status=%s "
        "latency_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        (time.monotonic() - started) * 1000,
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    details = []
    for item in error.errors():
        details.append({
            "type": item.get("type"),
            "loc": item.get("loc"),
            "msg": item.get("msg"),
            "input": item.get("input"),
        })
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": "The request payload is invalid",
            "request_id": request_id,
            "detail": details,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request, error: HTTPException
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    detail = error.detail
    if isinstance(detail, dict):
        payload = detail
    else:
        payload = {"message": str(detail)}
    payload.setdefault("request_id", request_id)
    return JSONResponse(
        status_code=error.status_code,
        content={"detail": payload},
        headers=error.headers,
    )


@app.get("/health", tags=["operations"])
async def health() -> dict[str, str]:
    """Gateway liveness endpoint."""
    return {"status": "ready", "service": "gateway"}


@app.get("/ready", tags=["operations"])
async def ready() -> dict:
    """Gateway readiness based on at least one healthy inference server."""
    await registry.check_all()
    healthy = [
        server_id
        for server_id, state in registry.states.items()
        if state.healthy
    ]
    if not healthy:
        raise HTTPException(status_code=503, detail="No inference servers are ready")
    return {"status": "ready", "healthy_servers": healthy}


@app.get("/servers", tags=["operations"])
async def servers_status(
    _auth: None = Depends(auth.verify),
) -> dict:
    await registry.check_all()
    status_payload = registry.status()
    for server_id, state in registry.states.items():
        server_health.labels(server_id=server_id).set(
            1 if state.healthy else 0
        )
    return {"servers": status_payload}


@app.get("/metrics", tags=["operations"])
async def metrics():
    for server_id, state in registry.states.items():
        server_health.labels(server_id=server_id).set(
            1 if state.healthy else 0
        )
    return metrics_response()


@app.post(
    "/v1/generate",
    tags=["inference"],
    summary="Generate an AI response",
)
async def generate(
    request: GenerateRequest,
    _auth: None = Depends(auth.verify),
    _rate_limit: None = Depends(rate_limiter.check),
) -> JSONResponse:
    request_id = str(uuid.uuid4())
    started = time.monotonic()
    active_requests.inc()
    gateway_requests.labels(result="attempted").inc()
    requested_model = request.model or "any"
    requests_per_model.labels(model=requested_model).inc()

    cache_payload = request.model_dump()
    cache_payload["model"] = request.model
    cached = await cache.get(cache_payload)
    if cached is not None:
        cache_hits.inc()
        cached.setdefault("request_id", request_id)
        gateway_requests.labels(result="success").inc()
        gateway_latency.observe(time.monotonic() - started)
        active_requests.dec()
        return JSONResponse(status_code=200, content=cached)

    cache_misses.inc()
    await registry.check_all()
    compatible = registry.compatible_healthy(request.model)

    if not compatible:
        gateway_requests.labels(result="failed").inc()
        active_requests.dec()
        if request.model:
            raise HTTPException(
                status_code=404,
                detail={
                    "message": f"No healthy server provides model '{request.model}'",
                    "model": request.model,
                    "request_id": request_id,
                },
            )
        raise HTTPException(
            status_code=503,
            detail={
                "message": "No AI servers are available",
                "request_id": request_id,
            },
        )

    first = await load_balancer.choose(compatible)
    first_index = compatible.index(first)
    ordered = compatible[first_index:] + compatible[:first_index]
    server_request = ServerGenerateRequest(
        **request.model_dump(),
        request_id=request_id,
    )
    failures: list[str] = []

    try:
        async with httpx.AsyncClient(
            timeout=get_request_timeout()
        ) as client:
            for index, server in enumerate(ordered):
                if index > 0:
                    failovers.labels(from_server=first.server_id).inc()

                load_balancer.mark_started(server.server_id)
                server_started = time.monotonic()
                try:
                    response = await client.post(
                        f"{server.base_url}/v1/generate",
                        json=server_request.model_dump(),
                    )
                    elapsed = time.monotonic() - server_started
                    inference_latency.labels(server_id=server.server_id).observe(
                        elapsed
                    )
                    if response.status_code == 200:
                        payload = response.json()
                        payload["request_id"] = request_id
                        await cache.set(cache_payload, payload)
                        requests_per_server.labels(
                            server_id=server.server_id,
                            model=str(payload.get("model", "unknown")),
                        ).inc()
                        gateway_requests.labels(result="success").inc()
                        gateway_latency.observe(time.monotonic() - started)
                        return JSONResponse(status_code=200, content=payload)

                    await registry.mark_failed(
                        server.server_id,
                        f"HTTP {response.status_code}",
                    )
                    failures.append(
                        f"{server.server_id} returned HTTP {response.status_code}"
                    )
                except (httpx.HTTPError, ValueError) as error:
                    await registry.mark_failed(
                        server.server_id,
                        str(error),
                    )
                    failures.append(
                        f"{server.server_id} could not complete the request: {error}"
                    )
                finally:
                    elapsed = time.monotonic() - server_started
                    load_balancer.mark_finished(server.server_id, elapsed)
    finally:
        active_requests.dec()

    gateway_requests.labels(result="failed").inc()
    raise HTTPException(
        status_code=502,
        detail={
            "message": "All compatible healthy AI servers failed",
            "request_id": request_id,
            "failures": failures,
        },
    )
