import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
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
from gateway.guardrails import (
    GuardrailViolation,
    prompt_injection_risk_flags,
    validate_input,
    validate_output,
)
from gateway.load_balancer import LoadBalancer
from gateway.litellm_router import LiteLLMModelRouter, LiteLLMRequestError
from gateway.metrics import (
    active_requests,
    backend_health,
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
from gateway.models import GenerateRequest, GenerateResponse, ServerGenerateRequest
from gateway.security import ApiKeyAuth, RateLimiter
from gateway.server_registry import ServerRegistry
from gateway.structured_logging import JsonLogFormatter

logger = logging.getLogger("ai-gateway")
logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
if not logger.handlers:
    log_handler = logging.StreamHandler()
    log_handler.setFormatter(JsonLogFormatter())
    logger.addHandler(log_handler)
logger.propagate = False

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
litellm_router = LiteLLMModelRouter()
default_model_id = os.getenv("DEFAULT_MODEL_ID", "").strip()
if default_model_id and not litellm_router.supports(default_model_id):
    raise ValueError(
        "DEFAULT_MODEL_ID must match a model_name in litellm_config.yaml"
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
    else:
        response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_completed",
        extra={
            "structured_fields": {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": round(
                    (time.monotonic() - started) * 1000,
                    2,
                ),
            }
        },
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
    """Gateway readiness based on at least one healthy configured backend."""
    await registry.check_all()
    healthy = [
        server_id
        for server_id, state in registry.states.items()
        if state.healthy
    ]
    healthy_models = [
        str(backend["model_id"])
        for backend in await litellm_router.check_backends(get_health_timeout())
        if backend["healthy"]
    ]
    if not healthy and not healthy_models:
        raise HTTPException(status_code=503, detail="No inference servers are ready")
    return {
        "status": "ready",
        "healthy_servers": healthy,
        "healthy_models": healthy_models,
    }


@app.get("/servers", tags=["operations"])
async def servers_status(
    _auth: str | None = Depends(auth.verify),
) -> dict:
    await registry.check_all()
    status_payload = registry.status()
    for server_id, state in registry.states.items():
        server_health.labels(server_id=server_id).set(
            1 if state.healthy else 0
        )
    return {"servers": status_payload}


@app.get(
    "/backends",
    tags=["operations"],
    dependencies=[Depends(auth.verify)],
)
async def backends_status() -> dict[str, object]:
    await registry.check_all()
    server_status = registry.status()
    for server_id, state in registry.states.items():
        server_health.labels(server_id=server_id).set(
            1 if state.healthy else 0
        )

    model_backends = await litellm_router.check_backends(
        get_health_timeout()
    )
    for backend in model_backends:
        backend_health.labels(
            backend=str(backend["backend"]),
            model_id=str(backend["model_id"]),
        ).set(1 if backend["healthy"] else 0)
    return {
        "inference_servers": server_status,
        "model_backends": model_backends,
    }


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
    response_model=GenerateResponse,
)
async def generate(
    request: GenerateRequest,
    http_request: Request,
    _auth: str | None = Depends(auth.verify),
    _rate_limit: None = Depends(rate_limiter.check),
) -> JSONResponse:
    try:
        validate_input(request.prompt)
    except GuardrailViolation as error:
        raise HTTPException(
            status_code=422,
            detail={"code": error.code, "message": str(error)},
        ) from error

    request_id = getattr(http_request.state, "request_id", str(uuid.uuid4()))
    risk_flags = prompt_injection_risk_flags(request.prompt)
    if risk_flags:
        logger.warning(
            "prompt_injection_risk_detected",
            extra={
                "structured_fields": {
                    "request_id": request_id,
                    "client_name": request.client_name,
                    "risk_flags": risk_flags,
                }
            },
        )
    started = time.monotonic()
    active_requests.inc()
    gateway_requests.labels(result="attempted").inc()
    selected_model = request.model or default_model_id or None
    requested_model = selected_model or "any"
    requests_per_model.labels(model=requested_model).inc()

    cache_payload = request.model_dump(exclude={"cache_response"})
    cache_payload["model"] = selected_model
    cache_payload["cache_scope"] = (
        f"api-key:{_auth}"
        if _auth is not None
        else f"client:{request.client_name}"
    )
    should_cache = cache.enabled and request.cache_response
    cache_status = (
        "miss"
        if should_cache
        else "bypassed"
        if cache.enabled
        else "disabled"
    )
    if should_cache:
        cached = await cache.get(cache_payload)
        if cached is not None:
            try:
                cached["response"] = _validated_output(
                    cached.get("response"),
                    request_id,
                    selected_model,
                )
            except HTTPException:
                active_requests.dec()
                raise
            cache_hits.inc()
            cached["request_id"] = request_id
            cached["cache_status"] = "hit"
            cached["response_time_ms"] = round(
                (time.monotonic() - started) * 1000, 2
            )
            cached_model = cached.get("model")
            if (
                isinstance(cached_model, str)
                and cached_model in litellm_router.served_models
            ):
                cached["model"] = litellm_router.served_models[cached_model]
            cached.setdefault("requested_model", selected_model)
            cached.setdefault("backend", cached.get("mode") or "unknown")
            cached.setdefault("mode", cached.get("backend") or "unknown")
            cached.setdefault("fallback_used", False)
            gateway_requests.labels(result="success").inc()
            gateway_latency.observe(time.monotonic() - started)
            active_requests.dec()
            logger.info(
                "response_cache_hit",
                extra={
                    "structured_fields": {
                        "request_id": request_id,
                        "client_name": request.client_name,
                        "model": selected_model,
                        "cache_status": "hit",
                    }
                },
            )
            return JSONResponse(status_code=200, content=cached)

        cache_misses.inc()

    logger.info(
        "response_cache_" + cache_status,
        extra={
            "structured_fields": {
                "request_id": request_id,
                "client_name": request.client_name,
                "model": selected_model,
                "cache_status": cache_status,
            }
        },
    )
    if selected_model and litellm_router.supports(selected_model):
        try:
            completion = await litellm_router.complete(
                model_id=selected_model,
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
            )
        except LiteLLMRequestError:
            logger.error(
                "litellm_request_failed",
                extra={
                    "structured_fields": {
                        "request_id": request_id,
                        "client_name": request.client_name,
                        "model": selected_model,
                    }
                },
            )
            gateway_requests.labels(result="failed").inc()
            raise HTTPException(
                status_code=502,
                detail={
                    "message": "The selected model could not complete the request",
                    "model": selected_model,
                    "request_id": request_id,
                },
            ) from None
        finally:
            active_requests.dec()

        guarded_response = _validated_output(
            completion.response,
            request_id,
            selected_model,
        )
        payload = {
            "request_id": request_id,
            "client_name": request.client_name,
            "server_id": f"litellm-{completion.backend.lower().replace('.', '')}",
            "model": completion.model,
            "requested_model": completion.requested_model,
            "mode": completion.backend,
            "backend": completion.backend,
            "response": guarded_response,
            "response_time_ms": round(
                (time.monotonic() - started) * 1000, 2
            ),
            "cache_status": cache_status,
            "fallback_used": completion.fallback_used,
        }
        elapsed = time.monotonic() - started
        inference_latency.labels(server_id=payload["server_id"]).observe(elapsed)
        if should_cache and not completion.fallback_used:
            await cache.set(cache_payload, payload)
        requests_per_server.labels(
            server_id=payload["server_id"],
            model=completion.model,
        ).inc()
        gateway_requests.labels(result="success").inc()
        gateway_latency.observe(time.monotonic() - started)
        logger.info(
            "litellm_request_completed",
            extra={
                "structured_fields": {
                    "request_id": request_id,
                    "client_name": request.client_name,
                    "model": completion.model,
                    "backend": completion.backend,
                    "fallback_used": completion.fallback_used,
                }
            },
        )
        return JSONResponse(status_code=200, content=payload)

    await registry.check_all()
    compatible = registry.compatible_healthy(selected_model)

    if not compatible:
        gateway_requests.labels(result="failed").inc()
        active_requests.dec()
        if selected_model:
            raise HTTPException(
                status_code=404,
                detail={
                    "message": f"No healthy server provides model '{selected_model}'",
                    "model": selected_model,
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
                        if not isinstance(payload, dict):
                            raise ValueError(
                                "Inference server returned an invalid response"
                            )
                        actual_model = payload.get("model")
                        if not isinstance(actual_model, str) or not actual_model.strip():
                            raise ValueError(
                                "Inference server response is missing its model"
                            )
                        payload["response"] = _validated_output(
                            payload.get("response"),
                            request_id,
                            selected_model or actual_model,
                        )
                        mode = str(payload.get("mode") or "unknown")
                        payload["server_id"] = server.server_id
                        payload["request_id"] = request_id
                        payload["requested_model"] = selected_model
                        payload["backend"] = mode
                        payload["mode"] = mode
                        payload["response_time_ms"] = round(
                            (time.monotonic() - started) * 1000, 2
                        )
                        payload["cache_status"] = cache_status
                        payload["fallback_used"] = False
                        if should_cache:
                            await cache.set(cache_payload, payload)
                        requests_per_server.labels(
                            server_id=server.server_id,
                            model=actual_model,
                        ).inc()
                        gateway_requests.labels(result="success").inc()
                        gateway_latency.observe(time.monotonic() - started)
                        logger.info(
                            "inference_request_completed",
                            extra={
                                "structured_fields": {
                                    "request_id": request_id,
                                    "client_name": request.client_name,
                                    "model": actual_model,
                                    "server_id": server.server_id,
                                    "backend": mode,
                                    "cache_status": cache_status,
                                }
                            },
                        )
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


def _validated_output(
    response: object,
    request_id: str,
    model: str | None,
) -> str:
    try:
        return validate_output(response)
    except GuardrailViolation as error:
        gateway_requests.labels(result="failed").inc()
        raise HTTPException(
            status_code=502,
            detail={
                "code": error.code,
                "message": str(error),
                "model": model,
                "request_id": request_id,
            },
        ) from error
