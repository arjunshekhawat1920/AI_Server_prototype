import os

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

SERVER_ID = os.getenv("SERVER_ID", "ai-server")
MODEL_MODE = os.getenv("MODEL_MODE", "simulated").lower()
DEFAULT_MODEL_NAME = (
    "simulated-backend" if MODEL_MODE == "simulated" else "qwen2.5:1.5b"
)
MODEL_NAME = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL_CONTEXT_LENGTH = int(os.getenv("MODEL_CONTEXT_LENGTH", "2048"))
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
INFERENCE_TIMEOUT_SECONDS = float(
    os.getenv("INFERENCE_TIMEOUT_SECONDS", "120")
)

if MODEL_MODE not in {"simulated", "ollama", "vllm"}:
    raise ValueError("MODEL_MODE must be 'simulated', 'ollama', or 'vllm'")

app = FastAPI(
    title=f"Inference Server: {SERVER_ID}",
    description=f"Independent inference endpoint ({MODEL_MODE} mode).",
    version="1.0.0",
)


class GenerateRequest(BaseModel):
    client_name: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=8000)
    max_tokens: int = Field(default=128, ge=1, le=2048)
    request_id: str = Field(min_length=1)
    model: str | None = Field(default=None, max_length=200)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("client_name", "prompt")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


async def backend_is_ready() -> bool:
    if MODEL_MODE == "simulated":
        return True

    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            if MODEL_MODE == "ollama":
                response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
                if response.status_code != 200:
                    return False
                installed_models = response.json().get("models", [])
                return any(
                    model.get("name") == MODEL_NAME
                    for model in installed_models
                    if isinstance(model, dict)
                )

            response = await client.get(f"{VLLM_BASE_URL}/health")
            return response.status_code == 200
    except (httpx.HTTPError, TypeError, ValueError):
        return False


@app.get("/health")
async def health() -> JSONResponse:
    """Liveness endpoint; does not require the backing runtime."""
    return JSONResponse(
        status_code=200,
        content={
            "status": "alive",
            "server_id": SERVER_ID,
            "mode": MODEL_MODE,
            "model": MODEL_NAME,
        },
    )


@app.get("/ready")
async def ready() -> JSONResponse:
    """Readiness endpoint; verifies the configured backend/model."""
    ready = await backend_is_ready()
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "unavailable",
            "server_id": SERVER_ID,
            "mode": MODEL_MODE,
            "model": MODEL_NAME,
        },
    )


@app.get("/v1/models")
async def models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "server_id": SERVER_ID,
                "mode": MODEL_MODE,
            }
        ],
    }


@app.post("/v1/generate")
async def generate(request: GenerateRequest) -> dict[str, str]:
    if MODEL_MODE == "simulated":
        generated_text = (
            f"[SIMULATED - no LLM inference] {SERVER_ID} received: {request.prompt}"
        )
    else:
        try:
            async with httpx.AsyncClient(
                timeout=INFERENCE_TIMEOUT_SECONDS
            ) as client:
                if MODEL_MODE == "ollama":
                    response = await client.post(
                        f"{OLLAMA_BASE_URL}/api/chat",
                        json={
                            "model": MODEL_NAME,
                            "messages": [
                                {"role": "user", "content": request.prompt}
                            ],
                            "stream": False,
                            "options": {
                                "num_ctx": MODEL_CONTEXT_LENGTH,
                                "num_predict": request.max_tokens,
                                "temperature": request.temperature,
                                "top_p": request.top_p,
                            },
                        },
                    )
                    response.raise_for_status()
                    generated_text = response.json()["message"]["content"]
                else:
                    response = await client.post(
                        f"{VLLM_BASE_URL}/v1/chat/completions",
                        json={
                            "model": MODEL_NAME,
                            "messages": [
                                {"role": "user", "content": request.prompt}
                            ],
                            "max_tokens": request.max_tokens,
                            "temperature": request.temperature,
                            "top_p": request.top_p,
                        },
                    )
                    response.raise_for_status()
                    generated_text = response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise HTTPException(
                status_code=502,
                detail=f"Inference backend request failed: {error}",
            ) from error

    return {
        "request_id": request.request_id,
        "client_name": request.client_name,
        "server_id": SERVER_ID,
        "model": MODEL_NAME,
        "mode": MODEL_MODE,
        "response": generated_text,
    }
