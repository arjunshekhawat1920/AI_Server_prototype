# Centralized AI Inference Prototype

A FastAPI gateway routes applications to independent inference servers. It
supports multiple server-specific models, health-aware load balancing,
failover, API authentication, rate limiting, Redis caching, and Prometheus
metrics. Ollama integration remains supported on Windows.

## Architecture

```mermaid
flowchart LR
    A[Application A] --> G[FastAPI Gateway]
    B[Application B] --> G
    C[Application C] --> G
    G --> R[Registry and load balancer]
    R --> S1[Inference Server 1<br/>Qwen 2.5 1.5B / Ollama]
    R --> S2[Inference Server 2<br/>Phi-3.5 Mini / Ollama]
    R --> S3[Optional simulated server]
    G --> D[(Optional Redis)]
    G --> P[/Prometheus metrics/]
```

## Implemented features

- Pydantic request validation and unique request IDs.
- API key authentication and in-memory rate limiting.
- Round-robin, least-loaded, and weighted routing.
- Model-aware routing using server health/model metadata.
- Automatic health checks, readiness checks, failover, and recovery detection.
- Optional Redis response caching.
- Prometheus metrics and actual CPU, RAM, and optional NVIDIA GPU metrics.
- Ollama, vLLM, and explicit simulated backends.
- Dockerfiles and Docker Compose for gateway, inference apps, Redis,
  Prometheus, and Grafana.
- Swagger/OpenAPI documentation.

## Folder structure

```text
gateway/
  main.py             FastAPI gateway and request lifecycle
  models.py           Shared gateway request/response models
  config.py           Environment configuration
  load_balancer.py    Round-robin, least-loaded, and weighted strategies
  server_registry.py  Server state, health, models, and availability
  health_monitor.py   Background health checks
  cache.py            Optional Redis cache
  metrics.py          Prometheus and host metrics
  security.py         API-key authentication and rate limiting
inference_server/
  main.py             Independent Ollama/vLLM/simulated backend
monitoring/
  Prometheus and Grafana configuration
tests/
  test_integration.py
Dockerfile.gateway
Dockerfile.inference
docker-compose.yml
```

## Hardware constraints

This development machine has an RTX 3050 Laptop GPU with 4 GB VRAM and 16 GB
RAM. Qwen 2.5 1.5B is practical; Phi-3.5 Mini is larger and should not be
started alongside Qwen on this GPU. Ollama is a runtime, while Qwen and
Phi-3.5 are separate model weights.

The project does **not** download or automatically load models. The operator
must pull and start models in the capacity that the hardware supports.
Use Server 1 with Qwen, Server 2 with Phi, or use Server 2 as a simulated
backend during limited-memory development.

## Windows installation

Requirements: Python 3.11+ and Ollama for Windows.

```powershell
winget install --id Ollama.Ollama --exact
.\venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b
```

Check the server list and VRAM before attempting Phi:

```powershell
nvidia-smi
ollama list
```

Optional Phi installation:

```powershell
ollama pull phi3.5:latest
```

Do not run both real model copies simultaneously on the 4 GB GPU. Configure
only one model as active unless sufficient offloading capacity is available.

## Run locally

Server 1 — Qwen:

```powershell
$env:SERVER_ID="ai-server-1"
$env:MODEL_MODE="ollama"
$env:MODEL_NAME="qwen2.5:1.5b"
$env:OLLAMA_BASE_URL="http://127.0.0.1:11434"
$env:MODEL_CONTEXT_LENGTH="2048"
.\venv\Scripts\python.exe -m uvicorn inference_server.main:app --host 127.0.0.1 --port 8001
```

Server 2 — simulated for development:

```powershell
$env:SERVER_ID="ai-server-2"
$env:MODEL_MODE="simulated"
$env:MODEL_NAME="simulated-backend"
.\venv\Scripts\python.exe -m uvicorn inference_server.main:app --host 127.0.0.1 --port 8002
```

Server 2 — Phi instead of simulation:

```powershell
$env:SERVER_ID="ai-server-2"
$env:MODEL_MODE="ollama"
$env:MODEL_NAME="phi3.5:latest"
$env:OLLAMA_BASE_URL="http://127.0.0.1:11434"
$env:MODEL_CONTEXT_LENGTH="2048"
.\venv\Scripts\python.exe -m uvicorn inference_server.main:app --host 127.0.0.1 --port 8002
```

Gateway:

```powershell
$env:AI_SERVERS="ai-server-1=http://127.0.0.1:8001,ai-server-2=http://127.0.0.1:8002"
$env:SERVER_MODELS="ai-server-1=qwen2.5:1.5b,ai-server-2=phi3.5:latest"
$env:ROUTING_STRATEGY="round_robin"
.\venv\Scripts\python.exe -m uvicorn gateway.main:app --host 127.0.0.1 --port 8000
```

Open Swagger at <http://127.0.0.1:8000/docs>.

## API

### Generate

`POST /v1/generate`

```json
{
  "client_name": "Application A",
  "prompt": "Explain inference batching.",
  "max_tokens": 128,
  "model": "qwen2.5:1.5b",
  "temperature": 0.7,
  "top_p": 1.0
}
```

`model` is optional. When omitted, the gateway selects a compatible healthy
server using its configured strategy. When specified, only a server advertising
that model can be selected. A no-compatible-model response is HTTP 404.

Example success response:

```json
{
  "request_id": "generated-uuid",
  "client_name": "Application A",
  "server_id": "ai-server-1",
  "model": "qwen2.5:1.5b",
  "mode": "ollama",
  "response": "Generated text"
}
```

### Operations

- `GET /health` gateway liveness.
- `GET /ready` gateway readiness and healthy server list.
- `GET /servers` server health and model metadata.
- `GET /metrics` Prometheus metrics.
- `GET /inference-server/ready` is not gateway-prefixed; use server `/ready`.

## Authentication and rate limiting

Authentication is disabled when `API_KEYS` is empty for backward-compatible
local use. Set it to a comma-separated value to require `X-API-Key`:

```powershell
$env:API_KEYS="dev-key-a,dev-key-b"
```

Rate limiting is keyed by API key or client IP:

```text
RATE_LIMIT_REQUESTS=60
RATE_LIMIT_WINDOW_SECONDS=60
```

Set `RATE_LIMIT_REQUESTS=0` to disable it.

## Load balancing

- `round_robin`: rotates compatible healthy servers.
- `least_loaded`: chooses the server with fewer active requests and lower
  recent average latency.
- `weighted`: uses `SERVER_WEIGHTS`, for example
  `ai-server-1=3,ai-server-2=1`.

Server selection is thread-safe and always excludes unhealthy servers.
Model-aware filtering occurs before strategy selection.

## Health and failover

The gateway periodically checks each server's `/ready` endpoint. `/health` is
kept as a liveness endpoint and remains a fallback for compatible legacy
servers. Failed upstream attempts are retried only across the bounded
compatible server list. Retry count never exceeds the healthy server count.

## Redis caching

Caching is disabled by default:

```text
CACHE_ENABLED=true
CACHE_TTL_SECONDS=300
REDIS_URL=redis://127.0.0.1:6379/0
```

Cache keys include model, prompt, max tokens, temperature, top-p, and client
name. Redis failures are handled gracefully and fall back to inference.
Cache hits and misses are exported through Prometheus.

## Monitoring

`GET /metrics` exports request counts, server/model counts, latency,
active requests, failovers, cache hits/misses, server health, CPU and RAM
usage, and NVIDIA GPU values when `nvidia-smi` is available.
GPU data is not fabricated: no values are reported when NVIDIA tools are
unavailable.

Prometheus: <http://127.0.0.1:9090>
Grafana: <http://127.0.0.1:3000>

## Docker

Docker is optional. On Windows, the local Ollama service remains outside
Docker and is addressed through `host.docker.internal`.

```powershell
docker compose up --build
```

Set API keys before starting:

```powershell
$env:API_KEYS="dev-key-a"
docker compose up --build
```

The compose stack contains gateway, two inference app containers, Redis,
Prometheus, and Grafana. Docker app containers do not automatically download
Ollama models. Pull models locally and ensure the host Ollama service exposes
it to the containers.

## Testing

Run the integration suite:

```powershell
.\venv\Scripts\python.exe -m unittest -v
```

Tests use mock/simulated services and do not download or run model weights.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `AI_SERVERS` | two localhost servers | `id=url` server registry |
| `SERVER_MODELS` | empty | Server-to-model mapping |
| `SERVER_WEIGHTS` | 1 each | Weighted routing weights |
| `ROUTING_STRATEGY` | `round_robin` | Routing algorithm |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Inference forwarding timeout |
| `HEALTH_TIMEOUT_SECONDS` | `1` | Health-check timeout |
| `HEALTH_CHECK_INTERVAL_SECONDS` | `5` | Background health interval |
| `API_KEYS` | empty | Enabled only when set |
| `RATE_LIMIT_REQUESTS` | `60` | Requests per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate-limit window |
| `CACHE_ENABLED` | `false` | Redis caching toggle |
| `CACHE_TTL_SECONDS` | `300` | Cache lifetime |
| `REDIS_URL` | local Redis | Redis connection |
| `MAX_REQUEST_BYTES` | `65536` | Maximum body size |
| `MODEL_MODE` | `simulated` | `ollama`, `vllm`, or `simulated` |
| `MODEL_NAME` | mode-dependent | Configured model identifier |
| `OLLAMA_BASE_URL` | local Ollama | Ollama API |
| `VLLM_BASE_URL` | local vLLM | vLLM API |
| `MODEL_CONTEXT_LENGTH` | `2048` | Ollama context length |
| `INFERENCE_TIMEOUT_SECONDS` | `120` | Backend generation timeout |

## Known limitations

- In-memory rate limits reset when the gateway restarts and are not shared
  across gateway replicas.
- API keys are not designed for public exposure without HTTPS.
- Redis is optional and caching stores exact request combinations.
- The 4 GB laptop GPU cannot safely host both real models concurrently.
- vLLM is not a Windows-native deployment target for this prototype.
- Production deployment should add TLS, secret management, durable audit
  logs, queue-based overload control, and centralized tracing.
