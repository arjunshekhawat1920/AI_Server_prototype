# Centralized AI Inference Prototype

A FastAPI gateway routes applications to independent inference servers. It
supports multiple server-specific models, health-aware load balancing,
failover, API authentication, rate limiting, Redis caching, and Prometheus
metrics. Ollama and llama.cpp integrations are configurable for Windows.

## Architecture

```mermaid
flowchart LR
    A[Application A] --> G[FastAPI Gateway]
    B[Application B] --> G
    C[Application C] --> G
    G --> L[LiteLLM model router]
    L --> O[Ollama]
    L --> LC[llama.cpp OpenAI-compatible API]
    L --> V[vLLM OpenAI-compatible API]
    G --> R[Legacy registry and load balancer]
    R --> S1[Inference Server 1]
    R --> S2[Inference Server 2]
    R --> S3[Optional simulated server]
    G --> D[(Optional Redis)]
    G --> P[/Prometheus metrics/]
```

## Implemented features

- Pydantic request validation and unique request IDs.
- Bounded input/output guardrails (structural checks, not semantic moderation).
- API key authentication and in-memory rate limiting.
- Round-robin, least-loaded, and weighted routing.
- Model-aware routing using server health/model metadata.
- Automatic health checks, readiness checks, failover, and recovery detection.
- Optional Redis response caching.
- Prometheus metrics and actual CPU, RAM, and optional NVIDIA GPU metrics.
- Ollama, llama.cpp, vLLM, and explicit simulated backends.
- In-process LiteLLM routing for explicitly selected model IDs.
- Dockerfiles and Docker Compose for gateway, inference apps, Redis,
  Prometheus, and Grafana.
- Swagger/OpenAPI documentation.

## Folder structure

```text
gateway/
  main.py             FastAPI gateway and request lifecycle
  models.py           Shared gateway request/response models
  config.py           Environment configuration
  guardrails.py       Bounded prompt and response validation
  load_balancer.py    Round-robin, least-loaded, and weighted strategies
  server_registry.py  Server state, health, models, and availability
  health_monitor.py   Background health checks
  structured_logging.py JSON request log formatter
  cache.py            Optional Redis cache
  metrics.py          Prometheus and host metrics
  security.py         API-key authentication and rate limiting
  litellm_router.py   LiteLLM model selection and completion adapter
inference_server/
  main.py             Independent Ollama/llama.cpp/vLLM/simulated backend
litellm_config.yaml   LiteLLM deployment aliases and provider settings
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

## Phase 3 model setup

The 0.5B Ollama model and llama.cpp GGUF file are optional and are not
downloaded automatically. The 1.5B Ollama model remains supported.

### Ollama Qwen2.5 0.5B

Pull this model only if you want to use the `ollama-qwen` LiteLLM route:

```powershell
ollama pull qwen2.5:0.5b
```

For the legacy inference-server route, set `MODEL_NAME` to
`qwen2.5:0.5b` instead of `qwen2.5:1.5b`. The server readiness check verifies
that the configured tag exists in Ollama before reporting ready.

### llama.cpp with SmolLM2 360M

Use the Q4_K_M GGUF quantization of SmolLM2 360M Instruct (about 271 MB).
The model is hosted at
[`bartowski/SmolLM2-360M-Instruct-GGUF`](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF);
the exact Q4_K_M filename and immutable repository revision below were
verified. The file is 270,590,880 bytes with SHA-256
`2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2`.
Install a Windows llama.cpp release that includes `llama-server.exe` if the
Ollama-bundled server shown below is not available. See the
[llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and
[server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md):

```powershell
$env:LLAMACPP_MODEL_PATH = Join-Path $env:USERPROFILE "models\SmolLM2-360M-Instruct-Q4_K_M.gguf"
New-Item -ItemType Directory -Force (Split-Path $env:LLAMACPP_MODEL_PATH) | Out-Null
$downloadUrl = "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_K_M.gguf"
if (-not (Test-Path $env:LLAMACPP_MODEL_PATH)) {
  Invoke-WebRequest -Uri $downloadUrl -OutFile $env:LLAMACPP_MODEL_PATH
}
$expectedSha256 = "2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2"
$actualSha256 = (Get-FileHash -LiteralPath $env:LLAMACPP_MODEL_PATH -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualSha256 -ne $expectedSha256) {
  throw "SmolLM2 GGUF failed SHA-256 verification."
}
```

On this Windows installation, Ollama bundles a `llama-server.exe` at the
following path. Its version, CLI options, and inference with this GGUF were
verified. The fallback resolves a separately installed `llama-server.exe`
from `PATH`:

```powershell
$llamaServer = Join-Path $env:LOCALAPPDATA "Programs\Ollama\lib\ollama\llama-server.exe"
if (-not (Test-Path $llamaServer)) {
  $llamaServer = (Get-Command llama-server.exe -ErrorAction Stop).Source
}
```

Start the server in its own PowerShell window. The verified setup uses CPU
inference to avoid competing for the laptop GPU. `--alias` makes its
`/v1/models` ID match the configured model name used by readiness checks:

```powershell
$env:LLAMACPP_MODEL_NAME = "SmolLM2-360M-Instruct"
$env:LLAMACPP_BASE_URL = "http://127.0.0.1:8080"
& $llamaServer `
  --model $env:LLAMACPP_MODEL_PATH `
  --alias $env:LLAMACPP_MODEL_NAME `
  --host 0.0.0.0 `
  --port 8080 `
  --ctx-size 2048 `
  --n-gpu-layers 0 `
  --threads 4 `
  --timeout 120
```

The Docker gateway reaches the host at `host.docker.internal:8080`, so the
verified Docker setup binds llama-server to `0.0.0.0`. This listens on all host
interfaces: keep the host firewall enabled and do not add a broad inbound rule.
For a gateway running directly on Windows, bind to `127.0.0.1` instead.

The gateway's LiteLLM route `llamacpp-smollm` calls the OpenAI-compatible API
at `LLAMACPP_API_BASE`. To use the legacy FastAPI inference-server bridge
instead, run a separate server process:

```powershell
$env:SERVER_ID = "ai-server-llamacpp"
$env:MODEL_MODE = "llamacpp"
$env:MODEL_NAME = $env:LLAMACPP_MODEL_NAME
$env:LLAMACPP_BASE_URL = "http://127.0.0.1:8080"
.\venv\Scripts\python.exe -m uvicorn inference_server.main:app --host 127.0.0.1 --port 8003
```

Do not load all model backends at once on the 4 GB GPU. Ollama has both
`qwen2.5:0.5b` and `qwen2.5:1.5b` installed; both have completed real inference
through the Docker gateway. The verified SmolLM2 GGUF is at
`$env:USERPROFILE\models\SmolLM2-360M-Instruct-Q4_K_M.gguf`. Its size and
SHA-256 match the pinned Hugging Face artifact above.

`llama-server.exe` is bundled inside Ollama (version `1.2.0-dev`, commit
`3ea58b123`) and is not on `PATH`. It was started CPU-only on port 8080 with
the alias `SmolLM2-360M-Instruct`. Direct `/v1/chat/completions` inference and
the Docker gateway route both returned real responses from that model. The
gateway response identified `model=SmolLM2-360M-Instruct`,
`backend=llama.cpp`, and `fallback_used=false`. A real gateway request with a
temporary 1 ms LiteLLM timeout returned HTTP 502; stopping llama-server also
produced HTTP 502 while the gateway remained ready through Ollama. The normal
120 second gateway timeout was restored and llama-server restarted afterward.

## Phase 4 vLLM setup

vLLM does not support native Windows. The current WSL2 installation lists only
stopped `docker-desktop` and `podman-machine-default` distributions; there is
no user Linux distribution available to test, and GPU access inside WSL is
unverified. The Windows host sees an RTX 3050 Laptop GPU with 4 GB VRAM, but
that does not establish that vLLM will run successfully in WSL. vLLM is not
installed here. Use a supported Linux NVIDIA GPU host unless you separately
verify WSL2 GPU passthrough and memory capacity.

The [official vLLM GPU installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)
lists Linux as the operating system and NVIDIA compute capability 7.5+ as the
CUDA GPU requirement. Follow that guide for the host's driver/CUDA combination
and install vLLM in a fresh Linux virtual environment:

```bash
python3 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install --upgrade pip
python -m pip install vllm
```

Set a private API key in the server environment, then launch the configured
model. Keep the port private or behind an authenticated reverse proxy; the
vLLM API key does not protect every server endpoint.

```bash
export VLLM_MODEL_NAME="Qwen/Qwen2.5-0.5B-Instruct"
export VLLM_API_KEY="<set-a-private-secret>"
vllm serve "$VLLM_MODEL_NAME" \
  --served-model-name "$VLLM_MODEL_NAME" \
  --host 0.0.0.0 \
  --port 8000 \
  --api-key "$VLLM_API_KEY"
```

On the Windows gateway machine, point LiteLLM at that Linux host. The `/v1`
base URL, model name, API key, and timeout are configurable:

```powershell
$env:VLLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
$env:VLLM_API_BASE = "http://<linux-host>:8000/v1"
$env:VLLM_BASE_URL = "http://<linux-host>:8000"
$env:VLLM_API_KEY = "<same-private-secret>"
$env:VLLM_TIMEOUT_SECONDS = "120"
```

Start the gateway and send `model: "vllm-qwen"` to `POST /v1/generate`. The
legacy inference-server bridge also supports `MODEL_MODE=vllm`; its `/ready`
check verifies the configured model ID in vLLM's `/v1/models` response before
reporting ready. No local or remote vLLM inference has been run or claimed.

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
  "model": "ollama-qwen",
  "temperature": 0.7,
  "top_p": 1.0,
  "cache_response": false
}
```

For backwards compatibility, omitting `model` uses the existing healthy-server
load balancer unless `DEFAULT_MODEL_ID` is set. Existing server model IDs such
as `qwen2.5:1.5b` continue to use that path. The model IDs below are routed by
LiteLLM directly to the configured provider:

| Model ID | Provider/runtime | Configured model |
|---|---|---|
| `ollama-qwen` | Ollama | `OLLAMA_QWEN_MODEL` |
| `ollama-qwen-1.5b` | Ollama | `OLLAMA_LEGACY_MODEL` |
| `llamacpp-smollm` | llama.cpp | `LLAMACPP_MODEL_NAME` |
| `vllm-qwen` | vLLM | `VLLM_MODEL_NAME` |

Use the model ID in `model` to select a LiteLLM route. If a LiteLLM route fails,
the gateway returns HTTP 502 unless a fallback is explicitly configured. A
fallback response identifies the actual model in `model`, the original choice
in `requested_model`, and sets `fallback_used` to `true`.

LiteLLM runs inside the gateway process; it does not start Ollama,
llama-server, or vLLM. The aliases and provider endpoints are in
[`litellm_config.yaml`](./litellm_config.yaml). The existing Qwen2.5 1.5B
Ollama model was verified with real inference through both the host gateway
and the Docker gateway. The Qwen2.5 0.5B alias was also verified with real
inference through the Docker gateway. SmolLM2 360M was verified directly
through llama.cpp and through the Docker gateway. vLLM has not been verified
with real model inference here.

Example request from PowerShell:

```powershell
$body = @{
  client_name = "my-app"
  prompt = "Explain inference in one sentence."
  max_tokens = 64
  model = "ollama-qwen-1.5b"
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/generate" `
  -Method Post -ContentType "application/json" -Body $body
```

To select Ollama's Qwen 0.5B model by default instead of using the legacy
server load balancer:

```powershell
$env:DEFAULT_MODEL_ID="ollama-qwen"
```

Fallbacks are disabled by default. To allow Qwen 0.5B to fall back to the
existing Qwen 1.5B model, explicitly configure:

```powershell
$env:LITELLM_FALLBACKS="ollama-qwen=ollama-qwen-1.5b"
```

For example, send `model: "ollama-qwen"` in the generation request. The
Responses keep the existing response fields and include `backend`,
`requested_model`, `response_time_ms`, and `cache_status`. The request ID in
the response matches the `X-Request-ID` header. LiteLLM responses also report
`fallback_used`.

Example success response:

```json
{
  "request_id": "generated-uuid",
  "client_name": "Application A",
  "server_id": "litellm-ollama",
  "model": "qwen2.5:1.5b",
  "requested_model": "ollama-qwen-1.5b",
  "mode": "Ollama",
  "backend": "Ollama",
  "response": "Generated text",
  "response_time_ms": 850.4,
  "cache_status": "disabled",
  "fallback_used": false
}
```

### Operations

- `GET /health` gateway liveness.
- `GET /ready` gateway readiness when at least one legacy server or configured
  LiteLLM model backend is healthy.
- `GET /servers` server health and model metadata.
- `GET /backends` authenticated status for inference servers and configured
  LiteLLM provider/model aliases.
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

## Guardrails

The gateway applies the same checks to LiteLLM responses, legacy inference
servers, and cached responses:

- Prompts must contain non-whitespace text and be at most **8,000 characters**.
- Backend responses must contain non-whitespace text and be at most **32,768
  characters**. Invalid upstream output is rejected with HTTP 502; rejected
  input returns HTTP 422.

These are deterministic size/emptiness checks only. They do not classify
harmful content or verify factuality. A small prompt-injection heuristic logs
some instruction-override and system-prompt-extraction patterns without
logging prompt text or blocking the request. It is advisory, incomplete, and
not a security boundary. Use dedicated moderation and policy controls for
stronger protections; do not rely on keyword matching as a substitute.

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

Caching is disabled by default and requires both the global setting and
per-request opt-in (`cache_response: true`). This avoids storing private or
time-sensitive prompts by default:

```text
CACHE_ENABLED=true
CACHE_TTL_SECONDS=300
REDIS_URL=redis://127.0.0.1:6379/0
```

The request field `cache_response` defaults to `false`. Responses from an
explicitly configured model fallback are not cached. `cache_status` is one of
`disabled`, `bypassed`, `miss`, or `hit`.
Cache keys include model, prompt, generation settings, client name, and a
cache scope. Authenticated requests are isolated by API key; when API-key
authentication is disabled, the scope falls back to `client_name`, which is
caller-supplied and is not an authentication boundary. Redis read/write
outages are logged and fail open to inference; cache hits and misses are
exported through Prometheus.

## Monitoring

`GET /metrics` exports request counts, server/model counts, latency,
active requests, failovers, cache hits/misses, inference-server and provider
backend health, CPU and RAM usage, and NVIDIA GPU values when `nvidia-smi` is
available. Gateway request logs are JSON records with request ID, method,
path, status, and latency; prompts and API keys are not logged.
GPU data is not fabricated: no values are reported when NVIDIA tools are
unavailable.

Prometheus: <http://127.0.0.1:9090>
Grafana: <http://127.0.0.1:3000>

## Docker

Docker is optional. The base stack does not start inference-server adapters.
On Windows, the local Ollama service and its persistent model store remain
outside Docker and are addressed through `host.docker.internal`. Start only
the adapter you need:

```powershell
# Full stack, attached to this terminal:
docker compose up --build
```

To run only the gateway, Redis, and Prometheus in the background with response
caching enabled:

```powershell
$env:CACHE_ENABLED = "true"
docker compose up --build -d gateway redis prometheus
```

To add the legacy adapter for the host's Ollama service:

```powershell
docker compose --profile ollama up --build
```

Set `API_KEYS` before startup if authentication is required:

```powershell
$env:API_KEYS="dev-key-a"
docker compose up --build
```

The `ollama` profile starts the legacy adapter for the existing Qwen 1.5B
model. The `phi` profile is a separate optional adapter; avoid running it
alongside another model on a 4 GB GPU. To use the second adapter, select it
explicitly in the gateway registry:

```powershell
$env:COMPOSE_AI_SERVERS="ai-server-2=http://inference-2:8001"
$env:COMPOSE_SERVER_MODELS="ai-server-2=phi3.5:latest"
docker compose --profile phi up --build
```

Set `API_KEYS` before startup to require gateway authentication. Redis data is
persisted in the named `redis-data` volume. The llama.cpp and vLLM routes
remain optional external services configured through their endpoint variables;
Docker does not download model weights or start them implicitly. Start the
gateway alone with LiteLLM routes when an Ollama, llama.cpp, or vLLM endpoint
is available.

Docker Desktop, the gateway, Redis, and Prometheus were started and checked in
this environment. The gateway completed real Qwen2.5 1.5B and 0.5B inference
through Ollama, plus real SmolLM2 360M inference through llama.cpp. Redis
returned a cache miss followed by a hit, its cached key had the configured
TTL, the cached response and an AOF test key survived a Redis restart, and
inference succeeded while Redis was stopped. Prometheus was ready and its
gateway scrape target was up. The optional `ollama` and `phi` profiles were
checked for service selection but not started; Grafana was not started.

## Testing

Run the integration suite:

```powershell
.\venv\Scripts\python.exe -m unittest -v
```

The automated tests use mock/simulated services and do not download or run
model weights. Real runtime verification is listed above and is not inferred
from these tests.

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
| `MODEL_MODE` | `simulated` | `ollama`, `llamacpp`, `vllm`, or `simulated` |
| `MODEL_NAME` | mode-dependent | Configured model identifier |
| `OLLAMA_BASE_URL` | local Ollama | Ollama API |
| `VLLM_BASE_URL` | local vLLM | vLLM API |
| `MODEL_CONTEXT_LENGTH` | `2048` | Ollama context length |
| `INFERENCE_TIMEOUT_SECONDS` | `120` | Backend generation timeout |
| `VLLM_TIMEOUT_SECONDS` | `120` | vLLM request timeout |
| `DEFAULT_MODEL_ID` | empty | Optional LiteLLM model used when `model` is omitted |
| `LITELLM_TIMEOUT_SECONDS` | `120` | LiteLLM request timeout |
| `LITELLM_NUM_RETRIES` | `1` | LiteLLM retries before reporting a failure |
| `LITELLM_FALLBACKS` | empty | Optional `source=target` model fallback pairs |
| `OLLAMA_QWEN_MODEL` | `qwen2.5:0.5b` | Ollama model behind `ollama-qwen` |
| `OLLAMA_LEGACY_MODEL` | `qwen2.5:1.5b` | Existing Ollama model alias |
| `LLAMACPP_MODEL_NAME` | `SmolLM2-360M-Instruct` | Model ID served by llama-server |
| `LLAMACPP_MODEL_PATH` | empty | Local GGUF path used when starting llama-server |
| `LLAMACPP_BASE_URL` | `http://127.0.0.1:8080` | llama-server root URL for the inference bridge |
| `LLAMACPP_API_BASE` | `http://127.0.0.1:8080/v1` | llama-server OpenAI-compatible API |
| `LLAMACPP_API_KEY` | `not-needed` | Key forwarded to llama-server if configured |
| `VLLM_MODEL_NAME` | `Qwen/Qwen2.5-0.5B-Instruct` | Model ID served by vLLM |
| `VLLM_BASE_URL` | `http://127.0.0.1:8000` | vLLM root URL for inference-server mode |
| `VLLM_API_BASE` | `http://127.0.0.1:8000/v1` | vLLM OpenAI-compatible API |
| `VLLM_API_KEY` | `not-needed` | vLLM API key, if required by the endpoint |

## Known limitations

- In-memory rate limits reset when the gateway restarts and are not shared
  across gateway replicas.
- API keys are not designed for public exposure without HTTPS.
- Redis is optional and caching stores exact request combinations.
- The 4 GB laptop GPU cannot safely host both real models concurrently.
- vLLM is not a Windows-native deployment target for this prototype.
- No remote Linux/NVIDIA vLLM endpoint was configured during verification.
- The llama.cpp runtime used here is Ollama's bundled `1.2.0-dev` build, not a
  separately installed upstream release.
- Production deployment should add TLS, secret management, durable audit
  logs, queue-based overload control, and centralized tracing.
