# Centralized AI Inference Prototype

A FastAPI gateway accepts requests from multiple applications and distributes
them across two independent inference-server processes. On this Windows laptop,
server 1 can call a real Qwen2.5 1.5B model served by Ollama; server 2 stays
simulated to keep resource use bounded. Simulated responses are explicitly
labelled and never reported as model inference.

## Architecture

```mermaid
flowchart TD
    A[Application A] --> G[FastAPI Gateway]
    B[Application B] --> G
    G --> R[Health-aware round-robin router]
    R --> S1[Inference Server 1<br/>independent process]
    R --> S2[Inference Server 2<br/>independent process]
    S1 --> M1[Ollama / vLLM / simulator]
    S2 --> M2[Ollama / vLLM / simulator]
```

Both server processes expose the same API and have independent identities.
This laptop runs one Ollama-backed model and one simulator; a replicated
deployment should configure the same model independently on both real backends.

## Technology and files

- Python 3.14, FastAPI, Uvicorn, Pydantic, and HTTPX.
- [gateway/main.py](gateway/main.py): validated gateway API, request IDs,
  backend health checks, forwarding, and failover.
- [gateway/load_balancer.py](gateway/load_balancer.py): concurrency-safe
  round-robin selection from the currently healthy servers.
- [gateway/config.py](gateway/config.py): environment-based server URLs and
  timeouts.
- [inference_server/main.py](inference_server/main.py): one reusable
  inference-server app. Run it twice with different `SERVER_ID` values and
  ports. `MODEL_MODE=ollama` calls a local Ollama model, `MODEL_MODE=vllm`
  calls a vLLM OpenAI-compatible endpoint, and `MODEL_MODE=simulated` returns
  an explicitly labelled demonstration response.
- [tests/test_integration.py](tests/test_integration.py): starts real local
  service processes and checks distribution, request IDs, and failure cases.
- [.env.example](.env.example): example settings; copy values into each
  terminal's environment (the sample is not auto-loaded).

## Concepts

1. **LLM:** a large language model predicts and generates text from input
   tokens.
2. **Inference engine:** software that loads model weights and runs the
   computation needed to generate output. vLLM is an inference engine and
   serving runtime, not a model.
3. **vLLM:** serves a model behind an API and manages generation scheduling and
   GPU memory for concurrent requests.
4. **Continuous batching:** vLLM can add new requests to a running batch as
   other requests finish, improving accelerator utilization and throughput.
5. **PagedAttention:** vLLM's attention mechanism manages key/value cache
   blocks in pages rather than requiring one contiguous allocation per
   request, helping reduce memory waste.
6. **KV Cache:** stores attention keys and values from previous tokens so
   generation does not recompute the full prompt at every step.
7. **Per-request state:** each generation needs its own prompt/context,
   sampling parameters, and KV-cache state. The inference runtime keeps these
   separate even while it batches work.
8. **Replicas:** each inference server has its own process and model copy.
   Replicas can increase aggregate request capacity and allow service to
   continue when one replica is unavailable; they do not share a single
   model's memory.
9. **Load balancing:** the gateway probes configured servers and picks the next
   server from the healthy set in round-robin order.
10. **Failover:** unhealthy servers are excluded before routing. If a server
    fails after its health check, the gateway tries the other healthy server.
    No healthy server yields HTTP 503; failed upstream attempts yield HTTP 502.

The simulator does not implement LLM generation, continuous batching,
PagedAttention, or a KV cache. Those are inference-engine responsibilities;
simulator responses are marked `SIMULATED`.

## Install

From PowerShell in the project folder:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Alternatively, create a fresh virtual environment with Python 3.11+ and use
`python -m pip install -r requirements.txt`.

## Run the three local services

Open three PowerShell terminals in this folder. Run one command per terminal.

This laptop reports an NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM (about 3.2 GB
free during inspection), 15.3 GB system RAM (about 4.5 GB free), and Windows
11. Native vLLM is not a suitable Windows inference runtime here. One small
quantized model is practical; two copies are not a safe memory target.

Install Ollama for Windows and pull the small quantized model:

```powershell
winget install --id Ollama.Ollama --exact
ollama pull qwen2.5:1.5b
ollama run qwen2.5:1.5b "Reply with one sentence confirming you are ready."
```

Ollama uses llama.cpp-based inference and supports this machine's Windows
environment. Qwen2.5 1.5B Instruct is a pretrained Apache-2.0 model. The
downloaded Ollama build is a 986 MB GGUF with Q4_K_M quantization. During a
real generation, Ollama reported the model running on the GPU and used about
2.0 GB of VRAM, leaving about 1.95 GB free. That is not enough headroom to
safely load a second copy, so only server 1 uses the real model. The Ollama app
normally starts its local service; if needed, start it separately with
`ollama serve`. If an existing VS Code terminal cannot find `ollama`, restart
VS Code or run the executable from
`$env:LOCALAPPDATA\Programs\Ollama\ollama.exe`.

**Terminal 1 — real model on inference server 1**

```powershell
$env:SERVER_ID = "ai-server-1"
$env:MODEL_MODE = "ollama"
$env:MODEL_NAME = "qwen2.5:1.5b"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:MODEL_CONTEXT_LENGTH = "2048"
.\venv\Scripts\python.exe -m uvicorn inference_server.main:app --host 127.0.0.1 --port 8001
```

**Terminal 2 — inference server 2**

```powershell
$env:SERVER_ID = "ai-server-2"
$env:MODEL_MODE = "simulated"
$env:MODEL_NAME = "simulated-backend"
.\venv\Scripts\python.exe -m uvicorn inference_server.main:app --host 127.0.0.1 --port 8002
```

**Terminal 3 — gateway**

```powershell
$env:AI_SERVERS = "ai-server-1=http://127.0.0.1:8001,ai-server-2=http://127.0.0.1:8002"
$env:REQUEST_TIMEOUT_SECONDS = "120"
.\venv\Scripts\python.exe -m uvicorn gateway.main:app --host 127.0.0.1 --port 8000
```

Open Swagger UI at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
Use `POST /v1/generate` with:

```json
{
  "client_name": "Application A",
  "prompt": "Explain what an inference server does.",
  "max_tokens": 128
}
```

Repeat with `client_name` set to `Application B`. With two healthy servers,
the first request reaches Qwen/Ollama and the next reaches the simulator.
Responses include the generated request ID, originating client name, serving
server ID, model, backend mode, and response. Real responses have mode
`ollama`; simulated responses have mode `simulated` and an explicit
`SIMULATED` marker. `GET /servers` checks the actual configured model is
installed before reporting the Ollama-backed server healthy;
`GET /health` checks the gateway itself. Input is validated (non-empty prompt
and client name, bounded prompt length and token count; whitespace-only names
or prompts are rejected).

Example generated by the real model through the gateway:

```json
{
  "server_id": "ai-server-1",
  "model": "qwen2.5:1.5b",
  "mode": "ollama",
  "response": "A large language model processes and generates human-like text by understanding vast amounts of natural language data."
}
```

## Demonstrate balancing and failover

- Send successive requests from the Swagger UI: with both servers healthy the
  selected server alternates.
- Stop the server-1 terminal with Ctrl+C. `GET /servers` shows it unhealthy;
  new requests go to server 2.
- Stop server 2 as well. A generate request returns HTTP 503 with a useful
  message and its request ID.
- Restart either server to restore it to the healthy pool.

The gateway health-checks before each generate request, so recovery is
automatically detected. A failure between health check and generation triggers
an attempt to use another server that passed that check.

## Automated end-to-end tests

The test runner starts both independent inference processes and the gateway,
then stops them as needed to demonstrate routing and failures:

```powershell
.\venv\Scripts\python.exe -m unittest -v
```

## Real vLLM backend (Linux/NVIDIA host)

vLLM is designed for supported Linux/NVIDIA environments; Windows-native
installation is not the intended path, so the local Windows model uses Ollama
(llama.cpp) instead. For two actual model replicas, use two Linux/NVIDIA hosts
or one GPU host with enough VRAM for both model copies and KV caches. Check the
vLLM installation guide and model-specific memory requirements for the
selected GPU and model.

On each Linux inference host, install a compatible vLLM build and start one
OpenAI-compatible server, for example:

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 0.0.0.0 --port 8000
```

The example model is intentionally small, but still verify its VRAM needs and
vLLM/CUDA compatibility before downloading or serving it. On each host, run
this project's inference app with `MODEL_MODE=vllm`, `MODEL_NAME` set to the
served model name, a unique `SERVER_ID`, and `VLLM_BASE_URL` pointing to that
host's local vLLM endpoint. Configure the gateway's `AI_SERVERS` with the two
inference-app URLs. This creates two independent model-serving processes; do
not point both replicas at one vLLM process if demonstrating model replication.

Alternatively, to add a second real Ollama replica, install Ollama and pull
`qwen2.5:1.5b` on the second GPU machine. Copy this project there, then start
its inference API on port 8002 (Ollama can remain bound to localhost):

```bash
export SERVER_ID=ai-server-2
export MODEL_MODE=ollama
export MODEL_NAME=qwen2.5:1.5b
export OLLAMA_BASE_URL=http://127.0.0.1:11434
python -m uvicorn inference_server.main:app --host 0.0.0.0 --port 8002
```

For two machines, expose each inference-app port to the gateway host only over
a trusted network/VPN (and add TLS/authentication before any wider exposure).
Set `AI_SERVERS` to the two reachable host URLs, for example
`ai-server-1=http://10.0.0.11:8001,ai-server-2=http://10.0.0.12:8001`.

For production, add authentication, TLS, durable request/metrics logging,
capacity-aware routing, graceful shutdown, and more robust health/readiness
checks. This prototype is intentionally local and unauthenticated.

## Short supervisor explanation

“This prototype centralizes AI requests behind a FastAPI gateway. Two separate
inference-server processes expose the same API, and a health-aware round-robin
router alternates requests between healthy servers. On this Windows laptop,
one server performs real inference using Qwen2.5 1.5B through Ollama; the
second returns an explicitly labelled simulated response because the laptop's
4 GB GPU and available memory are reserved for a single real model instance.
Every request gets a unique ID, and the gateway fails over to the remaining
healthy server. The same API can connect to separate vLLM replicas on
appropriately sized Linux/GPU hosts.”
