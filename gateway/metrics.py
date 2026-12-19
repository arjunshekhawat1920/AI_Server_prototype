import subprocess

import psutil
from fastapi import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


registry = CollectorRegistry()
gateway_requests = Counter(
    "ai_gateway_requests_total",
    "Total gateway requests",
    ["result"],
    registry=registry,
)
requests_per_server = Counter(
    "ai_gateway_requests_per_server_total",
    "Requests sent to inference servers",
    ["server_id", "model"],
    registry=registry,
)
requests_per_model = Counter(
    "ai_gateway_requests_per_model_total",
    "Gateway requests per requested model",
    ["model"],
    registry=registry,
)
inference_latency = Histogram(
    "ai_gateway_inference_latency_seconds",
    "Inference server latency",
    ["server_id"],
    registry=registry,
)
gateway_latency = Histogram(
    "ai_gateway_response_time_seconds",
    "Complete gateway response time",
    registry=registry,
)
active_requests = Gauge(
    "ai_gateway_active_requests",
    "Active gateway requests",
    registry=registry,
)
server_health = Gauge(
    "ai_gateway_server_health",
    "Inference server health",
    ["server_id"],
    registry=registry,
)
backend_health = Gauge(
    "ai_gateway_backend_health",
    "Configured model backend health",
    ["backend", "model_id"],
    registry=registry,
)
failovers = Counter(
    "ai_gateway_failover_events_total",
    "Failover attempts",
    ["from_server"],
    registry=registry,
)
cache_hits = Counter(
    "ai_gateway_cache_hits_total",
    "Response cache hits",
    registry=registry,
)
cache_misses = Counter(
    "ai_gateway_cache_misses_total",
    "Response cache misses",
    registry=registry,
)
cpu_usage = Gauge(
    "ai_gateway_cpu_usage_percent",
    "Host CPU usage",
    registry=registry,
)
ram_usage = Gauge(
    "ai_gateway_ram_usage_percent",
    "Host RAM usage",
    registry=registry,
)
ram_available = Gauge(
    "ai_gateway_ram_available_bytes",
    "Host RAM available",
    registry=registry,
)
gpu_utilization = Gauge(
    "ai_gateway_gpu_utilization_percent",
    "GPU utilization",
    ["gpu"],
    registry=registry,
)
gpu_memory_used = Gauge(
    "ai_gateway_gpu_memory_used_bytes",
    "GPU memory used",
    ["gpu"],
    registry=registry,
)


def update_system_metrics() -> None:
    cpu_usage.set(psutil.cpu_percent(interval=None))
    memory = psutil.virtual_memory()
    ram_usage.set(memory.percent)
    ram_available.set(memory.available)

    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout
        for line in output.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 3:
                continue
            name, utilization, memory_used = parts
            gpu_utilization.labels(gpu=name).set(float(utilization))
            gpu_memory_used.labels(gpu=name).set(float(memory_used) * 1024 * 1024)
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        pass


def metrics_response() -> Response:
    update_system_metrics()
    return Response(
        content=generate_latest(registry),
        media_type=CONTENT_TYPE_LATEST,
    )
