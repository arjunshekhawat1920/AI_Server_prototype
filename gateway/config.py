import os
from dataclasses import dataclass


DEFAULT_AI_SERVERS = (
    "ai-server-1=http://127.0.0.1:8001,"
    "ai-server-2=http://127.0.0.1:8002"
)


def get_ai_servers() -> list[tuple[str, str]]:
    configured_servers = os.getenv("AI_SERVERS", DEFAULT_AI_SERVERS)
    servers: list[tuple[str, str]] = []

    for entry in configured_servers.split(","):
        server_id, separator, url = entry.strip().partition("=")
        if not separator or not server_id or not url:
            raise ValueError(
                "AI_SERVERS entries must use the format server-id=http://host:port"
            )
        servers.append((server_id, url.rstrip("/")))

    if not servers:
        raise ValueError("AI_SERVERS must contain at least one server")

    return servers


def get_request_timeout() -> float:
    return float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30"))


def get_health_timeout() -> float:
    return float(os.getenv("HEALTH_TIMEOUT_SECONDS", "1"))


@dataclass(frozen=True)
class ServerConfig:
    server_id: str
    base_url: str
    model: str | None = None
    weight: int = 1


def get_server_configs() -> list[ServerConfig]:
    models = {}
    for entry in os.getenv("SERVER_MODELS", "").split(","):
        server_id, separator, model = entry.strip().partition("=")
        if separator and server_id and model:
            models[server_id] = model

    weights = {}
    for entry in os.getenv("SERVER_WEIGHTS", "").split(","):
        server_id, separator, weight = entry.strip().partition("=")
        if separator and server_id:
            try:
                weights[server_id] = max(1, int(weight))
            except ValueError:
                raise ValueError("SERVER_WEIGHTS values must be positive integers")

    return [
        ServerConfig(
            server_id=server_id,
            base_url=url,
            model=models.get(server_id),
            weight=weights.get(server_id, 1),
        )
        for server_id, url in get_ai_servers()
    ]


def get_routing_strategy() -> str:
    strategy = os.getenv("ROUTING_STRATEGY", "round_robin").lower()
    if strategy not in {"round_robin", "least_loaded", "weighted"}:
        raise ValueError(
            "ROUTING_STRATEGY must be round_robin, least_loaded, or weighted"
        )
    return strategy


def get_api_keys() -> set[str]:
    return {
        key.strip()
        for key in os.getenv("API_KEYS", "").split(",")
        if key.strip()
    }


def get_rate_limit() -> tuple[int, int]:
    return (
        int(os.getenv("RATE_LIMIT_REQUESTS", "60")),
        int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")),
    )
