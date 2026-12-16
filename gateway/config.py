import os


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
