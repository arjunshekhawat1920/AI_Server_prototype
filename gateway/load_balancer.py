import asyncio
from collections import defaultdict
from gateway.config import ServerConfig


class RoundRobin:
    def __init__(self) -> None:
        self._next_index = 0
        self._lock = asyncio.Lock()

    async def choose(self, servers: list[tuple[str, str]]) -> tuple[str, str]:
        if not servers:
            raise ValueError("Cannot choose from an empty server list")

        async with self._lock:
            server = servers[self._next_index % len(servers)]
            self._next_index += 1
            return server


class LoadBalancer:
    """Thread-safe multi-strategy load balancer."""

    def __init__(self, strategy: str = "round_robin") -> None:
        self.strategy = strategy
        self._next_index = 0
        self._lock = asyncio.Lock()
        self.active_requests: dict[str, int] = defaultdict(int)
        self.latencies: dict[str, list[float]] = defaultdict(list)
        self._weighted_turn = 0

    async def choose(
        self, servers: list[ServerConfig]
    ) -> ServerConfig:
        if not servers:
            raise ValueError("Cannot choose from an empty server list")

        async with self._lock:
            if self.strategy == "least_loaded":
                return min(
                    servers,
                    key=lambda server: (
                        self.active_requests[server.server_id],
                        sum(self.latencies[server.server_id][-20:])
                        / max(
                            len(self.latencies[server.server_id][-20:]),
                            1,
                        ),
                    ),
                )

            if self.strategy == "weighted":
                expanded = [
                    server
                    for server in servers
                    for _ in range(server.weight)
                ]
                selected = expanded[self._weighted_turn % len(expanded)]
                self._weighted_turn += 1
                return selected

            server = servers[self._next_index % len(servers)]
            self._next_index += 1
            return server

    def mark_started(self, server_id: str) -> None:
        self.active_requests[server_id] += 1

    def mark_finished(
        self, server_id: str, latency_seconds: float
    ) -> None:
        self.active_requests[server_id] = max(
            0, self.active_requests[server_id] - 1
        )
        values = self.latencies[server_id]
        values.append(latency_seconds)
        del values[:-200]
