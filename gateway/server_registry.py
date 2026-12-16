import asyncio
from dataclasses import dataclass, field
from time import monotonic

import httpx

from gateway.config import ServerConfig, get_health_timeout


@dataclass
class ServerState:
    config: ServerConfig
    healthy: bool = False
    model: str | None = None
    mode: str | None = None
    last_check: float | None = None
    last_error: str | None = None
    consecutive_failures: int = 0
    response_times: list[float] = field(default_factory=list)


class ServerRegistry:
    def __init__(self, configs: list[ServerConfig]) -> None:
        self.states = {
            config.server_id: ServerState(config=config) for config in configs
        }
        self._lock = asyncio.Lock()

    async def check_all(self) -> None:
        async with httpx.AsyncClient(
            timeout=get_health_timeout()
        ) as client:
            await asyncio.gather(
                *(self.check_one(server_id, client)
                  for server_id in list(self.states)),
            )

    async def check_one(
        self, server_id: str, client: httpx.AsyncClient | None = None
    ) -> ServerState:
        state = self.states[server_id]
        started = monotonic()
        own_client = client is None
        current_client = client or httpx.AsyncClient(timeout=get_health_timeout())

        try:
            try:
                response = await current_client.get(
                    f"{state.config.base_url}/ready"
                )
                if response.status_code == 404:
                    response = await current_client.get(
                        f"{state.config.base_url}/health"
                    )
            except httpx.HTTPError:
                response = await current_client.get(
                    f"{state.config.base_url}/health"
                )
            response.raise_for_status()
            payload = response.json()
            async with self._lock:
                state.healthy = True
                state.model = payload.get("model") or state.config.model
                state.mode = payload.get("mode")
                state.last_error = None
                state.consecutive_failures = 0
        except (httpx.HTTPError, ValueError) as error:
            async with self._lock:
                state.healthy = False
                state.last_error = str(error)
                state.consecutive_failures += 1
        finally:
            elapsed = monotonic() - started
            async with self._lock:
                state.last_check = monotonic()
                state.response_times.append(elapsed)
                del state.response_times[:-100]
            if own_client:
                await current_client.aclose()

        return state

    def compatible_healthy(self, model: str | None = None) -> list[ServerConfig]:
        matches = [
            state.config
            for state in self.states.values()
            if state.healthy
            and (
                model is None
                or model == state.model
                or model == state.config.model
            )
        ]
        return matches

    async def mark_failed(self, server_id: str, error: str) -> None:
        state = self.states[server_id]
        async with self._lock:
            state.healthy = False
            state.last_error = error
            state.consecutive_failures += 1

    async def mark_recovered(self, server_id: str) -> None:
        state = self.states[server_id]
        async with self._lock:
            state.healthy = True
            state.last_error = None
            state.consecutive_failures = 0

    def status(self) -> dict:
        return {
            server_id: {
                "healthy": state.healthy,
                "model": state.model or state.config.model,
                "mode": state.mode,
                "base_url": state.config.base_url,
                "weight": state.config.weight,
                "last_check": state.last_check,
                "consecutive_failures": state.consecutive_failures,
                "last_error": state.last_error,
            }
            for server_id, state in self.states.items()
        }
