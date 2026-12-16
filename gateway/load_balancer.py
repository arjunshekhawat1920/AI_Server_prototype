import asyncio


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
