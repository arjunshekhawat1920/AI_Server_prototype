import asyncio

from gateway.server_registry import ServerRegistry


class HealthMonitor:
    def __init__(
        self,
        registry: ServerRegistry,
        interval_seconds: float = 5.0,
    ) -> None:
        self.registry = registry
        self.interval_seconds = interval_seconds
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        await self.registry.check_all()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_seconds)
            await self.registry.check_all()
