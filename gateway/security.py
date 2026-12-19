import asyncio
import time
from collections import defaultdict

from fastapi import Header, HTTPException, Request, status


class ApiKeyAuth:
    def __init__(self, allowed_keys: set[str]) -> None:
        self.allowed_keys = allowed_keys

    async def verify(
        self, x_api_key: str | None = Header(default=None)
    ) -> str | None:
        if not self.allowed_keys:
            return None
        if x_api_key not in self.allowed_keys:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key",
            )
        return x_api_key


class RateLimiter:
    def __init__(self, requests: int, window_seconds: int) -> None:
        self.requests = max(0, requests)
        self.window_seconds = max(1, window_seconds)
        self._events: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, request: Request) -> None:
        if self.requests == 0:
            return
        key = request.headers.get("x-api-key") or request.client.host
        now = time.monotonic()
        async with self._lock:
            events = self._events[key]
            cutoff = now - self.window_seconds
            while events and events[0] <= cutoff:
                events.pop(0)
            if len(events) >= self.requests:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded",
                    headers={"Retry-After": str(self.window_seconds)},
                )
            events.append(now)
