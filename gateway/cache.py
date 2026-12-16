import hashlib
import json
import os


class ResponseCache:
    def __init__(self) -> None:
        self.enabled = os.getenv("CACHE_ENABLED", "false").lower() == "true"
        self.ttl = int(os.getenv("CACHE_TTL_SECONDS", "300"))
        self.redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
        self._redis = None
        if self.enabled:
            try:
                import redis.asyncio as redis

                self._redis = redis.from_url(
                    self.redis_url,
                    decode_responses=True,
                )
            except ImportError:
                self._redis = None

    @staticmethod
    def key(payload: dict) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"ai-gateway:generate:{digest}"

    async def get(self, payload: dict) -> dict | None:
        if not self.enabled or self._redis is None:
            return None
        try:
            value = await self._redis.get(self.key(payload))
            return json.loads(value) if value else None
        except Exception:
            return None

    async def set(self, payload: dict, response: dict) -> None:
        if not self.enabled or self._redis is None:
            return
        try:
            await self._redis.set(
                self.key(payload),
                json.dumps(response),
                ex=self.ttl,
            )
        except Exception:
            return

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
