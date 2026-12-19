import hashlib
import json
import logging
import os

from redis.exceptions import RedisError


logger = logging.getLogger(__name__)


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
                logger.error(
                    "response_cache_unavailable reason=redis_package_missing"
                )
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
        except RedisError as error:
            logger.warning(
                "response_cache_read_failed error_type=%s",
                type(error).__name__,
            )
            return None
        if not value:
            return None
        try:
            response = json.loads(value)
        except json.JSONDecodeError:
            logger.warning("response_cache_entry_invalid reason=invalid_json")
            return None
        if not isinstance(response, dict):
            logger.warning("response_cache_entry_invalid reason=not_object")
            return None
        return response

    async def set(self, payload: dict, response: dict) -> None:
        if not self.enabled or self._redis is None:
            return
        serialized = json.dumps(response)
        try:
            await self._redis.set(
                self.key(payload),
                serialized,
                ex=self.ttl,
            )
        except RedisError as error:
            logger.warning(
                "response_cache_write_failed error_type=%s",
                type(error).__name__,
            )

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
