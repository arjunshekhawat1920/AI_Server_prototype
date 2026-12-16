import asyncio
import unittest

from fastapi import HTTPException

from gateway.cache import ResponseCache
from gateway.config import ServerConfig
from gateway.load_balancer import LoadBalancer
from gateway.models import GenerateRequest
from gateway.security import ApiKeyAuth, RateLimiter


class LoadBalancerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.servers = [
            ServerConfig("server-a", "http://a", "model-a", 1),
            ServerConfig("server-b", "http://b", "model-b", 3),
        ]

    async def test_round_robin(self) -> None:
        balancer = LoadBalancer("round_robin")
        first = await balancer.choose(self.servers)
        second = await balancer.choose(self.servers)
        self.assertEqual(first.server_id, "server-a")
        self.assertEqual(second.server_id, "server-b")

    async def test_least_loaded(self) -> None:
        balancer = LoadBalancer("least_loaded")
        balancer.mark_started("server-a")
        selected = await balancer.choose(self.servers)
        self.assertEqual(selected.server_id, "server-b")

    async def test_weighted(self) -> None:
        balancer = LoadBalancer("weighted")
        chosen = [
            (await balancer.choose(self.servers)).server_id
            for _ in range(4)
        ]
        self.assertEqual(chosen, ["server-a", "server-b", "server-b", "server-b"])


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_cache_fails_open(self) -> None:
        cache = ResponseCache()
        cache.enabled = False
        cache._redis = None
        payload = {"prompt": "hello"}
        self.assertIsNone(await cache.get(payload))
        await cache.set(payload, {"response": "hello"})
        await cache.close()


class SecurityTests(unittest.TestCase):
    def test_invalid_api_key(self) -> None:
        auth = ApiKeyAuth({"valid-key"})

        async def verify() -> None:
            await auth.verify("invalid-key")

        with self.assertRaises(HTTPException):
            asyncio.run(verify())

    def test_auth_disabled_without_config(self) -> None:
        auth = ApiKeyAuth(set())

        async def verify() -> None:
            await auth.verify(None)

        asyncio.run(verify())

    def test_request_model_validation(self) -> None:
        request = GenerateRequest(
            client_name="Application A",
            prompt="Hello",
            model="qwen2.5:1.5b",
        )
        self.assertEqual(request.model, "qwen2.5:1.5b")


class RateLimiterTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_rate_limiter(self) -> None:
        limiter = RateLimiter(0, 60)
        await limiter.check(type("Request", (), {"headers": {}, "client": None})())


if __name__ == "__main__":
    unittest.main()
