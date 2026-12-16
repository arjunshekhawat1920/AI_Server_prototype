import asyncio
import unittest

from fastapi import HTTPException

from gateway.cache import ResponseCache
from gateway.config import ServerConfig
from gateway.load_balancer import LoadBalancer
from gateway.models import GenerateRequest
from gateway.security import ApiKeyAuth, RateLimiter
from gateway.server_registry import ServerRegistry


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

    async def test_concurrent_selection_is_thread_safe(self) -> None:
        balancer = LoadBalancer("round_robin")
        chosen = await asyncio.gather(
            *(balancer.choose(self.servers) for _ in range(20))
        )
        ids = [server.server_id for server in chosen]
        self.assertEqual(ids.count("server-a"), 10)
        self.assertEqual(ids.count("server-b"), 10)


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_cache_fails_open(self) -> None:
        cache = ResponseCache()
        cache.enabled = False
        cache._redis = None
        payload = {"prompt": "hello"}
        self.assertIsNone(await cache.get(payload))
        await cache.set(payload, {"response": "hello"})
        await cache.close()

    async def test_cache_hit_and_miss(self) -> None:
        class FakeRedis:
            def __init__(self) -> None:
                self.values = {}

            async def get(self, key: str):
                return self.values.get(key)

            async def set(self, key: str, value: str, ex: int) -> None:
                self.values[key] = value

            async def aclose(self) -> None:
                return None

        cache = ResponseCache()
        cache.enabled = True
        cache._redis = FakeRedis()
        payload = {
            "model": "qwen2.5:1.5b",
            "prompt": "hello",
            "max_tokens": 128,
            "temperature": 0.7,
        }
        self.assertIsNone(await cache.get(payload))
        await cache.set(payload, {"response": "cached answer"})
        self.assertEqual(
            await cache.get(payload),
            {"response": "cached answer"},
        )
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

    async def test_rate_limit_is_enforced(self) -> None:
        limiter = RateLimiter(1, 60)

        class Client:
            host = "127.0.0.1"

        request = type(
            "Request",
            (),
            {"headers": {}, "client": Client()},
        )()
        await limiter.check(request)
        with self.assertRaises(HTTPException) as raised:
            await limiter.check(request)
        self.assertEqual(raised.exception.status_code, 429)


class ServerRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_failure_and_recovery_state(self) -> None:
        registry = ServerRegistry([
            ServerConfig("server-a", "http://a", "model-a", 1),
        ])
        await registry.mark_failed("server-a", "connection timeout")
        self.assertFalse(registry.states["server-a"].healthy)
        self.assertEqual(
            registry.states["server-a"].consecutive_failures,
            1,
        )
        await registry.mark_recovered("server-a")
        self.assertTrue(registry.states["server-a"].healthy)
        self.assertEqual(
            registry.states["server-a"].consecutive_failures,
            0,
        )


if __name__ == "__main__":
    unittest.main()
