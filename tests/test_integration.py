import json
import os
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def get_json(url: str) -> tuple[int, dict]:
    try:
        with urlopen(url, timeout=2) as response:
            return response.status, json.loads(response.read())
    except HTTPError as error:
        with error:
            return error.code, json.loads(error.read())


def post_json(url: str, payload: dict) -> tuple[int, dict]:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=3) as response:
            return response.status, json.loads(response.read())
    except HTTPError as error:
        with error:
            return error.code, json.loads(error.read())


def get_text(url: str) -> tuple[int, str]:
    try:
        with urlopen(url, timeout=2) as response:
            return response.status, response.read().decode("utf-8")
    except HTTPError as error:
        with error:
            return error.code, error.read().decode("utf-8")


class GatewayIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server_ports = [free_port(), free_port()]
        cls.gateway_port = free_port()
        cls.server_processes: list[subprocess.Popen] = []

        for server_id, port in zip(
            ("ai-server-1", "ai-server-2"), cls.server_ports, strict=True
        ):
            environment = os.environ.copy()
            environment["SERVER_ID"] = server_id
            environment["MODEL_MODE"] = "simulated"
            cls.server_processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        "inference_server.main:app",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                    ],
                    cwd=ROOT,
                    env=environment,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )

        gateway_environment = os.environ.copy()
        gateway_environment["AI_SERVERS"] = ",".join(
            f"ai-server-{index}=http://127.0.0.1:{port}"
            for index, port in enumerate(cls.server_ports, start=1)
        )
        gateway_environment["SERVER_MODELS"] = (
            "ai-server-1=simulated-backend,"
            "ai-server-2=simulated-backend"
        )
        gateway_environment["DEFAULT_MODEL_ID"] = ""
        gateway_environment["CACHE_ENABLED"] = "false"
        gateway_environment["API_KEYS"] = ""
        cls.gateway_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "gateway.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.gateway_port),
            ],
            cwd=ROOT,
            env=gateway_environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        cls.gateway_url = f"http://127.0.0.1:{cls.gateway_port}"

        try:
            cls.wait_until_ready(f"{cls.gateway_url}/health")
        except Exception:
            cls.stop_process(cls.gateway_process)
            for process in cls.server_processes:
                cls.stop_process(process)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stop_process(cls.gateway_process)
        for process in cls.server_processes:
            cls.stop_process(process)

    @staticmethod
    def stop_process(process: subprocess.Popen) -> None:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)

    @staticmethod
    def wait_until_ready(url: str) -> None:
        deadline = time.monotonic() + 20
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                status, _ = get_json(url)
                if status == 200:
                    return
            except (URLError, TimeoutError, json.JSONDecodeError) as error:
                last_error = error
            time.sleep(0.2)
        raise RuntimeError(f"Service did not become ready: {url}") from last_error

    def generate(
        self, client_name: str, model: str | None = None
    ) -> tuple[int, dict]:
        payload = {
            "client_name": client_name,
            "prompt": f"Hello from {client_name}",
        }
        if model is not None:
            payload["model"] = model
        return post_json(
            f"{self.gateway_url}/v1/generate",
            payload,
        )

    def test_01_requests_from_two_apps_are_load_balanced(self) -> None:
        first_status, first = self.generate("Application A")
        second_status, second = self.generate("Application B")

        self.assertEqual(first_status, 200)
        self.assertEqual(second_status, 200)
        self.assertEqual(
            {first["server_id"], second["server_id"]},
            {"ai-server-1", "ai-server-2"},
        )
        self.assertNotEqual(first["request_id"], second["request_id"])
        self.assertEqual(first["client_name"], "Application A")
        self.assertEqual(second["client_name"], "Application B")
        self.assertEqual(first["mode"], "simulated")
        for result in (first, second):
            self.assertEqual(result["backend"], "simulated")
            self.assertIsNone(result["requested_model"])
            self.assertGreaterEqual(result["response_time_ms"], 0)
            self.assertEqual(result["cache_status"], "disabled")
            self.assertFalse(result["fallback_used"])
        self.assertIn("SIMULATED", first["response"])

    def test_02_servers_answer_independently(self) -> None:
        for server_id, port in zip(
            ("ai-server-1", "ai-server-2"), self.server_ports, strict=True
        ):
            status, health = get_json(f"http://127.0.0.1:{port}/health")
            self.assertEqual(status, 200)
            self.assertEqual(health["server_id"], server_id)
            self.assertEqual(health["model"], "simulated-backend")

        status, gateway_status = get_json(f"{self.gateway_url}/servers")
        self.assertEqual(status, 200)
        self.assertTrue(gateway_status["servers"]["ai-server-1"]["healthy"])
        self.assertTrue(gateway_status["servers"]["ai-server-2"]["healthy"])

    def test_03_blank_prompts_are_rejected(self) -> None:
        status, response = post_json(
            f"{self.gateway_url}/v1/generate",
            {"client_name": "Application A", "prompt": "   "},
        )

        self.assertEqual(status, 422)
        self.assertIn("detail", response)
        self.assertNotIn("input", response["detail"][0])

    def test_00_response_request_id_matches_header(self) -> None:
        request = Request(
            f"{self.gateway_url}/v1/generate",
            data=json.dumps({
                "client_name": "Application A",
                "prompt": "Request ID check",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=3) as response:
            payload = json.loads(response.read())
            self.assertEqual(
                payload["request_id"],
                response.headers["X-Request-ID"],
            )

    def test_03_model_aware_routing_and_metrics(self) -> None:
        status, response = self.generate(
            "Application C", model="simulated-backend"
        )
        self.assertEqual(status, 200)
        self.assertEqual(response["model"], "simulated-backend")

        status, response = self.generate(
            "Application C", model="qwen2.5:1.5b"
        )
        self.assertEqual(status, 404)
        self.assertIn("No healthy server provides model", response["detail"]["message"])

        status, metrics = get_text(f"{self.gateway_url}/metrics")
        self.assertEqual(status, 200)
        self.assertGreater(len(metrics), 0)

    def test_04_failed_server_is_skipped(self) -> None:
        self.stop_process(self.server_processes[0])

        status, response = self.generate("Application A")

        self.assertEqual(status, 200)
        self.assertEqual(response["server_id"], "ai-server-2")

    def test_05_unavailable_servers_return_service_unavailable(self) -> None:
        self.stop_process(self.server_processes[1])

        status, response = self.generate("Application B")

        self.assertEqual(status, 503)
        self.assertEqual(response["detail"]["message"], "No AI servers are available")
        self.assertIn("request_id", response["detail"])


if __name__ == "__main__":
    unittest.main()
