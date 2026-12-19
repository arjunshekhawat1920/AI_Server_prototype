import asyncio
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, cast

import httpx
import yaml
from litellm import Router
from litellm.types.utils import ModelResponse
from openai import APIError as OpenAIAPIError


_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")
_CONFIG_PATH = Path(__file__).resolve().parents[1] / "litellm_config.yaml"
_DEFAULT_ENV = {
    "OLLAMA_QWEN_MODEL": "qwen2.5:0.5b",
    "OLLAMA_LEGACY_MODEL": "qwen2.5:1.5b",
    "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
    "LLAMACPP_MODEL_NAME": "SmolLM2-360M-Instruct",
    "LLAMACPP_API_BASE": "http://127.0.0.1:8080/v1",
    "LLAMACPP_API_KEY": "not-needed",
    "VLLM_MODEL_NAME": "Qwen/Qwen2.5-0.5B-Instruct",
    "VLLM_API_BASE": "http://127.0.0.1:8000/v1",
    "VLLM_API_KEY": "not-needed",
    "VLLM_TIMEOUT_SECONDS": "120",
}


class LiteLLMRequestError(Exception):
    """A model call failed after configured retries and any explicit fallback."""


class AsyncRouter(Protocol):
    async def acompletion(self, *args: object, **kwargs: object) -> object: ...


@dataclass(frozen=True)
class RoutedCompletion:
    requested_model: str
    model: str
    backend: str
    response: str
    fallback_used: bool


def _environment_value(name: str) -> str:
    if name in os.environ:
        return os.environ[name]
    if name in _DEFAULT_ENV:
        return _DEFAULT_ENV[name]
    raise ValueError(
        f"LiteLLM configuration references undefined environment variable: {name}"
    )


def _expand_environment(
    value: object,
    field_name: str | None = None,
) -> object:
    if isinstance(value, str):
        expanded = _ENV_PATTERN.sub(
            lambda match: _environment_value(match.group(1)),
            value,
        )
        if field_name == "timeout":
            return float(expanded)
        return expanded
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _expand_environment(item, str(key))
            for key, item in value.items()
        }
    return value


def load_litellm_config(
    config_path: Path = _CONFIG_PATH,
) -> dict[str, object]:
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError("LiteLLM configuration must be a YAML mapping")

    expanded = _expand_environment(config)
    if not isinstance(expanded, dict):
        raise ValueError("LiteLLM configuration must be a YAML mapping")
    return expanded


def _parse_fallbacks(raw_value: str, model_ids: set[str]) -> dict[str, str]:
    fallbacks: dict[str, str] = {}
    for entry in raw_value.split(","):
        if not entry.strip():
            continue
        source, separator, target = entry.strip().partition("=")
        if not separator or source not in model_ids or target not in model_ids:
            raise ValueError(
                "LITELLM_FALLBACKS entries must map configured model IDs "
                "as source=target"
            )
        if source == target:
            raise ValueError("A LiteLLM fallback must use a different model")
        fallbacks[source] = target
    return fallbacks


def _backend_for(model_id: str) -> str:
    if model_id.startswith("llamacpp-"):
        return "llama.cpp"
    if model_id.startswith("vllm-"):
        return "vLLM"
    return "Ollama"


class LiteLLMModelRouter:
    def __init__(
        self,
        config_path: Path = _CONFIG_PATH,
        router: AsyncRouter | None = None,
    ) -> None:
        config = load_litellm_config(config_path)
        model_list = config.get("model_list")
        if not isinstance(model_list, list) or not model_list:
            raise ValueError("LiteLLM configuration must define model_list")

        model_ids = {
            str(model["model_name"])
            for model in model_list
            if isinstance(model, Mapping) and "model_name" in model
        }
        if len(model_ids) != len(model_list):
            raise ValueError("Each LiteLLM model deployment needs a model_name")

        served_models: dict[str, str] = {}
        for deployment in model_list:
            if not isinstance(deployment, Mapping):
                raise ValueError("Each LiteLLM model deployment must be a mapping")
            model_id = deployment.get("model_name")
            params = deployment.get("litellm_params")
            model_value = params.get("model") if isinstance(params, Mapping) else None
            if not isinstance(model_id, str) or not isinstance(model_value, str):
                raise ValueError(
                    "Each LiteLLM deployment needs a model_name and provider model"
                )
            if model_value.startswith("ollama_chat/"):
                served_model = model_value.removeprefix("ollama_chat/")
            elif model_value.startswith("openai/"):
                served_model = model_value.removeprefix("openai/")
            else:
                served_model = model_value
            served_models[model_id] = served_model

        self._model_list = cast(
            list[Mapping[str, object]],
            model_list,
        )
        router_settings = config.get("router_settings", {})
        if not isinstance(router_settings, Mapping):
            raise ValueError("router_settings must be a YAML mapping")

        self.model_ids = model_ids
        self.served_models = served_models
        self.fallbacks = _parse_fallbacks(
            os.getenv("LITELLM_FALLBACKS", ""),
            model_ids,
        )
        if router is None:
            router = Router(
                model_list=self._model_list,
                routing_strategy=str(
                    router_settings.get("routing_strategy", "simple-shuffle")
                ),
                num_retries=max(0, int(os.getenv("LITELLM_NUM_RETRIES", "1"))),
                timeout=float(os.getenv("LITELLM_TIMEOUT_SECONDS", "120")),
            )
        self._router = router

    def supports(self, model_id: str) -> bool:
        return model_id in self.model_ids

    async def check_backends(self, timeout: float) -> list[dict[str, object]]:
        async with httpx.AsyncClient(timeout=timeout) as client:
            return list(
                await asyncio.gather(
                    *(
                        self._check_backend(client, model_config)
                        for model_config in self._model_list
                    )
                )
            )

    @staticmethod
    async def _check_backend(
        client: httpx.AsyncClient,
        model_config: Mapping[str, object],
    ) -> dict[str, object]:
        model_id = str(model_config.get("model_name", "unknown"))
        backend = "unknown"
        model_name: str | None = None
        raw_params = model_config.get("litellm_params")
        try:
            if not isinstance(raw_params, Mapping):
                raise ValueError("invalid_model_configuration")
            model_config_value = raw_params.get("model")
            api_base_value = raw_params.get("api_base")
            if not isinstance(model_config_value, str) or not isinstance(
                api_base_value, str
            ) or not api_base_value:
                raise ValueError("invalid_model_configuration")

            if model_config_value.startswith("ollama_chat/"):
                backend = "Ollama"
                model_name = model_config_value.removeprefix("ollama_chat/")
                endpoint = api_base_value.rstrip("/")
                response = await client.get(f"{endpoint}/api/tags")
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict):
                    raise ValueError("invalid_backend_response")
                installed_models = body.get("models", [])
                healthy = isinstance(installed_models, list) and any(
                    isinstance(model, dict)
                    and model.get("name") == model_name
                    for model in installed_models
                )
            elif model_config_value.startswith("openai/"):
                backend = _backend_for(model_id)
                model_name = model_config_value.removeprefix("openai/")
                endpoint = api_base_value.rstrip("/")
                if not endpoint.endswith("/v1"):
                    raise ValueError("invalid_openai_api_base")
                api_root = endpoint.removesuffix("/v1")
                api_key = raw_params.get("api_key")
                headers = (
                    {"Authorization": f"Bearer {api_key}"}
                    if isinstance(api_key, str)
                    and api_key
                    and api_key != "not-needed"
                    else None
                )
                health_response = await client.get(
                    f"{api_root}/health",
                    headers=headers,
                )
                health_response.raise_for_status()
                models_response = await client.get(
                    f"{endpoint}/models",
                    headers=headers,
                )
                models_response.raise_for_status()
                body = models_response.json()
                if not isinstance(body, dict):
                    raise ValueError("invalid_backend_response")
                available_models = body.get("data", [])
                healthy = isinstance(available_models, list) and any(
                    isinstance(model, dict)
                    and model.get("id") == model_name
                    for model in available_models
                )
            else:
                raise ValueError("unsupported_model_provider")
        except (httpx.HTTPError, TypeError, ValueError) as error:
            return {
                "model_id": model_id,
                "backend": backend,
                "model": model_name,
                "healthy": False,
                "error": type(error).__name__,
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }

        return {
            "model_id": model_id,
            "backend": backend,
            "model": model_name,
            "healthy": healthy,
            "error": None if healthy else "configured_model_not_loaded",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    async def complete(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> RoutedCompletion:
        fallback_model = self.fallbacks.get(model_id)
        actual_model_id = model_id
        fallback_used = False

        try:
            response = await self._complete_once(
                model_id, prompt, max_tokens, temperature, top_p
            )
        except OpenAIAPIError as error:
            if fallback_model is None:
                raise LiteLLMRequestError(
                    f"LiteLLM request failed for model '{model_id}'"
                ) from error
            try:
                response = await self._complete_once(
                    fallback_model, prompt, max_tokens, temperature, top_p
                )
            except OpenAIAPIError as fallback_error:
                raise LiteLLMRequestError(
                    f"LiteLLM request and configured fallback "
                    f"'{fallback_model}' failed"
                ) from fallback_error
            actual_model_id = fallback_model
            fallback_used = True

        if not response.choices:
            raise LiteLLMRequestError(
                f"LiteLLM returned no choices for model '{actual_model_id}'"
            )
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content:
            raise LiteLLMRequestError(
                f"LiteLLM returned an empty response for model '{actual_model_id}'"
            )

        return RoutedCompletion(
            requested_model=model_id,
            model=self.served_models[actual_model_id],
            backend=_backend_for(actual_model_id),
            response=content,
            fallback_used=fallback_used,
        )

    async def _complete_once(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> ModelResponse:
        response = await self._router.acompletion(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        return cast(ModelResponse, response)
