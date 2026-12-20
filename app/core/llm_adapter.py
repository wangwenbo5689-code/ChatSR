"""LLM 提供商适配器与注册表（借鉴 deepseek-harness `ctx.llm.registerAdapter` 设计）。

通过统一的 `LlmAdapterRegistry` 管理模型适配器：
- 每个适配器声明 `adapter_id`、`label`、`description`、`protocols` 与官方预设模型 `preset_models`；
- `register_adapter()` 在 `adapter_id` 重复时显式抛出 `DuplicateAdapterError`，并返回可卸载的 disposer；
- 运行时按注册顺序匹配 `supports(spec)` 并委托 `create(spec)` 构建 `BaseChatModel`（含 `thinking` / `reasoning_effort` 等扩展体参数）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from langchain_core.language_models import BaseChatModel
from loguru import logger

from app.core.local_llm_wrapper import LocalHFChatModel
from app.core.rag_defaults import (
    API_GENERATE_MODEL_TYPES,
    DEFAULT_API_PROTOCOL,
    DEFAULT_API_TIMEOUT,
    DEFAULT_CONTEXT_LEN,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
)


class DuplicateAdapterError(ValueError):
    """重复注册同一 adapter_id 时抛出。"""


@dataclass(frozen=True)
class LlmSpec:
    """统一的 LLM 构建规格。"""

    gen_model_type: str
    gen_model_name_or_path: str
    ollama_host: str | None = None
    api_base_url: str | None = None
    api_key: str | None = None
    api_protocol: str | None = None
    api_timeout: int = DEFAULT_API_TIMEOUT
    api_version: str | None = None
    device: Any = None
    gen_model: Any = None
    tokenizer: Any = None
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    context_len: int = DEFAULT_CONTEXT_LEN
    thinking_enabled: bool | None = None
    reasoning_effort: str | None = None

    @property
    def normalized_type(self) -> str:
        return (self.gen_model_type or "").strip().lower()

    @property
    def normalized_protocol(self) -> str:
        return (self.api_protocol or DEFAULT_API_PROTOCOL).strip().lower()

    @property
    def is_api(self) -> bool:
        return self.normalized_type in API_GENERATE_MODEL_TYPES


def _build_openai_extra_body(
    spec: LlmSpec,
    *,
    include_thinking: bool = False,
) -> dict[str, Any] | None:
    extra_body: dict[str, Any] = {}
    if include_thinking and spec.thinking_enabled is not None:
        extra_body["thinking"] = {
            "type": "enabled" if spec.thinking_enabled else "disabled"
        }
    effort = str(spec.reasoning_effort or "").strip().lower()
    if effort in {"low", "medium", "high"}:
        extra_body["reasoning_effort"] = effort
    return extra_body or None


@runtime_checkable
class LlmAdapter(Protocol):
    adapter_id: str
    label: str
    description: str
    protocols: tuple[str, ...]
    preset_models: tuple[dict[str, Any], ...]

    def supports(self, spec: LlmSpec) -> bool: ...

    def create(self, spec: LlmSpec) -> BaseChatModel: ...


class OllamaAdapter:
    adapter_id = "ollama"
    label = "Ollama 本地"
    description = "连接本地或局域网 Ollama 服务"
    protocols = ("ollama",)
    preset_models: tuple[dict[str, Any], ...] = (
        {"id": "qwen2.5:7b", "label": "qwen2.5:7b"},
        {"id": "deepseek-r1:8b", "label": "deepseek-r1:8b", "supports_thinking": True},
        {"id": "llama3.1:8b", "label": "llama3.1:8b"},
    )

    def supports(self, spec: LlmSpec) -> bool:
        return spec.normalized_type == "ollama"

    def create(self, spec: LlmSpec) -> BaseChatModel:
        from app.core import llm_factory

        return llm_factory._create_ollama_llm(
            model_name=spec.gen_model_name_or_path,
            ollama_host=spec.ollama_host,
            temperature=spec.temperature,
        )


class AnthropicAdapter:
    adapter_id = "anthropic"
    label = "Anthropic Claude"
    description = "Anthropic Messages 协议端点"
    protocols = ("anthropic",)
    preset_models: tuple[dict[str, Any], ...] = (
        {"id": "claude-sonnet-4-20250514", "label": "claude-sonnet-4"},
        {"id": "claude-3-7-sonnet-20250219", "label": "claude-3.7-sonnet"},
        {"id": "claude-3-5-haiku-20241022", "label": "claude-3.5-haiku"},
    )

    def supports(self, spec: LlmSpec) -> bool:
        return spec.is_api and (
            spec.normalized_protocol == "anthropic" or spec.normalized_type == "anthropic"
        )

    def create(self, spec: LlmSpec) -> BaseChatModel:
        from app.core import llm_factory

        return llm_factory._create_anthropic_llm(
            model_name=spec.gen_model_name_or_path,
            api_key=spec.api_key,
            api_base_url=spec.api_base_url,
            api_timeout=spec.api_timeout,
            api_version=spec.api_version,
            temperature=spec.temperature,
        )


class DeepSeekAdapter:
    adapter_id = "deepseek"
    label = "DeepSeek"
    description = "DeepSeek 官方及兼容端点（支持 thinking 与 reasoning_effort）"
    protocols = ("openai",)
    preset_models: tuple[dict[str, Any], ...] = (
        {
            "id": "deepseek-v4-pro",
            "label": "deepseek-v4-pro",
            "supports_thinking": True,
            "supports_reasoning_effort": True,
        },
        {
            "id": "deepseek-flash",
            "label": "deepseek-flash",
            "supports_thinking": True,
            "supports_reasoning_effort": True,
        },
        {
            "id": "deepseek-chat",
            "label": "deepseek-chat",
            "supports_thinking": True,
            "supports_reasoning_effort": False,
        },
    )

    def supports(self, spec: LlmSpec) -> bool:
        if not spec.is_api or spec.normalized_protocol == "anthropic":
            return False
        base = (spec.api_base_url or "").lower()
        return spec.normalized_type == "deepseek" or "deepseek" in base

    def create(self, spec: LlmSpec) -> BaseChatModel:
        from app.core import llm_factory

        extra_body = _build_openai_extra_body(spec, include_thinking=True)
        kwargs: dict[str, Any] = {
            "model_name": spec.gen_model_name_or_path,
            "api_key": spec.api_key,
            "api_base_url": spec.api_base_url,
            "api_timeout": spec.api_timeout,
            "temperature": spec.temperature,
        }
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        return llm_factory._create_openai_llm(**kwargs)


class OpenAICompatibleAdapter:
    adapter_id = "openai"
    label = "OpenAI 兼容"
    description = "OpenAI / 通用兼容网关（vLLM、OneAPI、SiliconFlow 等）"
    protocols = ("openai",)
    preset_models: tuple[dict[str, Any], ...] = (
        {"id": "gpt-4o", "label": "gpt-4o"},
        {"id": "gpt-4o-mini", "label": "gpt-4o-mini"},
        {"id": "o3-mini", "label": "o3-mini", "supports_reasoning_effort": True},
    )

    def supports(self, spec: LlmSpec) -> bool:
        return spec.is_api and spec.normalized_protocol != "anthropic"

    def create(self, spec: LlmSpec) -> BaseChatModel:
        from app.core import llm_factory

        extra_body = _build_openai_extra_body(spec, include_thinking=False)
        kwargs: dict[str, Any] = {
            "model_name": spec.gen_model_name_or_path,
            "api_key": spec.api_key,
            "api_base_url": spec.api_base_url,
            "api_timeout": spec.api_timeout,
            "temperature": spec.temperature,
        }
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        return llm_factory._create_openai_llm(**kwargs)


class LocalHFAdapter:
    adapter_id = "local_hf"
    label = "本地 HuggingFace"
    description = "本地已加载的 Transformers 模型与分词器"
    protocols = ("local",)
    preset_models: tuple[dict[str, Any], ...] = ()

    def supports(self, spec: LlmSpec) -> bool:
        return spec.gen_model is not None and spec.tokenizer is not None

    def create(self, spec: LlmSpec) -> BaseChatModel:
        return LocalHFChatModel(
            model=spec.gen_model,
            tokenizer=spec.tokenizer,
            device=spec.device,
            max_new_tokens=spec.max_new_tokens,
            temperature=spec.temperature,
            context_len=spec.context_len,
        )


class LlmAdapterRegistry:
    """集中式 LLM 适配器注册表。"""

    def __init__(self) -> None:
        self._adapters: dict[str, LlmAdapter] = {}

    def register_adapter(self, adapter: LlmAdapter) -> Callable[[], None]:
        adapter_id = str(getattr(adapter, "adapter_id", "") or "").strip()
        if not adapter_id:
            raise ValueError("adapter_id 不能为空")
        if adapter_id in self._adapters:
            raise DuplicateAdapterError(f"DUPLICATE_ADAPTER: {adapter_id}")
        self._adapters[adapter_id] = adapter

        def _dispose() -> None:
            self._adapters.pop(adapter_id, None)

        return _dispose

    def resolve(self, spec: LlmSpec) -> LlmAdapter:
        for adapter in self._adapters.values():
            if adapter.supports(spec):
                return adapter
        raise LookupError(f"未找到支持模型类型 {spec.gen_model_type!r} 的适配器")

    def adapter_meta_for(
        self,
        gen_model_type: str,
        api_protocol: str = "",
        api_base_url: str = "",
    ) -> dict[str, str]:
        spec = LlmSpec(
            gen_model_type=gen_model_type,
            gen_model_name_or_path="",
            api_protocol=api_protocol or None,
            api_base_url=api_base_url or None,
        )
        for adapter in self._adapters.values():
            if adapter.supports(spec):
                return {"id": adapter.adapter_id, "label": adapter.label}
        return {"id": "custom", "label": gen_model_type or "自定义"}

    def preset_models_for(self, adapter_id: str) -> list[dict[str, Any]]:
        adapter = self._adapters.get(str(adapter_id or "").strip())
        if adapter is None:
            return []
        return [dict(item) for item in getattr(adapter, "preset_models", ())]

    def list_adapters(self) -> list[dict[str, Any]]:
        return [
            {
                "id": adapter.adapter_id,
                "label": adapter.label,
                "description": adapter.description,
                "protocols": list(adapter.protocols),
                "preset_models": [
                    dict(item) for item in getattr(adapter, "preset_models", ())
                ],
            }
            for adapter in self._adapters.values()
        ]

    def create_chat_model(self, spec: LlmSpec) -> BaseChatModel:
        try:
            adapter = self.resolve(spec)
            return adapter.create(spec)
        except LookupError:
            from app.core import llm_factory

            logger.warning(f"模型类型 {spec.normalized_type} 未提供有效的本地模型，回退到 Ollama")
            return llm_factory._create_ollama_llm(
                model_name=spec.gen_model_name_or_path,
                ollama_host=spec.ollama_host,
                temperature=spec.temperature,
            )


def build_default_llm_registry() -> LlmAdapterRegistry:
    registry = LlmAdapterRegistry()
    registry.register_adapter(OllamaAdapter())
    registry.register_adapter(AnthropicAdapter())
    registry.register_adapter(DeepSeekAdapter())
    registry.register_adapter(OpenAICompatibleAdapter())
    registry.register_adapter(LocalHFAdapter())
    return registry


default_llm_registry = build_default_llm_registry()
