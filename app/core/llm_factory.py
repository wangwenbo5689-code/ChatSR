"""
LangChain LLM 工厂

统一创建 LangChain Chat 模型实例，替代 rag.py 中 _init_generator 的三路分支逻辑。
支持 Ollama / OpenAI API / Anthropic API / 本地 HuggingFace 模型四种后端。
"""

import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from loguru import logger

from app.core.local_llm_wrapper import LocalHFChatModel
from app.core.rag_defaults import (
    API_GENERATE_MODEL_TYPES,
    API_KEY_ENV_NAMES,
    DEFAULT_API_BASE_URL,
    DEFAULT_API_MODEL_NAME,
    DEFAULT_API_PROTOCOL,
    DEFAULT_API_TIMEOUT,
    DEFAULT_API_VERSION,
    DEFAULT_CONTEXT_LEN,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_TEMPERATURE,
)


def _resolve_api_key(explicit_key: str | None) -> str:
    if explicit_key:
        return explicit_key
    for env_name in API_KEY_ENV_NAMES:
        value = os.getenv(env_name)
        if value:
            return value
    return ""


def _is_api_model_type(gen_model_type: str) -> bool:
    return (gen_model_type or "").strip().lower() in API_GENERATE_MODEL_TYPES


def create_llm(
    gen_model_type: str,
    gen_model_name_or_path: str,
    *,
    ollama_host: str | None = None,
    api_base_url: str | None = None,
    api_key: str | None = None,
    api_protocol: str | None = None,
    api_timeout: int = DEFAULT_API_TIMEOUT,
    api_version: str | None = None,
    device: Any = None,
    gen_model: Any = None,
    tokenizer: Any = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    context_len: int = DEFAULT_CONTEXT_LEN,
) -> BaseChatModel:
    """根据配置返回 LangChain Chat 模型实例。

    Args:
        gen_model_type: 模型类型 ("ollama", "api"/"openai_api"/"openai-compatible"/"deepseek", 或其他)
        gen_model_name_or_path: 模型名称或路径
        ollama_host: Ollama 服务地址
        api_base_url: API 基础 URL
        api_key: API 密钥
        api_protocol: API 协议 ("openai" 或 "anthropic")
        api_timeout: API 超时秒数
        api_version: Anthropic API 版本
        device: 设备 (用于本地模型)
        gen_model: 已加载的本地模型 (用于 LocalHFChatModel)
        tokenizer: 已加载的分词器 (用于 LocalHFChatModel)
        max_new_tokens: 默认最大生成 token 数
        temperature: 默认温度
        context_len: 默认上下文长度

    Returns:
        BaseChatModel: LangChain Chat 模型实例

    Raises:
        ValueError: API 模式但未提供 API key
    """
    normalized_type = (gen_model_type or "").strip().lower()

    if normalized_type == "ollama":
        return _create_ollama_llm(
            model_name=gen_model_name_or_path,
            ollama_host=ollama_host,
            temperature=temperature,
        )

    if _is_api_model_type(normalized_type):
        protocol = (api_protocol or DEFAULT_API_PROTOCOL).strip().lower()
        if protocol == "anthropic":
            return _create_anthropic_llm(
                model_name=gen_model_name_or_path,
                api_key=api_key,
                api_base_url=api_base_url,
                api_timeout=api_timeout,
                api_version=api_version,
                temperature=temperature,
            )
        return _create_openai_llm(
            model_name=gen_model_name_or_path,
            api_key=api_key,
            api_base_url=api_base_url,
            api_timeout=api_timeout,
            temperature=temperature,
        )

    # 本地 HuggingFace 模型
    if gen_model is not None and tokenizer is not None:
        return LocalHFChatModel(
            model=gen_model,
            tokenizer=tokenizer,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            context_len=context_len,
        )

    logger.warning(f"模型类型 {normalized_type} 未提供有效的本地模型，回退到 Ollama")
    return _create_ollama_llm(
        model_name=gen_model_name_or_path,
        ollama_host=ollama_host,
        temperature=temperature,
    )


def _create_ollama_llm(
    model_name: str,
    ollama_host: str | None,
    temperature: float,
) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    host = ollama_host or os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    logger.info(f"Using ChatOllama: {model_name} at {host}")
    return ChatOllama(
        model=model_name,
        base_url=host,
        temperature=temperature,
    )


def _create_openai_llm(
    model_name: str,
    api_key: str | None,
    api_base_url: str | None,
    api_timeout: int,
    temperature: float,
) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    resolved_key = _resolve_api_key(api_key)
    if not resolved_key:
        raise ValueError(
            f"API generation selected but no API key was provided. Set one of: {', '.join(API_KEY_ENV_NAMES)}"
        )
    resolved_model = str(model_name or "").strip() or DEFAULT_API_MODEL_NAME
    resolved_base_url = (
        api_base_url
        or os.getenv("CHATSR_LLM_API_BASE_URL")
        or os.getenv("DEEPSEEK_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or DEFAULT_API_BASE_URL
    )
    logger.info(f"Using ChatOpenAI: {resolved_model} via {resolved_base_url}")
    return ChatOpenAI(
        model=resolved_model,
        base_url=resolved_base_url,
        api_key=resolved_key,
        temperature=temperature,
        timeout=api_timeout,
        streaming=True,
    )


def _create_anthropic_llm(
    model_name: str,
    api_key: str | None,
    api_base_url: str | None,
    api_timeout: int,
    api_version: str | None,
    temperature: float,
) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    resolved_key = _resolve_api_key(api_key)
    if not resolved_key:
        raise ValueError(
            f"API generation selected but no API key was provided. Set one of: {', '.join(API_KEY_ENV_NAMES)}"
        )
    resolved_model = str(model_name or "").strip() or DEFAULT_API_MODEL_NAME
    resolved_base_url = (
        api_base_url
        or os.getenv("CHATSR_LLM_API_BASE_URL")
        or os.getenv("DEEPSEEK_BASE_URL")
        or DEFAULT_API_BASE_URL
    )
    resolved_version = api_version or os.getenv("CHATSR_LLM_API_VERSION") or DEFAULT_API_VERSION
    logger.info(f"Using ChatAnthropic: {resolved_model} via {resolved_base_url}")
    kwargs = dict(
        model=resolved_model,
        api_key=resolved_key,
        temperature=temperature,
        timeout=api_timeout,
        streaming=True,
    )
    if resolved_base_url:
        kwargs["base_url"] = resolved_base_url
    if resolved_version:
        kwargs["default_headers"] = {"anthropic-version": resolved_version}
    return ChatAnthropic(**kwargs)


def bind_llm_temperature(llm: Any, temperature: float = 0.1) -> Any:
    """为支持 .bind() 的 LangChain 模型安全绑定温度；测试替身或不支持时原样返回。"""
    if llm is None:
        return None
    bind_fn = getattr(llm, "bind", None)
    if callable(bind_fn):
        try:
            return bind_fn(temperature=temperature)
        except Exception:
            return llm
    return llm
