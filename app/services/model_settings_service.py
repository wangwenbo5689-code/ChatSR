"""
嵌入模型（Embedding）与重排模型（Reranker）API 设置服务

职责：
- 读取当前运行时的 Embedding / Rerank 配置（API Key 只返回掩码）
- 校验并持久化到 data/settings/models.json
- 在不重启服务的前提下热替换 HybridRetriever 的 embedding_fn / reranker
- 提供真实短请求的连通性测试（带 SSRF 防护与跨源密钥防泄漏校验）
"""

from __future__ import annotations

import os
import time
from typing import Any

from loguru import logger

from app.core.chroma_similarity import (
    ApiEmbeddingFunction,
    LangChainEmbeddings,
    ProjectEmbeddingFunction,
    create_embedding_function,
    resolve_embedding_api_key,
)
from app.core.hierarchical_ranking import ResultReranker, resolve_rerank_api_key
from app.core.model_settings_store import (
    MODEL_SETTINGS_LOCK,
    MODEL_SETTINGS_PATH,
    default_model_profile_name,
    find_model_profile,
    load_model_state,
    new_model_profile_id,
    save_model_state,
)
from app.core.rag_defaults import (
    DEFAULT_EMBEDDING_API_BASE_URL,
    DEFAULT_EMBEDDING_API_MODEL,
    DEFAULT_EMBEDDING_API_TIMEOUT,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_RERANK_API_BASE_URL,
    DEFAULT_RERANK_API_MODEL,
    DEFAULT_RERANK_API_TIMEOUT,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_MODEL_NAME,
    DEFAULT_RERANK_PROVIDER,
    EMBEDDING_API_KEY_ENV_NAMES,
    EMBEDDING_MODEL_NAME,
    RERANK_API_KEY_ENV_NAMES,
)
from app.services.llm_settings_service import (
    LlmSettingsError,
    _runtime_rag,
    _safe_error,
    _url_origin,
    _validate_base_url,
    mask_api_key,
)

_API_EMBEDDING_PROVIDERS = {
    "api",
    "openai",
    "openai_compatible",
    "siliconflow",
    "bailian",
    "jina",
}
_API_RERANK_PROVIDERS = {"api", "siliconflow", "bailian", "dashscope", "jina", "cohere"}


def _env_value(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return None


def _hybrid_retriever(context) -> Any:
    rag = _runtime_rag(context)
    if rag is None:
        return None
    hr = getattr(rag, "hierarchical_retriever", None)
    return getattr(hr, "retriever", None) if hr is not None else None


def _settings_mtime_ms() -> int | None:
    if not MODEL_SETTINGS_PATH.is_file():
        return None
    try:
        return int(MODEL_SETTINGS_PATH.stat().st_mtime * 1000)
    except OSError:
        return None


# ============================================================================
# Embedding Settings
# ============================================================================


def _current_embedding_api_key(context) -> str:
    retriever = _hybrid_retriever(context)
    if retriever is not None:
        fn = getattr(retriever, "embedding_fn", None)
        key = getattr(fn, "api_key", None)
        if key:
            return str(key)
        cfg_key = (getattr(retriever, "embedding_config", None) or {}).get("api_key")
        if cfg_key:
            return str(cfg_key)
    rag = _runtime_rag(context)
    if rag is not None:
        rag_key = (getattr(rag, "embedding_config", None) or {}).get("api_key")
        if rag_key:
            return str(rag_key)
    kw_key = context.config.model_init_kwargs.get("embedding_api_key")
    if kw_key:
        return str(kw_key)
    return resolve_embedding_api_key(None)


def _current_embedding_values(context) -> dict[str, Any]:
    kwargs = context.config.model_init_kwargs
    rag = _runtime_rag(context)
    retriever = _hybrid_retriever(context)
    emb_cfg = (
        getattr(retriever, "embedding_config", None)
        or (getattr(rag, "embedding_config", None) if rag is not None else None)
        or {}
    )
    fn = getattr(retriever, "embedding_fn", None) if retriever is not None else None

    raw_provider = str(
        getattr(fn, "provider", None)
        or emb_cfg.get("provider")
        or kwargs.get("embedding_provider")
        or DEFAULT_EMBEDDING_PROVIDER
    ).strip().lower()
    provider = "api" if raw_provider in _API_EMBEDDING_PROVIDERS else "local"

    model_name = str(
        getattr(fn, "model_name", None)
        or getattr(fn, "model_name_or_path", None)
        or (getattr(rag, "embedding_model_name_or_path", None) if rag is not None else None)
        or kwargs.get("embedding_model_name_or_path")
        or (DEFAULT_EMBEDDING_API_MODEL if provider == "api" else EMBEDDING_MODEL_NAME)
    ).strip()

    base_url = str(
        getattr(fn, "api_base_url", None)
        or emb_cfg.get("api_base_url")
        or kwargs.get("embedding_api_base_url")
        or DEFAULT_EMBEDDING_API_BASE_URL
    ).strip()

    timeout = int(
        getattr(fn, "timeout", None)
        or emb_cfg.get("api_timeout")
        or kwargs.get("embedding_api_timeout")
        or DEFAULT_EMBEDDING_API_TIMEOUT
    )
    batch_size = int(
        getattr(fn, "batch_size", None)
        or emb_cfg.get("batch_size")
        or kwargs.get("embedding_batch_size")
        or DEFAULT_EMBEDDING_BATCH_SIZE
    )
    return {
        "embedding_provider": provider,
        "embedding_model_name": model_name,
        "embedding_api_base_url": base_url,
        "embedding_api_timeout": timeout,
        "embedding_batch_size": batch_size,
    }


def _serialize_embedding_profile(
    profile: dict[str, Any], active_id: str | None
) -> dict[str, Any]:
    api_key = str(profile.get("embedding_api_key") or "").strip()
    return {
        "id": profile["id"],
        "name": profile.get("name") or default_model_profile_name("embedding", profile),
        "embedding_provider": profile.get("embedding_provider", "api"),
        "embedding_model_name": profile.get("embedding_model_name", ""),
        "embedding_api_base_url": profile.get("embedding_api_base_url", ""),
        "embedding_api_timeout": int(
            profile.get("embedding_api_timeout") or DEFAULT_EMBEDDING_API_TIMEOUT
        ),
        "embedding_batch_size": int(
            profile.get("embedding_batch_size") or DEFAULT_EMBEDDING_BATCH_SIZE
        ),
        "api_key_masked": mask_api_key(api_key),
        "has_api_key": bool(api_key),
        "is_active": profile["id"] == active_id,
    }


def read_embedding_settings(context) -> dict[str, Any]:
    """返回脱敏后的嵌入模型设置与运行状态。"""
    values = _current_embedding_values(context)
    api_key = _current_embedding_api_key(context)
    state = load_model_state()
    persisted = bool(state["embedding"])
    active_id = state.get("embedding_active_id")
    profiles = [
        _serialize_embedding_profile(item, active_id)
        for item in (state.get("embedding_profiles") or [])
    ]

    env_names = []
    if _env_value(*EMBEDDING_API_KEY_ENV_NAMES):
        env_names.append("API Key")
    if _env_value("CHATSR_EMBEDDING_API_BASE_URL"):
        env_names.append("Base URL")
    if _env_value("CHATSR_EMBEDDING_MODEL"):
        env_names.append("模型名")
    if _env_value("CHATSR_EMBEDDING_PROVIDER"):
        env_names.append("后端类型")

    retriever = _hybrid_retriever(context)
    status = (
        retriever.get_embedding_status()
        if retriever is not None and hasattr(retriever, "get_embedding_status")
        else {}
    )

    return {
        **values,
        "api_key_masked": mask_api_key(api_key),
        "has_api_key": bool(api_key),
        "environment_overrides": env_names,
        "model_loaded": _runtime_rag(context) is not None,
        "settings_persisted": persisted,
        "settings_updated_at": _settings_mtime_ms() if (persisted or profiles) else None,
        "index_fingerprint": status.get("index_fingerprint"),
        "mismatch": status.get("mismatch"),
        "profiles": profiles,
        "active_profile_id": active_id,
        "profile_count": len(profiles),
    }


def _normalize_embedding_payload(
    context,
    payload: dict[str, Any],
    *,
    allow_fallback_key: bool = True,
) -> dict[str, Any]:
    raw_provider = str(payload.get("embedding_provider") or "api").strip().lower()
    if raw_provider in _API_EMBEDDING_PROVIDERS:
        provider = "api"
    elif raw_provider == "local":
        provider = "local"
    else:
        raise LlmSettingsError("嵌入后端类型只支持 api 或 local")

    model_name = str(payload.get("embedding_model_name") or "").strip()
    if not model_name:
        raise LlmSettingsError("请填写嵌入模型名称或本地路径")

    try:
        timeout = int(payload.get("embedding_api_timeout") or DEFAULT_EMBEDDING_API_TIMEOUT)
    except (TypeError, ValueError) as exc:
        raise LlmSettingsError("超时时间必须是整数秒") from exc
    if timeout < 5 or timeout > 300:
        raise LlmSettingsError("超时时间需在 5–300 秒之间")

    try:
        batch_size = int(payload.get("embedding_batch_size") or DEFAULT_EMBEDDING_BATCH_SIZE)
    except (TypeError, ValueError) as exc:
        raise LlmSettingsError("批大小必须是整数") from exc
    if batch_size < 1 or batch_size > 64:
        raise LlmSettingsError("批大小需在 1–64 之间")

    if provider == "api":
        base_url = _validate_base_url(str(payload.get("embedding_api_base_url") or ""))
        explicit_key = str(payload.get("embedding_api_key") or "").strip()
        if explicit_key:
            api_key = explicit_key
        elif allow_fallback_key:
            api_key = _current_embedding_api_key(context)
        else:
            api_key = ""
        if not api_key:
            raise LlmSettingsError("Embedding API Key 不能为空")
    else:
        base_url = str(
            payload.get("embedding_api_base_url") or DEFAULT_EMBEDDING_API_BASE_URL
        ).strip()
        api_key = str(payload.get("embedding_api_key") or "").strip()

    return {
        "embedding_provider": provider,
        "embedding_model_name": model_name,
        "embedding_api_base_url": base_url,
        "embedding_api_key": api_key,
        "embedding_api_timeout": timeout,
        "embedding_batch_size": batch_size,
    }


def _apply_embedding_runtime(context, settings: dict[str, Any]) -> bool:
    rag = _runtime_rag(context)
    if rag is None:
        return False

    with context.rag_lock:
        hr = getattr(rag, "hierarchical_retriever", None)
        retriever = getattr(hr, "retriever", None) if hr is not None else None
        if retriever is None:
            return False

        device = str(getattr(retriever, "device", None) or getattr(rag, "device", "cpu"))
        old_cfg = dict(getattr(retriever, "embedding_config", None) or {})
        use_fp16 = bool(old_cfg.get("use_fp16", True))
        fallback_local = old_cfg.get("fallback_local_path") or context.config.model_init_kwargs.get(
            "embedding_local_fallback_path"
        )

        if settings["embedding_provider"] == "local":
            new_fn: ProjectEmbeddingFunction | ApiEmbeddingFunction = ProjectEmbeddingFunction(
                model_name_or_path=settings["embedding_model_name"],
                device=device,
                batch_size=settings["embedding_batch_size"],
                use_fp16=use_fp16,
            )
        else:
            new_fn = create_embedding_function(
                provider="api",
                model_name_or_path=settings["embedding_model_name"],
                device=device,
                api_base_url=settings["embedding_api_base_url"],
                api_key=settings["embedding_api_key"],
                api_timeout=settings["embedding_api_timeout"],
                batch_size=settings["embedding_batch_size"],
                use_fp16=use_fp16,
                fallback_local_path=fallback_local,
            )

        new_cfg = {
            **old_cfg,
            "provider": settings["embedding_provider"],
            "api_base_url": settings["embedding_api_base_url"],
            "api_key": settings["embedding_api_key"],
            "api_timeout": settings["embedding_api_timeout"],
            "batch_size": settings["embedding_batch_size"],
        }

        retriever.embedding_fn = new_fn
        retriever.embedding_model_name_or_path = settings["embedding_model_name"]
        retriever.embedding_config = new_cfg
        retriever.langchain_embeddings = LangChainEmbeddings(new_fn)
        if hr is not None:
            hr.embedding_model_name_or_path = settings["embedding_model_name"]
            hr.embedding_config = dict(new_cfg)
            hr.langchain_embeddings = retriever.langchain_embeddings
        rag.embedding_model_name_or_path = settings["embedding_model_name"]
        rag.embedding_config = dict(new_cfg)

        if hasattr(retriever, "_check_index_fingerprint"):
            retriever._check_index_fingerprint()
        if hasattr(retriever, "refresh_indexes"):
            retriever.refresh_indexes()

        context.config.model_init_kwargs.update(
            {
                "embedding_provider": settings["embedding_provider"],
                "embedding_model_name_or_path": settings["embedding_model_name"],
                "embedding_api_base_url": settings["embedding_api_base_url"],
                "embedding_api_key": settings["embedding_api_key"],
                "embedding_api_timeout": settings["embedding_api_timeout"],
                "embedding_batch_size": settings["embedding_batch_size"],
            }
        )
    return True


def update_embedding_settings(context, payload: dict[str, Any]) -> dict[str, Any]:
    """校验、持久化并按需热应用嵌入模型设置（支持多配置档案）。"""
    with MODEL_SETTINGS_LOCK:
        state = load_model_state()
        raw_profile_id = str(payload.get("profile_id") or "").strip()
        existing_profile = (
            find_model_profile(state, "embedding", raw_profile_id) if raw_profile_id else None
        )
        if raw_profile_id and existing_profile is None:
            raise LlmSettingsError("要编辑的嵌入模型配置不存在")

        enriched_payload = dict(payload)
        if (
            existing_profile is not None
            and not str(enriched_payload.get("embedding_api_key") or "").strip()
            and existing_profile.get("embedding_api_key")
        ):
            target_url = str(enriched_payload.get("embedding_api_base_url") or "").strip()
            profile_url = str(existing_profile.get("embedding_api_base_url") or "").strip()
            if not target_url or not profile_url or _url_origin(target_url) == _url_origin(profile_url):
                enriched_payload["embedding_api_key"] = existing_profile["embedding_api_key"]

        settings = _normalize_embedding_payload(context, enriched_payload)
        should_apply = bool(payload.get("apply", True))
        profile_id = existing_profile["id"] if existing_profile else new_model_profile_id("embedding")
        profile_name = (
            str(payload.get("profile_name") or "").strip()[:60]
            or (existing_profile.get("name") if existing_profile else "")
            or default_model_profile_name("embedding", settings)
        )
        profile_entry = {"id": profile_id, "name": profile_name, **settings}

        applied = False
        if should_apply:
            try:
                applied = _apply_embedding_runtime(context, settings)
            except Exception as exc:
                logger.warning(f"应用嵌入模型设置失败: {exc}")
                raise LlmSettingsError(
                    f"应用嵌入模型失败: {_safe_error(exc, settings['embedding_api_key'])}"
                ) from exc

        profiles = [
            item
            for item in (state.get("embedding_profiles") or [])
            if item.get("id") != profile_id
        ]
        profiles.insert(0, profile_entry)
        state["embedding_profiles"] = profiles
        if should_apply:
            state["embedding"] = settings
            state["embedding_active_id"] = profile_id

        try:
            save_model_state(state)
        except OSError as exc:
            raise LlmSettingsError(
                f"保存嵌入模型设置失败: {_safe_error(exc, settings['embedding_api_key'])}"
            ) from exc

        result = read_embedding_settings(context)
        if not should_apply:
            message = f"已保存嵌入配置「{profile_name}」（未立即应用）"
        elif applied and result.get("mismatch"):
            message = f"已应用「{profile_name}」；检测到与现有索引模型不一致，请在「文献库」重建索引"
        elif applied:
            message = f"嵌入配置「{profile_name}」已保存并立即生效"
        else:
            message = f"嵌入配置「{profile_name}」已保存，服务加载后生效"

        return {
            **result,
            "applied": applied,
            "saved_profile_id": profile_id,
            "message": message,
        }


def apply_embedding_profile(context, profile_id: str) -> dict[str, Any]:
    """把指定嵌入模型配置档案热应用到当前运行时。"""
    with MODEL_SETTINGS_LOCK:
        state = load_model_state()
        profile = find_model_profile(state, "embedding", profile_id)
        if profile is None:
            raise LlmSettingsError("找不到指定的嵌入模型配置")
        settings = _normalize_embedding_payload(context, profile)
        applied = _apply_embedding_runtime(context, settings)
        state["embedding"] = settings
        state["embedding_active_id"] = profile["id"]
        try:
            save_model_state(state)
        except OSError as exc:
            raise LlmSettingsError(
                f"保存嵌入模型设置失败: {_safe_error(exc, settings['embedding_api_key'])}"
            ) from exc
        result = read_embedding_settings(context)
        name = profile.get("name") or profile["id"]
        if applied and result.get("mismatch"):
            message = f"已切换到「{name}」；检测到与现有索引模型不一致，请在「文献库」重建索引"
        elif applied:
            message = f"已切换到嵌入配置「{name}」并立即生效"
        else:
            message = f"已设为默认嵌入配置「{name}」，服务加载后生效"
        return {
            **result,
            "applied": applied,
            "saved_profile_id": profile["id"],
            "message": message,
        }


def delete_embedding_profile(context, profile_id: str) -> dict[str, Any]:
    """删除指定嵌入模型配置档案，不强制切换当前运行时。"""
    with MODEL_SETTINGS_LOCK:
        state = load_model_state()
        target = str(profile_id or "").strip()
        profiles = list(state.get("embedding_profiles") or [])
        removed = next((item for item in profiles if item.get("id") == target), None)
        if removed is None:
            raise LlmSettingsError("找不到要删除的嵌入模型配置")
        state["embedding_profiles"] = [item for item in profiles if item.get("id") != target]
        if state.get("embedding_active_id") == target:
            state["embedding_active_id"] = None
        try:
            save_model_state(state)
        except OSError as exc:
            raise LlmSettingsError(f"删除嵌入模型配置失败: {exc}") from exc
        result = read_embedding_settings(context)
        return {
            **result,
            "applied": False,
            "saved_profile_id": None,
            "message": f"已删除嵌入配置「{removed.get('name') or target}」",
        }


def test_embedding_connection(context, payload: dict[str, Any]) -> dict[str, Any]:
    """使用提交的 Embedding API 配置发起一次单条向量测试。"""
    raw_provider = str(payload.get("embedding_provider") or "api").strip().lower()
    if raw_provider not in _API_EMBEDDING_PROVIDERS:
        raise LlmSettingsError("连接测试仅适用于 API 模式的嵌入模型")

    target_base_url = _validate_base_url(str(payload.get("embedding_api_base_url") or ""))
    expected_base_url = _current_embedding_values(context).get("embedding_api_base_url", "")
    same_origin = _url_origin(target_base_url) == _url_origin(expected_base_url)
    explicit_key = str(payload.get("embedding_api_key") or "").strip()
    if not explicit_key and not same_origin:
        raise LlmSettingsError("更换 Base URL 测试连接时请显式填写 API Key，避免将现有密钥发送到未知地址")

    settings = _normalize_embedding_payload(context, payload, allow_fallback_key=same_origin)
    started = time.perf_counter()
    try:
        fn = ApiEmbeddingFunction(
            model_name=settings["embedding_model_name"],
            api_base_url=settings["embedding_api_base_url"],
            api_key=settings["embedding_api_key"],
            timeout=settings["embedding_api_timeout"],
            batch_size=1,
            fallback_local_path=None,
        )
        vectors = fn._post_batch(["ChatSR embedding connectivity test"])
        dim = len(vectors[0]) if vectors and vectors[0] else 0
    except Exception as exc:
        return {
            "ok": False,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "dimension": 0,
            "message": f"连接失败：{_safe_error(exc, settings['embedding_api_key'])}",
        }
    return {
        "ok": True,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "dimension": dim,
        "message": f"连接成功，返回向量维度：{dim}",
    }


# ============================================================================
# Reranker Settings
# ============================================================================


def _current_rerank_api_key(context) -> str:
    retriever = _hybrid_retriever(context)
    if retriever is not None:
        reranker = getattr(retriever, "reranker", None)
        key = getattr(reranker, "api_key", None)
        if key:
            return str(key)
        cfg_key = (getattr(retriever, "rerank_config", None) or {}).get("api_key")
        if cfg_key:
            return str(cfg_key)
    rag = _runtime_rag(context)
    if rag is not None:
        rag_key = (getattr(rag, "rerank_config", None) or {}).get("api_key")
        if rag_key:
            return str(rag_key)
    kw_key = context.config.model_init_kwargs.get("rerank_api_key")
    if kw_key:
        return str(kw_key)
    return resolve_rerank_api_key(None)


def _current_rerank_values(context) -> dict[str, Any]:
    kwargs = context.config.model_init_kwargs
    rag = _runtime_rag(context)
    retriever = _hybrid_retriever(context)
    rerank_cfg = (
        getattr(retriever, "rerank_config", None)
        or (getattr(rag, "rerank_config", None) if rag is not None else None)
        or {}
    )
    reranker = getattr(retriever, "reranker", None) if retriever is not None else None

    if retriever is not None and reranker is None:
        raw_provider = str(rerank_cfg.get("provider") or "none").strip().lower()
    else:
        raw_provider = str(
            getattr(reranker, "provider", None)
            or rerank_cfg.get("provider")
            or kwargs.get("rerank_provider")
            or DEFAULT_RERANK_PROVIDER
        ).strip().lower()

    if raw_provider in _API_RERANK_PROVIDERS:
        provider = "api"
    elif raw_provider in {"none", "off", "disabled"}:
        provider = "none"
    else:
        provider = "local"

    api_model = str(
        getattr(reranker, "api_model", None)
        or rerank_cfg.get("api_model")
        or kwargs.get("rerank_api_model")
        or DEFAULT_RERANK_API_MODEL
    ).strip()
    local_model = str(
        getattr(reranker, "model_name_or_path", None)
        or (getattr(rag, "rerank_model_name_or_path", None) if rag is not None else None)
        or kwargs.get("rerank_model_name_or_path")
        or DEFAULT_RERANK_MODEL_NAME
    ).strip()
    base_url = str(
        getattr(reranker, "api_base_url", None)
        or rerank_cfg.get("api_base_url")
        or kwargs.get("rerank_api_base_url")
        or DEFAULT_RERANK_API_BASE_URL
    ).strip()
    timeout = int(
        getattr(reranker, "api_timeout", None)
        or rerank_cfg.get("api_timeout")
        or kwargs.get("rerank_api_timeout")
        or DEFAULT_RERANK_API_TIMEOUT
    )

    return {
        "rerank_provider": provider,
        "rerank_api_model": api_model,
        "rerank_model_name": local_model,
        "rerank_api_base_url": base_url,
        "rerank_api_timeout": timeout,
    }


def _serialize_rerank_profile(
    profile: dict[str, Any], active_id: str | None
) -> dict[str, Any]:
    api_key = str(profile.get("rerank_api_key") or "").strip()
    return {
        "id": profile["id"],
        "name": profile.get("name") or default_model_profile_name("rerank", profile),
        "rerank_provider": profile.get("rerank_provider", "api"),
        "rerank_api_model": profile.get("rerank_api_model", DEFAULT_RERANK_API_MODEL),
        "rerank_model_name": profile.get("rerank_model_name", DEFAULT_RERANK_MODEL_NAME),
        "rerank_api_base_url": profile.get("rerank_api_base_url", DEFAULT_RERANK_API_BASE_URL),
        "rerank_api_timeout": int(
            profile.get("rerank_api_timeout") or DEFAULT_RERANK_API_TIMEOUT
        ),
        "api_key_masked": mask_api_key(api_key),
        "has_api_key": bool(api_key),
        "is_active": profile["id"] == active_id,
    }


def read_rerank_settings(context) -> dict[str, Any]:
    """返回脱敏后的重排模型设置与运行状态。"""
    values = _current_rerank_values(context)
    api_key = _current_rerank_api_key(context)
    state = load_model_state()
    persisted = bool(state["rerank"])
    active_id = state.get("rerank_active_id")
    profiles = [
        _serialize_rerank_profile(item, active_id)
        for item in (state.get("rerank_profiles") or [])
    ]

    env_names = []
    if _env_value(*RERANK_API_KEY_ENV_NAMES):
        env_names.append("API Key")
    if _env_value("CHATSR_RERANK_API_BASE_URL"):
        env_names.append("Base URL")
    if _env_value("CHATSR_RERANK_API_MODEL", "CHATSR_RERANK_MODEL"):
        env_names.append("模型名")
    if _env_value("CHATSR_RERANK_PROVIDER"):
        env_names.append("后端类型")

    return {
        **values,
        "api_key_masked": mask_api_key(api_key),
        "has_api_key": bool(api_key),
        "environment_overrides": env_names,
        "model_loaded": _runtime_rag(context) is not None,
        "settings_persisted": persisted,
        "settings_updated_at": _settings_mtime_ms() if (persisted or profiles) else None,
        "profiles": profiles,
        "active_profile_id": active_id,
        "profile_count": len(profiles),
    }


def _normalize_rerank_payload(
    context,
    payload: dict[str, Any],
    *,
    allow_fallback_key: bool = True,
) -> dict[str, Any]:
    raw_provider = str(payload.get("rerank_provider") or "api").strip().lower()
    if raw_provider in _API_RERANK_PROVIDERS:
        provider = "api"
    elif raw_provider in {"none", "off", "disabled"}:
        provider = "none"
    elif raw_provider == "local":
        provider = "local"
    else:
        raise LlmSettingsError("重排后端类型只支持 api、local 或 none")

    try:
        timeout = int(payload.get("rerank_api_timeout") or DEFAULT_RERANK_API_TIMEOUT)
    except (TypeError, ValueError) as exc:
        raise LlmSettingsError("超时时间必须是整数秒") from exc
    if timeout < 5 or timeout > 300:
        raise LlmSettingsError("超时时间需在 5–300 秒之间")

    api_model = str(payload.get("rerank_api_model") or "").strip()
    local_model = str(payload.get("rerank_model_name") or DEFAULT_RERANK_MODEL_NAME).strip()
    base_url = str(payload.get("rerank_api_base_url") or DEFAULT_RERANK_API_BASE_URL).strip()
    api_key = str(payload.get("rerank_api_key") or "").strip()

    if provider == "api":
        if not api_model:
            raise LlmSettingsError("请填写重排 API 模型名")
        base_url = _validate_base_url(base_url)
        if not api_key and allow_fallback_key:
            api_key = _current_rerank_api_key(context) or _current_embedding_api_key(context)
        if not api_key:
            raise LlmSettingsError("Rerank API Key 不能为空")
    elif provider == "local":
        if not local_model:
            raise LlmSettingsError("请填写本地重排模型路径")

    return {
        "rerank_provider": provider,
        "rerank_api_model": api_model or DEFAULT_RERANK_API_MODEL,
        "rerank_model_name": local_model or DEFAULT_RERANK_MODEL_NAME,
        "rerank_api_base_url": base_url,
        "rerank_api_key": api_key,
        "rerank_api_timeout": timeout,
    }


def _apply_rerank_runtime(context, settings: dict[str, Any]) -> bool:
    rag = _runtime_rag(context)
    if rag is None:
        return False

    with context.rag_lock:
        hr = getattr(rag, "hierarchical_retriever", None)
        retriever = getattr(hr, "retriever", None) if hr is not None else None
        if retriever is None:
            return False

        old_cfg = dict(getattr(retriever, "rerank_config", None) or {})
        device = str(getattr(retriever, "device", None) or getattr(rag, "device", "cpu"))
        batch_size = int(old_cfg.get("batch_size") or DEFAULT_RERANK_BATCH_SIZE)
        use_fp16 = bool(old_cfg.get("use_fp16", True))
        fallback_local = bool(old_cfg.get("fallback_local", True))

        if settings["rerank_provider"] == "none":
            new_reranker = None
        else:
            new_reranker = ResultReranker(
                model_name_or_path=settings["rerank_model_name"],
                device=device,
                config=getattr(retriever, "config", None),
                provider=settings["rerank_provider"],
                api_base_url=settings["rerank_api_base_url"],
                api_key=settings["rerank_api_key"],
                api_model=settings["rerank_api_model"],
                api_timeout=settings["rerank_api_timeout"],
                batch_size=batch_size,
                use_fp16=use_fp16,
                fallback_local=fallback_local,
            )

        new_cfg = {
            **old_cfg,
            "provider": settings["rerank_provider"],
            "api_base_url": settings["rerank_api_base_url"],
            "api_key": settings["rerank_api_key"],
            "api_model": settings["rerank_api_model"],
            "api_timeout": settings["rerank_api_timeout"],
        }

        retriever.reranker = new_reranker
        retriever.rerank_config = new_cfg
        if hr is not None:
            hr.rerank_model_name_or_path = settings["rerank_model_name"]
            hr.rerank_config = dict(new_cfg)
        rag.rerank_model_name_or_path = settings["rerank_model_name"]
        rag.rerank_config = dict(new_cfg)

        context.config.model_init_kwargs.update(
            {
                "rerank_provider": settings["rerank_provider"],
                "rerank_model_name_or_path": settings["rerank_model_name"],
                "rerank_api_base_url": settings["rerank_api_base_url"],
                "rerank_api_key": settings["rerank_api_key"],
                "rerank_api_model": settings["rerank_api_model"],
                "rerank_api_timeout": settings["rerank_api_timeout"],
            }
        )
    return True


def update_rerank_settings(context, payload: dict[str, Any]) -> dict[str, Any]:
    """校验、持久化并按需热应用重排模型设置（支持多配置档案）。"""
    with MODEL_SETTINGS_LOCK:
        state = load_model_state()
        raw_profile_id = str(payload.get("profile_id") or "").strip()
        existing_profile = (
            find_model_profile(state, "rerank", raw_profile_id) if raw_profile_id else None
        )
        if raw_profile_id and existing_profile is None:
            raise LlmSettingsError("要编辑的重排模型配置不存在")

        enriched_payload = dict(payload)
        if (
            existing_profile is not None
            and not str(enriched_payload.get("rerank_api_key") or "").strip()
            and existing_profile.get("rerank_api_key")
        ):
            target_url = str(enriched_payload.get("rerank_api_base_url") or "").strip()
            profile_url = str(existing_profile.get("rerank_api_base_url") or "").strip()
            if not target_url or not profile_url or _url_origin(target_url) == _url_origin(profile_url):
                enriched_payload["rerank_api_key"] = existing_profile["rerank_api_key"]

        settings = _normalize_rerank_payload(context, enriched_payload)
        should_apply = bool(payload.get("apply", True))
        profile_id = existing_profile["id"] if existing_profile else new_model_profile_id("rerank")
        profile_name = (
            str(payload.get("profile_name") or "").strip()[:60]
            or (existing_profile.get("name") if existing_profile else "")
            or default_model_profile_name("rerank", settings)
        )
        profile_entry = {"id": profile_id, "name": profile_name, **settings}

        applied = False
        if should_apply:
            try:
                applied = _apply_rerank_runtime(context, settings)
            except Exception as exc:
                logger.warning(f"应用重排模型设置失败: {exc}")
                raise LlmSettingsError(
                    f"应用重排模型失败: {_safe_error(exc, settings['rerank_api_key'])}"
                ) from exc

        profiles = [
            item
            for item in (state.get("rerank_profiles") or [])
            if item.get("id") != profile_id
        ]
        profiles.insert(0, profile_entry)
        state["rerank_profiles"] = profiles
        if should_apply:
            state["rerank"] = settings
            state["rerank_active_id"] = profile_id

        try:
            save_model_state(state)
        except OSError as exc:
            raise LlmSettingsError(
                f"保存重排模型设置失败: {_safe_error(exc, settings['rerank_api_key'])}"
            ) from exc

        result = read_rerank_settings(context)
        if not should_apply:
            message = f"已保存重排配置「{profile_name}」（未立即应用）"
        elif applied:
            message = (
                f"已应用「{profile_name}」（禁用重排）并立即生效"
                if settings["rerank_provider"] == "none"
                else f"重排配置「{profile_name}」已保存并立即生效"
            )
        else:
            message = f"重排配置「{profile_name}」已保存，服务加载后生效"

        return {
            **result,
            "applied": applied,
            "saved_profile_id": profile_id,
            "message": message,
        }


def apply_rerank_profile(context, profile_id: str) -> dict[str, Any]:
    """把指定重排模型配置档案热应用到当前运行时。"""
    with MODEL_SETTINGS_LOCK:
        state = load_model_state()
        profile = find_model_profile(state, "rerank", profile_id)
        if profile is None:
            raise LlmSettingsError("找不到指定的重排模型配置")
        settings = _normalize_rerank_payload(context, profile)
        applied = _apply_rerank_runtime(context, settings)
        state["rerank"] = settings
        state["rerank_active_id"] = profile["id"]
        try:
            save_model_state(state)
        except OSError as exc:
            raise LlmSettingsError(
                f"保存重排模型设置失败: {_safe_error(exc, settings['rerank_api_key'])}"
            ) from exc
        result = read_rerank_settings(context)
        name = profile.get("name") or profile["id"]
        if applied:
            message = (
                f"已切换到「{name}」（禁用重排）并立即生效"
                if settings["rerank_provider"] == "none"
                else f"已切换到重排配置「{name}」并立即生效"
            )
        else:
            message = f"已设为默认重排配置「{name}」，服务加载后生效"
        return {
            **result,
            "applied": applied,
            "saved_profile_id": profile["id"],
            "message": message,
        }


def delete_rerank_profile(context, profile_id: str) -> dict[str, Any]:
    """删除指定重排模型配置档案，不强制切换当前运行时。"""
    with MODEL_SETTINGS_LOCK:
        state = load_model_state()
        target = str(profile_id or "").strip()
        profiles = list(state.get("rerank_profiles") or [])
        removed = next((item for item in profiles if item.get("id") == target), None)
        if removed is None:
            raise LlmSettingsError("找不到要删除的重排模型配置")
        state["rerank_profiles"] = [item for item in profiles if item.get("id") != target]
        if state.get("rerank_active_id") == target:
            state["rerank_active_id"] = None
        try:
            save_model_state(state)
        except OSError as exc:
            raise LlmSettingsError(f"删除重排模型配置失败: {exc}") from exc
        result = read_rerank_settings(context)
        return {
            **result,
            "applied": False,
            "saved_profile_id": None,
            "message": f"已删除重排配置「{removed.get('name') or target}」",
        }


def test_rerank_connection(context, payload: dict[str, Any]) -> dict[str, Any]:
    """使用提交的 Rerank API 配置发起一次极短重排请求，验证连通性。"""
    raw_provider = str(payload.get("rerank_provider") or "api").strip().lower()
    if raw_provider not in _API_RERANK_PROVIDERS:
        raise LlmSettingsError("连接测试仅适用于 API 模式的重排模型")

    target_base_url = _validate_base_url(str(payload.get("rerank_api_base_url") or ""))
    expected_base_url = _current_rerank_values(context).get("rerank_api_base_url", "")
    emb_base_url = _current_embedding_values(context).get("embedding_api_base_url", "")
    same_origin = _url_origin(target_base_url) in {
        _url_origin(expected_base_url),
        _url_origin(emb_base_url),
    }
    explicit_key = str(payload.get("rerank_api_key") or "").strip()
    if not explicit_key and not same_origin:
        raise LlmSettingsError("更换 Base URL 测试连接时请显式填写 API Key，避免将现有密钥发送到未知地址")

    settings = _normalize_rerank_payload(context, payload, allow_fallback_key=same_origin)
    started = time.perf_counter()
    try:
        reranker = ResultReranker(
            provider="api",
            api_base_url=settings["rerank_api_base_url"],
            api_key=settings["rerank_api_key"],
            api_model=settings["rerank_api_model"],
            api_timeout=settings["rerank_api_timeout"],
            fallback_local=False,
        )
        scores = reranker._score_with_api(
            "transformer self-attention mechanism",
            [
                "The Transformer architecture relies entirely on self-attention.",
                "Tomorrow will be sunny with light winds.",
            ],
        )
    except Exception as exc:
        return {
            "ok": False,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "message": f"连接失败：{_safe_error(exc, settings['rerank_api_key'])}",
        }
    top_score = f"{scores[0]:.3f}" if scores else "—"
    return {
        "ok": True,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "message": f"连接成功，相关性评分示例：{top_score}",
    }
