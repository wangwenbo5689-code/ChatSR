"""
LLM API 设置服务

职责：
- 从当前 Rag 运行时读取生效中的 LLM 配置（API Key 只返回掩码）
- 管理多条独立保存的配置档案，并支持应用某条档案
- 在不重建检索/embedding 的前提下热替换生成 LLM、Chains 和查询扩展链
"""

import ipaddress
import os
import time
from typing import Any
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage
from loguru import logger

from app.core.chains import Chains
from app.core.llm_factory import create_llm
from app.core.llm_settings_store import (
    PERSISTED_KEYS,
    SETTINGS_LOCK,
    SETTINGS_PATH,
    default_profile_name,
    load_llm_state,
    new_profile_id,
    save_llm_state,
)
from app.core.rag_defaults import (
    API_GENERATE_MODEL_TYPES,
    API_KEY_ENV_NAMES,
    DEFAULT_API_BASE_URL,
    DEFAULT_API_PROTOCOL,
    DEFAULT_API_TIMEOUT,
    DEFAULT_API_VERSION,
    DEFAULT_OLLAMA_HOST,
)

_PROFILE_FIELDS = (
    "gen_model_type",
    "gen_model_name",
    "api_protocol",
    "api_base_url",
    "api_timeout",
    "api_version",
    "ollama_host",
)


class LlmSettingsError(ValueError):
    """页面可展示的配置校验错误。"""


def _env_value(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def _runtime_rag(context) -> Any:
    runtime = getattr(context, "model", None)
    if runtime is None:
        return None
    return getattr(runtime, "rag", runtime)


def _current_api_key(context) -> str:
    rag = _runtime_rag(context)
    if rag is not None:
        key = getattr(rag, "api_key", None)
        if key:
            return str(key)
    key = context.config.model_init_kwargs.get("api_key")
    if key:
        return str(key)
    return _env_value(*API_KEY_ENV_NAMES) or ""


def mask_api_key(api_key: str | None) -> str:
    """生成可展示的掩码，不返回完整密钥。"""
    value = str(api_key or "").strip()
    if not value:
        return ""
    if len(value) <= 8:
        return "****"
    return f"{value[:3]}…{value[-4:]}"


def _current_values(context) -> dict[str, Any]:
    kwargs = context.config.model_init_kwargs
    rag = _runtime_rag(context)
    if rag is not None:
        model_type = getattr(rag, "generate_model_type", None) or kwargs.get(
            "generate_model_type", ""
        )
        if model_type == "ollama":
            model_name = getattr(rag, "ollama_model", None)
        else:
            model_name = getattr(rag, "api_model", None)
        base_url = getattr(rag, "api_base_url", None)
        protocol = getattr(rag, "api_protocol", None)
        timeout = getattr(rag, "api_timeout", None)
        api_version = getattr(rag, "api_version", None)
        ollama_host = getattr(rag, "ollama_host", None)
    else:
        model_type = kwargs.get("generate_model_type", "")
        model_name = kwargs.get("generate_model_name_or_path", "")
        base_url = kwargs.get("api_base_url", "")
        protocol = kwargs.get("api_protocol", "")
        timeout = kwargs.get("api_timeout", DEFAULT_API_TIMEOUT)
        api_version = kwargs.get("api_version", "")
        ollama_host = kwargs.get("ollama_host", "")

    return {
        "gen_model_type": str(model_type or "").strip().lower(),
        "gen_model_name": str(model_name or kwargs.get("generate_model_name_or_path") or ""),
        "api_protocol": str(protocol or DEFAULT_API_PROTOCOL).strip().lower(),
        "api_base_url": str(base_url or DEFAULT_API_BASE_URL),
        "api_timeout": int(timeout or DEFAULT_API_TIMEOUT),
        "api_version": str(api_version or DEFAULT_API_VERSION),
        "ollama_host": str(ollama_host or DEFAULT_OLLAMA_HOST),
    }


def _profile_by_id(state: dict[str, Any], profile_id: str) -> dict[str, Any] | None:
    if not profile_id:
        return None
    return next(
        (profile for profile in state.get("profiles", []) if profile["id"] == profile_id),
        None,
    )


def _profile_settings(profile: dict[str, Any]) -> dict[str, Any]:
    return {key: profile[key] for key in PERSISTED_KEYS if key in profile}


def _public_profile(profile: dict[str, Any], active_id: str | None) -> dict[str, Any]:
    api_key = str(profile.get("api_key") or "")
    public = {key: profile.get(key) for key in _PROFILE_FIELDS}
    return {
        "id": profile["id"],
        "name": profile["name"],
        **public,
        "api_key_masked": mask_api_key(api_key),
        "has_api_key": bool(api_key),
        "is_active": profile["id"] == active_id,
    }


def read_llm_settings(context) -> dict[str, Any]:
    """返回页面所需的脱敏配置、配置档案与运行时状态。"""
    values = _current_values(context)
    api_key = _current_api_key(context)
    state = load_llm_state()
    active_id = state.get("active_id")
    profiles = [_public_profile(profile, active_id) for profile in state["profiles"]]

    env_names = []
    if _env_value(*API_KEY_ENV_NAMES):
        env_names.append("API Key")
    if _env_value("CHATSR_LLM_API_BASE_URL", "DEEPSEEK_BASE_URL", "OPENAI_BASE_URL"):
        env_names.append("Base URL")
    if _env_value("CHATSR_LLM_MODEL", "DEEPSEEK_MODEL"):
        env_names.append("模型名")

    updated_at = None
    if SETTINGS_PATH.is_file():
        try:
            updated_at = int(SETTINGS_PATH.stat().st_mtime * 1000)
        except OSError:
            updated_at = None

    return {
        **values,
        "api_key_masked": mask_api_key(api_key),
        "has_api_key": bool(api_key),
        "api_key_env_override": bool(_env_value(*API_KEY_ENV_NAMES)),
        "environment_overrides": env_names,
        "model_loaded": _runtime_rag(context) is not None,
        "settings_persisted": bool(state["profiles"] or state["active"]),
        "settings_updated_at": updated_at if state["profiles"] or state["active"] else None,
        "profiles": profiles,
        "active_profile_id": active_id,
        "profile_count": len(profiles),
    }


_BLOCKED_METADATA_HOSTS = {
    "metadata.google.internal",
    "metadata",
    "instance-data",
}


def _url_origin(url: str) -> tuple[str, str, int | None]:
    parsed = urlparse(str(url or "").strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else (80 if scheme == "http" else None)
    return scheme, host, port


def _validate_base_url(base_url: str) -> str:
    cleaned = str(base_url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise LlmSettingsError("Base URL 必须是以 http:// 或 https:// 开头的有效地址")
    if parsed.username or parsed.password:
        raise LlmSettingsError("Base URL 不允许包含嵌入凭据")
    host = parsed.hostname.lower().strip(".")
    if host in _BLOCKED_METADATA_HOSTS:
        raise LlmSettingsError("Base URL 指向受限的元数据地址，已拒绝")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return cleaned
    if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        raise LlmSettingsError("Base URL 指向链路本地或保留 IP 地址，已拒绝")
    return cleaned


def _normalized_payload(
    context,
    payload: dict[str, Any],
    fallback_api_key: str | None = None,
    fallback_ollama_host: str | None = None,
    *,
    allow_fallback_key: bool = True,
) -> dict[str, Any]:
    model_type = str(payload.get("gen_model_type") or "").strip().lower()
    if model_type not in API_GENERATE_MODEL_TYPES:
        raise LlmSettingsError("模型类型必须是 OpenAI 兼容或 Anthropic API 类型")

    model_name = str(payload.get("gen_model_name") or "").strip()
    if not model_name:
        raise LlmSettingsError("请填写模型名")

    protocol = str(payload.get("api_protocol") or DEFAULT_API_PROTOCOL).strip().lower()
    if protocol not in {"openai", "anthropic"}:
        raise LlmSettingsError("协议只支持 openai 或 anthropic")

    base_url = _validate_base_url(str(payload.get("api_base_url") or ""))

    try:
        timeout = int(payload.get("api_timeout") or DEFAULT_API_TIMEOUT)
    except (TypeError, ValueError) as exc:
        raise LlmSettingsError("超时时间必须是整数秒") from exc
    if timeout < 5 or timeout > 600:
        raise LlmSettingsError("超时时间需在 5–600 秒之间")

    api_version = str(payload.get("api_version") or DEFAULT_API_VERSION).strip()
    explicit_key = str(payload.get("api_key") or "").strip()
    if explicit_key:
        api_key = explicit_key
    elif allow_fallback_key:
        api_key = str(fallback_api_key or "").strip() or _current_api_key(context)
    else:
        api_key = ""
    if not api_key:
        raise LlmSettingsError("API Key 不能为空")

    return {
        "gen_model_type": model_type,
        "gen_model_name": model_name,
        "api_protocol": protocol,
        "api_base_url": base_url,
        "api_key": api_key,
        "api_timeout": timeout,
        "api_version": api_version,
        "ollama_host": str(
            payload.get("ollama_host") or fallback_ollama_host or DEFAULT_OLLAMA_HOST
        ).strip(),
    }


def _create_llm_from_settings(settings: dict[str, Any]):
    return create_llm(
        gen_model_type=settings["gen_model_type"],
        gen_model_name_or_path=settings["gen_model_name"],
        api_base_url=settings["api_base_url"],
        api_key=settings["api_key"],
        api_protocol=settings["api_protocol"],
        api_timeout=settings["api_timeout"],
        api_version=settings["api_version"],
        ollama_host=settings.get("ollama_host", DEFAULT_OLLAMA_HOST),
    )


def _sync_runtime_llm(context, settings: dict[str, Any]) -> bool:
    rag = _runtime_rag(context)
    if rag is None:
        return False

    new_llm = _create_llm_from_settings(settings)
    new_chains = Chains(new_llm)
    rag.llm = new_llm
    rag.chains = new_chains
    rag.generate_model_type = settings["gen_model_type"]
    rag.use_api = True
    rag.use_ollama = False
    rag.api_model = settings["gen_model_name"]
    rag.api_base_url = settings["api_base_url"]
    rag.api_key = settings["api_key"]
    rag.api_protocol = settings["api_protocol"]
    rag.api_timeout = settings["api_timeout"]
    rag.api_version = settings["api_version"]
    rag.ollama_host = None
    rag.ollama_model = None
    if getattr(rag, "query_expander", None) is not None:
        rag.query_expander.chains = new_chains
    return True


def _apply_settings(context, settings: dict[str, Any]) -> bool:
    with context.rag_lock:
        applied = _sync_runtime_llm(context, settings)
        if applied:
            context.config.model_init_kwargs.update(
                {
                    "generate_model_type": settings["gen_model_type"],
                    "generate_model_name_or_path": settings["gen_model_name"],
                    "api_base_url": settings["api_base_url"],
                    "api_key": settings["api_key"],
                    "api_protocol": settings["api_protocol"],
                    "api_timeout": settings["api_timeout"],
                    "api_version": settings["api_version"],
                    "ollama_host": settings["ollama_host"],
                }
            )
    return applied


def _safe_error(exc: Exception, api_key: str = "") -> str:
    message = str(exc) or exc.__class__.__name__
    if api_key:
        message = message.replace(api_key, "****")
    return message[:300]


def _persist_state(state: dict[str, Any], api_key: str = "") -> None:
    try:
        save_llm_state(state)
    except OSError as exc:
        logger.warning(f"保存 LLM 设置失败: {exc}")
        raise LlmSettingsError(f"保存配置失败: {_safe_error(exc, api_key)}") from exc


def update_llm_settings(context, payload: dict[str, Any]) -> dict[str, Any]:
    """校验并保存一条配置；apply=true 时同时热切换到运行时。"""
    with SETTINGS_LOCK:
        state = load_llm_state()
        profile_id = str(payload.get("profile_id") or "").strip() or None
        existing = _profile_by_id(state, profile_id or "")
        if profile_id and existing is None:
            raise LlmSettingsError("配置不存在，请刷新后重试")

        fallback_key = existing.get("api_key") if existing else _current_api_key(context)
        settings = _normalized_payload(
            context,
            payload,
            fallback_key,
            existing.get("ollama_host") if existing else None,
        )
        requested_name = str(payload.get("profile_name") or "").strip()[:60]
        name = requested_name or (existing["name"] if existing else default_profile_name(settings))
        should_apply = bool(payload.get("apply", True))

        applied = False
        if should_apply:
            try:
                applied = _apply_settings(context, settings)
            except Exception as exc:
                logger.warning(f"应用 LLM 设置失败: {exc}")
                raise LlmSettingsError(
                    f"应用配置失败: {_safe_error(exc, settings['api_key'])}"
                ) from exc

        if existing is None:
            existing = {
                "id": new_profile_id(),
                "name": name,
                **settings,
            }
            state["profiles"].append(existing)
        else:
            existing.update(settings)
            existing["name"] = name

        if should_apply:
            state["active"] = settings
            state["active_id"] = existing["id"]
        elif state.get("active_id") == existing["id"]:
            # 修改了正在使用的配置但未应用，运行快照已与档案不一致。
            state["active_id"] = None

        _persist_state(state, settings["api_key"])

        if not should_apply:
            message = "配置已保存，尚未切换当前运行模型；点击「应用」后生效"
        elif applied:
            message = "已保存并应用到当前服务"
        else:
            message = "已保存，模型加载后生效"
        return {
            **read_llm_settings(context),
            "applied": applied,
            "saved_profile_id": existing["id"],
            "message": message,
        }


def apply_llm_profile(context, profile_id: str) -> dict[str, Any]:
    """把一条已保存配置应用到运行时，并更新启动生效快照。"""
    with SETTINGS_LOCK:
        state = load_llm_state()
        profile = _profile_by_id(state, profile_id)
        if profile is None:
            raise LlmSettingsError("配置不存在，请刷新后重试")

        settings = _normalized_payload(context, profile, profile.get("api_key"))
        try:
            applied = _apply_settings(context, settings)
        except Exception as exc:
            logger.warning(f"应用 LLM 配置失败: {exc}")
            raise LlmSettingsError(
                f"应用配置失败: {_safe_error(exc, settings['api_key'])}"
            ) from exc

        state["active"] = settings
        state["active_id"] = profile["id"]
        _persist_state(state, settings["api_key"])

        return {
            **read_llm_settings(context),
            "applied": applied,
            "saved_profile_id": profile["id"],
            "message": (f"已应用配置「{profile['name']}」" if applied else "已保存，模型加载后生效"),
        }


def delete_llm_profile(context, profile_id: str) -> dict[str, Any]:
    """删除一条已保存配置；若它正在使用，只清掉启动快照，不强行切换运行时。"""
    with SETTINGS_LOCK:
        state = load_llm_state()
        profile = _profile_by_id(state, profile_id)
        if profile is None:
            raise LlmSettingsError("配置不存在，请刷新后重试")

        state["profiles"] = [item for item in state["profiles"] if item["id"] != profile_id]
        if state.get("active_id") == profile_id:
            state["active_id"] = None
            state["active"] = {}

        _persist_state(state)

        return {
            **read_llm_settings(context),
            "applied": False,
            "saved_profile_id": None,
            "message": f"已删除配置「{profile['name']}」；当前运行模型未切换",
        }


def test_llm_connection(context, payload: dict[str, Any]) -> dict[str, Any]:
    """使用提交的配置发起一次极短的真实请求，验证连通性。"""
    with SETTINGS_LOCK:
        state = load_llm_state()
        profile_id = str(payload.get("profile_id") or "").strip() or None
        profile = _profile_by_id(state, profile_id or "")
        if profile_id and profile is None:
            raise LlmSettingsError("配置不存在，请刷新后重试")

    target_base_url = _validate_base_url(str(payload.get("api_base_url") or ""))
    expected_base_url = (
        str(profile.get("api_base_url") or "")
        if profile
        else _current_values(context).get("api_base_url", "")
    )
    same_origin = _url_origin(target_base_url) == _url_origin(expected_base_url)
    explicit_key = str(payload.get("api_key") or "").strip()
    if not explicit_key and not same_origin:
        raise LlmSettingsError("更换 Base URL 测试连接时请显式填写 API Key，避免将现有密钥发送到未知地址")

    settings = _normalized_payload(
        context,
        payload,
        profile.get("api_key") if profile else _current_api_key(context),
        profile.get("ollama_host") if profile else None,
        allow_fallback_key=same_origin,
    )
    started = time.perf_counter()
    try:
        llm = _create_llm_from_settings(settings)
        bound = llm.bind(max_tokens=16, temperature=0.0)
        result = bound.invoke([HumanMessage(content="只回复 OK")])
        content = result.content if hasattr(result, "content") else str(result)
    except Exception as exc:
        return {
            "ok": False,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "message": f"连接失败：{_safe_error(exc, settings['api_key'])}",
        }
    return {
        "ok": True,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "message": f"连接成功，模型返回：{str(content)[:40]}",
    }
