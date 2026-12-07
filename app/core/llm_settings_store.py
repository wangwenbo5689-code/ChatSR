"""
LLM API 运行时设置持久化

页面保存的配置按“配置档案”独立存放，同时记录最后一次应用到运行时的快照：
- profiles：用户保存的全部配置，每条含 id、名称和 LLM 字段
- active：最后一次应用（或旧版单配置）的扁平 LLM 字段
- active_id：最后一次应用对应的 profile id

启动时只把 active 合并到 config.ini 之上，未应用的 profile 不会改变启动模型。
"""

import json
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from loguru import logger

from app.core.config_loader import PROJECT_ROOT

SETTINGS_DIR = PROJECT_ROOT / "data" / "settings"
SETTINGS_PATH = SETTINGS_DIR / "llm.json"
SETTINGS_LOCK = threading.RLock()

STATE_VERSION = 2
LEGACY_PROFILE_ID = "legacy-default"

# 仅允许持久化这些键，避免页面请求写入无关的运行时参数。
PERSISTED_KEYS = {
    "gen_model_type",
    "gen_model_name",
    "api_protocol",
    "api_base_url",
    "api_key",
    "api_timeout",
    "api_version",
    "ollama_host",
}

_MODEL_TYPE_LABELS = {
    "deepseek": "DeepSeek",
    "openai-compatible": "OpenAI 兼容",
    "openai_api": "OpenAI 兼容",
    "api": "Anthropic",
    "ollama": "Ollama",
}


def new_profile_id() -> str:
    return f"llm-{uuid.uuid4().hex[:10]}"


def _empty_state() -> dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "active_id": None,
        "active": {},
        "profiles": [],
    }


def _filter_settings(settings: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in settings.items() if key in PERSISTED_KEYS}


def default_profile_name(settings: dict[str, Any]) -> str:
    model_type = str(settings.get("gen_model_type") or "").strip().lower()
    label = _MODEL_TYPE_LABELS.get(model_type, model_type or "LLM")
    model = str(settings.get("gen_model_name") or "未命名模型").strip()
    return f"{label} · {model}"[:60]


def _normalize_profile(raw: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    fields = _filter_settings(raw)
    if not fields:
        return None
    profile_id = str(raw.get("id") or "").strip() or new_profile_id()
    name = str(raw.get("name") or "").strip()[:60] or default_profile_name(fields)
    return {"id": profile_id, "name": name, **fields}


def _load_json() -> dict[str, Any] | None:
    path = SETTINGS_PATH
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning(f"读取 LLM 设置失败，忽略本地覆盖: {exc}")
        return None
    return payload if isinstance(payload, dict) else None


def load_llm_state() -> dict[str, Any]:
    """读取配置档案状态；文件缺失或损坏时返回空状态。"""
    payload = _load_json()
    if payload is None:
        return _empty_state()

    has_state_shape = (
        "profiles" in payload or "active" in payload or payload.get("version") == STATE_VERSION
    )
    if not has_state_shape:
        # 兼容旧版单配置扁平文件：迁移为一条档案。
        active = _filter_settings(payload)
        if not active:
            return _empty_state()
        profile = {
            "id": LEGACY_PROFILE_ID,
            "name": default_profile_name(active),
            **active,
        }
        return {
            "version": STATE_VERSION,
            "active_id": LEGACY_PROFILE_ID,
            "active": active,
            "profiles": [profile],
        }

    profiles: list[dict[str, Any]] = []
    for raw in payload.get("profiles") or []:
        profile = _normalize_profile(raw)
        if profile is not None:
            profiles.append(profile)

    active = _filter_settings(payload.get("active") or {})
    active_id = str(payload.get("active_id") or "").strip() or None
    if active_id and not any(profile["id"] == active_id for profile in profiles):
        active_id = None
    if not active and active_id:
        matched = next(profile for profile in profiles if profile["id"] == active_id)
        active = {key: matched[key] for key in PERSISTED_KEYS if key in matched}

    return {
        "version": STATE_VERSION,
        "active_id": active_id,
        "active": active,
        "profiles": profiles,
    }


def _write_state(payload: dict[str, Any]) -> Path:
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=SETTINGS_DIR,
            prefix=".llm-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_path, SETTINGS_PATH)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
    return SETTINGS_PATH


def save_llm_state(state: dict[str, Any]) -> Path:
    """规范化后原子写入配置档案状态。"""
    profiles: list[dict[str, Any]] = []
    for raw in state.get("profiles") or []:
        profile = _normalize_profile(raw)
        if profile is not None:
            profiles.append(profile)

    active = _filter_settings(state.get("active") or {})
    active_id = str(state.get("active_id") or "").strip() or None
    if active_id and not any(profile["id"] == active_id for profile in profiles):
        active_id = None

    payload = {
        "version": STATE_VERSION,
        "active_id": active_id,
        "active": active,
        "profiles": profiles,
    }
    return _write_state(payload)


def load_llm_settings() -> dict[str, Any]:
    """返回启动合并用的生效配置（仅 active 快照）。"""
    return load_llm_state()["active"]


def save_llm_settings(settings: dict[str, Any]) -> Path:
    """兼容旧调用：保存并应用单条配置，同时维护对应档案。"""
    state = load_llm_state()
    active = _filter_settings(settings)
    if not active:
        return save_llm_state(state)

    active_id = state.get("active_id")
    profile = (
        next(
            (item for item in state["profiles"] if item["id"] == active_id),
            None,
        )
        if active_id
        else None
    )
    if profile is None:
        profile = {"id": new_profile_id(), "name": default_profile_name(active)}
        state["profiles"].append(profile)
        active_id = profile["id"]
    profile.update(active)
    state["active"] = active
    state["active_id"] = active_id
    return save_llm_state(state)


def merge_llm_settings(config: dict[str, Any]) -> dict[str, Any]:
    """把本地页面设置覆盖到 config.ini 解析结果上。"""
    return {**config, **load_llm_settings()}
