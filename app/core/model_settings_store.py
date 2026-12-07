"""
嵌入模型 / 重排模型运行时设置持久化

页面保存的 Embedding 与 Rerank 配置写入 data/settings/models.json：
{
  "version": 1,
  "embedding": {...},   # embedding_* 扁平字段
  "rerank": {...}       # rerank_* 扁平字段
}

启动时合并到 config.ini 之上（优先级：命令行 > 环境变量 > 页面设置 > config.ini > 内置默认）。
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
MODEL_SETTINGS_PATH = SETTINGS_DIR / "models.json"
MODEL_SETTINGS_LOCK = threading.RLock()

STATE_VERSION = 2
LEGACY_EMBEDDING_PROFILE_ID = "emb-default"
LEGACY_RERANK_PROFILE_ID = "rrk-default"

EMBEDDING_KEYS = (
    "embedding_provider",
    "embedding_model_name",
    "embedding_api_base_url",
    "embedding_api_key",
    "embedding_api_timeout",
    "embedding_batch_size",
)

RERANK_KEYS = (
    "rerank_provider",
    "rerank_model_name",
    "rerank_api_model",
    "rerank_api_base_url",
    "rerank_api_key",
    "rerank_api_timeout",
)

SECTION_KEYS: dict[str, tuple[str, ...]] = {
    "embedding": EMBEDDING_KEYS,
    "rerank": RERANK_KEYS,
}


def new_model_profile_id(section: str) -> str:
    prefix = "emb" if section == "embedding" else "rrk"
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def default_model_profile_name(section: str, fields: dict[str, Any]) -> str:
    if section == "embedding":
        provider = str(fields.get("embedding_provider") or "api").strip().lower()
        model = str(fields.get("embedding_model_name") or "未命名嵌入模型").strip()
        label = "本地" if provider == "local" else "API"
        return f"{label} · {model}"[:60]
    provider = str(fields.get("rerank_provider") or "api").strip().lower()
    if provider == "none":
        return "禁用重排"
    if provider == "local":
        model = str(fields.get("rerank_model_name") or "本地重排").strip()
        return f"本地 · {model}"[:60]
    model = str(fields.get("rerank_api_model") or "未命名重排模型").strip()
    return f"API · {model}"[:60]


def _empty_state() -> dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "embedding": {},
        "embedding_active_id": None,
        "embedding_profiles": [],
        "rerank": {},
        "rerank_active_id": None,
        "rerank_profiles": [],
    }


def _filter(section: str, values: Any) -> dict[str, Any]:
    if not isinstance(values, dict):
        return {}
    allowed = SECTION_KEYS[section]
    return {
        key: value
        for key, value in values.items()
        if key in allowed and value is not None and value != ""
    }


def _normalize_profile(section: str, raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    fields = _filter(section, raw)
    if not fields:
        return None
    profile_id = str(raw.get("id") or "").strip() or new_model_profile_id(section)
    name = str(raw.get("name") or "").strip()[:60] or default_model_profile_name(section, fields)
    return {"id": profile_id, "name": name, **fields}


def find_model_profile(
    state: dict[str, Any], section: str, profile_id: str
) -> dict[str, Any] | None:
    target = str(profile_id or "").strip()
    if not target:
        return None
    for profile in state.get(f"{section}_profiles") or []:
        if profile.get("id") == target:
            return profile
    return None


def _load_section_profiles(
    payload: dict[str, Any], section: str, active: dict[str, Any]
) -> tuple[list[dict[str, Any]], str | None]:
    raw_profiles = payload.get(f"{section}_profiles")
    profiles: list[dict[str, Any]] = []
    seen: set[str] = set()
    if isinstance(raw_profiles, list):
        for item in raw_profiles:
            norm = _normalize_profile(section, item)
            if norm and norm["id"] not in seen:
                seen.add(norm["id"])
                profiles.append(norm)
    active_id = str(payload.get(f"{section}_active_id") or "").strip() or None
    if not profiles and active:
        legacy_id = (
            LEGACY_EMBEDDING_PROFILE_ID if section == "embedding" else LEGACY_RERANK_PROFILE_ID
        )
        profiles = [
            {
                "id": legacy_id,
                "name": default_model_profile_name(section, active),
                **active,
            }
        ]
        active_id = legacy_id
    elif active_id and not any(p["id"] == active_id for p in profiles):
        active_id = None
    return profiles, active_id


def load_model_state() -> dict[str, Any]:
    """读取嵌入 / 重排配置；文件缺失或损坏时返回空状态，并自动兼容 v1 单配置。"""
    path = MODEL_SETTINGS_PATH
    if not path.is_file():
        return _empty_state()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning(f"读取模型设置失败，忽略本地覆盖: {exc}")
        return _empty_state()
    if not isinstance(payload, dict):
        return _empty_state()
    emb_active = _filter("embedding", payload.get("embedding"))
    rerank_active = _filter("rerank", payload.get("rerank"))
    emb_profiles, emb_active_id = _load_section_profiles(payload, "embedding", emb_active)
    rerank_profiles, rerank_active_id = _load_section_profiles(payload, "rerank", rerank_active)
    return {
        "version": STATE_VERSION,
        "embedding": emb_active,
        "embedding_active_id": emb_active_id,
        "embedding_profiles": emb_profiles,
        "rerank": rerank_active,
        "rerank_active_id": rerank_active_id,
        "rerank_profiles": rerank_profiles,
    }


def save_model_state(state: dict[str, Any]) -> Path:
    """规范化后原子写入。"""
    emb_active = _filter("embedding", state.get("embedding"))
    rerank_active = _filter("rerank", state.get("rerank"))
    emb_profiles, emb_active_id = _load_section_profiles(state, "embedding", emb_active)
    rerank_profiles, rerank_active_id = _load_section_profiles(state, "rerank", rerank_active)
    payload = {
        "version": STATE_VERSION,
        "embedding": emb_active,
        "embedding_active_id": emb_active_id,
        "embedding_profiles": emb_profiles,
        "rerank": rerank_active,
        "rerank_active_id": rerank_active_id,
        "rerank_profiles": rerank_profiles,
    }
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=SETTINGS_DIR,
            prefix=".models-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_path, MODEL_SETTINGS_PATH)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
    return MODEL_SETTINGS_PATH


def merge_model_settings(config: dict[str, Any]) -> dict[str, Any]:
    """把页面保存的嵌入 / 重排设置覆盖到 config.ini 解析结果上。"""
    state = load_model_state()
    return {**config, **state["embedding"], **state["rerank"]}
