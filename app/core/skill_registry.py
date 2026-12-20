"""科研技能（Skill）注册表：扫描 skills/*/SKILL.md 并支持读写、启停与静态提示词拼接。"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_DEFAULT_SKILLS_DIR = Path(__file__).resolve().parents[2] / "skills"
_BUILTIN_SKILL_IDS = frozenset(
    {
        "academic-polish",
        "ccf-paper-reviewer",
        "related-work-writer",
        "research-idea-gap",
    }
)
_SKILL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,48}$")


@dataclass(frozen=True)
class SkillSpec:
    skill_id: str
    name: str
    short_label: str
    description: str
    recommended_modes: tuple[str, ...]
    temperature_hint: float | None
    prompt: str
    enabled: bool = True
    is_builtin: bool = False

    def to_dict(self, *, include_prompt: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.skill_id,
            "name": self.name,
            "short_label": self.short_label,
            "description": self.description,
            "recommended_modes": list(self.recommended_modes),
            "temperature_hint": self.temperature_hint,
            "enabled": self.enabled,
            "is_builtin": self.is_builtin,
        }
        if include_prompt:
            payload["prompt"] = self.prompt
        return payload


def _parse_bool(raw: Any, default: bool = True) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None or raw == "":
        return default
    val = str(raw).strip().lower()
    if val in {"false", "0", "no", "off"}:
        return False
    if val in {"true", "1", "yes", "on"}:
        return True
    return default


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    text = str(raw or "").lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, text.strip()
    lines = text.splitlines()
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text.strip()

    meta: dict[str, Any] = {}
    current_list_key: str | None = None
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key:
            meta.setdefault(current_list_key, []).append(stripped[2:].strip())
            continue
        current_list_key = None
        if ":" in stripped:
            key, val = stripped.split(":", 1)
            key = key.strip()
            val = val.strip()
            if not val:
                meta[key] = []
                current_list_key = key
            else:
                meta[key] = val.strip("\"'")
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _yaml_scalar(value: str) -> str:
    text = str(value or "").replace("\r", " ").replace("\n", " ").strip()
    if not text:
        return '""'
    if any(ch in text for ch in (":", "#", '"', "'", "[", "]", "{", "}")):
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _format_skill_markdown(
    *,
    skill_id: str,
    name: str,
    short_label: str,
    description: str,
    recommended_modes: list[str],
    temperature_hint: float | None,
    prompt: str,
    enabled: bool,
) -> str:
    lines = [
        "---",
        f"id: {skill_id}",
        f"name: {_yaml_scalar(name)}",
        f"short_label: {_yaml_scalar(short_label or name)}",
        f"description: {_yaml_scalar(description)}",
        f"enabled: {'true' if enabled else 'false'}",
    ]
    if recommended_modes:
        lines.append("recommended_modes:")
        for mode in recommended_modes:
            lines.append(f"  - {mode}")
    if temperature_hint is not None:
        lines.append(f"temperature_hint: {temperature_hint}")
    lines.append("---")
    lines.append(prompt.strip())
    return "\n".join(lines) + "\n"


def _validate_skill_id(skill_id: str) -> str:
    cleaned = str(skill_id or "").strip().lower()
    if not _SKILL_ID_RE.match(cleaned):
        raise ValueError("技能 ID 需为 2-49 位小写字母、数字、连字符或下划线，且以字母或数字开头")
    return cleaned


class SkillRegistry:
    def __init__(self, skills_dir: Path | None = None):
        self.skills_dir = Path(skills_dir) if skills_dir else _DEFAULT_SKILLS_DIR
        self._lock = threading.RLock()
        self._skills: dict[str, SkillSpec] = {}
        self.reload()

    def reload(self) -> None:
        with self._lock:
            loaded: dict[str, SkillSpec] = {}
            if self.skills_dir.is_dir():
                for skill_file in sorted(self.skills_dir.glob("*/SKILL.md")):
                    try:
                        raw = skill_file.read_text(encoding="utf-8")
                    except OSError:
                        continue
                    meta, body = _parse_frontmatter(raw)
                    if not body:
                        continue
                    skill_id = str(meta.get("id") or skill_file.parent.name).strip()
                    if not skill_id:
                        continue
                    temp_hint: float | None = None
                    if meta.get("temperature_hint") not in (None, ""):
                        try:
                            temp_hint = float(meta["temperature_hint"])
                        except (TypeError, ValueError):
                            temp_hint = None
                    rec_modes = meta.get("recommended_modes")
                    modes_tuple = (
                        tuple(str(m).strip() for m in rec_modes if str(m).strip())
                        if isinstance(rec_modes, list)
                        else ()
                    )
                    loaded[skill_id] = SkillSpec(
                        skill_id=skill_id,
                        name=str(meta.get("name") or skill_id),
                        short_label=str(meta.get("short_label") or meta.get("name") or skill_id),
                        description=str(meta.get("description") or ""),
                        recommended_modes=modes_tuple,
                        temperature_hint=temp_hint,
                        prompt=body,
                        enabled=_parse_bool(meta.get("enabled"), default=True),
                        is_builtin=skill_id in _BUILTIN_SKILL_IDS,
                    )
            self._skills = loaded

    def get(self, skill_id: str | None, *, only_enabled: bool = True) -> SkillSpec | None:
        key = str(skill_id or "").strip()
        if not key:
            return None
        with self._lock:
            spec = self._skills.get(key)
            if spec is None:
                return None
            if only_enabled and not spec.enabled:
                return None
            return spec

    def list_skills(
        self,
        *,
        include_prompt: bool = False,
        include_disabled: bool = False,
    ) -> list[dict[str, Any]]:
        with self._lock:
            return [
                spec.to_dict(include_prompt=include_prompt)
                for spec in self._skills.values()
                if include_disabled or spec.enabled
            ]

    def save_skill(
        self,
        *,
        skill_id: str,
        name: str,
        short_label: str = "",
        description: str = "",
        recommended_modes: list[str] | None = None,
        temperature_hint: float | None = None,
        prompt: str,
        enabled: bool = True,
    ) -> SkillSpec:
        clean_id = _validate_skill_id(skill_id)
        clean_name = str(name or "").strip()
        clean_prompt = str(prompt or "").strip()
        if not clean_name:
            raise ValueError("技能名称不能为空")
        if not clean_prompt:
            raise ValueError("技能提示词内容不能为空")

        clean_short = str(short_label or "").strip() or clean_name[:12]
        clean_desc = str(description or "").strip()
        clean_modes = [str(m).strip() for m in (recommended_modes or []) if str(m).strip()]

        with self._lock:
            target_dir = self.skills_dir / clean_id
            target_dir.mkdir(parents=True, exist_ok=True)
            content = _format_skill_markdown(
                skill_id=clean_id,
                name=clean_name,
                short_label=clean_short,
                description=clean_desc,
                recommended_modes=clean_modes,
                temperature_hint=temperature_hint,
                prompt=clean_prompt,
                enabled=bool(enabled),
            )
            (target_dir / "SKILL.md").write_text(content, encoding="utf-8")
            self.reload()
            saved = self.get(clean_id, only_enabled=False)
            assert saved is not None
            return saved

    def set_enabled(self, skill_id: str, enabled: bool) -> SkillSpec:
        clean_id = _validate_skill_id(skill_id)
        with self._lock:
            existing = self.get(clean_id, only_enabled=False)
            if existing is None:
                raise KeyError(f"技能不存在: {clean_id}")
            return self.save_skill(
                skill_id=existing.skill_id,
                name=existing.name,
                short_label=existing.short_label,
                description=existing.description,
                recommended_modes=list(existing.recommended_modes),
                temperature_hint=existing.temperature_hint,
                prompt=existing.prompt,
                enabled=bool(enabled),
            )

    def delete_skill(self, skill_id: str) -> bool:
        clean_id = _validate_skill_id(skill_id)
        with self._lock:
            target_dir = self.skills_dir / clean_id
            skill_file = target_dir / "SKILL.md"
            if not skill_file.is_file() and clean_id not in self._skills:
                return False
            if skill_file.is_file():
                skill_file.unlink()
            try:
                if target_dir.is_dir() and not any(target_dir.iterdir()):
                    target_dir.rmdir()
            except OSError:
                pass
            self.reload()
            return True


default_skill_registry = SkillRegistry()


def append_skill_prompt(base_prompt: str, skill_prompt: str | None) -> str:
    """将激活的科研技能指令安全追加到静态系统提示词末尾。"""
    clean_skill = str(skill_prompt or "").strip()
    if not clean_skill:
        return base_prompt
    return f"{base_prompt}\n\n【当前激活科研技能】\n{clean_skill}"
