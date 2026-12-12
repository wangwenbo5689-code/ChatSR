"""科研技能（Skill）注册表：扫描 skills/*/SKILL.md 并提供只读查询与静态提示词拼接。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

_DEFAULT_SKILLS_DIR = Path(__file__).resolve().parents[2] / "skills"


@dataclass(frozen=True)
class SkillSpec:
    skill_id: str
    name: str
    short_label: str
    description: str
    recommended_modes: tuple[str, ...]
    temperature_hint: float | None
    prompt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.skill_id,
            "name": self.name,
            "short_label": self.short_label,
            "description": self.description,
            "recommended_modes": list(self.recommended_modes),
            "temperature_hint": self.temperature_hint,
        }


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


class SkillRegistry:
    def __init__(self, skills_dir: Path | None = None):
        self.skills_dir = Path(skills_dir) if skills_dir else _DEFAULT_SKILLS_DIR
        self._skills: dict[str, SkillSpec] = {}
        self.reload()

    def reload(self) -> None:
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
                )
        self._skills = loaded

    def get(self, skill_id: str | None) -> SkillSpec | None:
        key = str(skill_id or "").strip()
        if not key:
            return None
        return self._skills.get(key)

    def list_skills(self) -> list[dict[str, Any]]:
        return [spec.to_dict() for spec in self._skills.values()]


default_skill_registry = SkillRegistry()


def append_skill_prompt(base_prompt: str, skill_prompt: str | None) -> str:
    """将激活的科研技能指令安全追加到静态系统提示词末尾。"""
    clean_skill = str(skill_prompt or "").strip()
    if not clean_skill:
        return base_prompt
    return f"{base_prompt}\n\n【当前激活科研技能】\n{clean_skill}"
