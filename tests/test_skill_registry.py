from __future__ import annotations

import pytest

from app.core.skill_registry import SkillRegistry


def test_skill_registry_crud_and_enable_toggle(tmp_path):
    registry = SkillRegistry(skills_dir=tmp_path)
    assert registry.list_skills() == []

    created = registry.save_skill(
        skill_id="paper-summary",
        name="论文精简摘要",
        short_label="摘要",
        description="用三句话概括论文核心贡献",
        recommended_modes=["kb_qa", "reading"],
        temperature_hint=0.2,
        prompt="请用三句话总结这篇论文的方法、实验与结论。",
        enabled=True,
    )
    assert created.skill_id == "paper-summary"
    assert created.enabled is True
    assert (tmp_path / "paper-summary" / "SKILL.md").is_file()

    listed = registry.list_skills(include_prompt=True)
    assert len(listed) == 1
    assert listed[0]["id"] == "paper-summary"
    assert "三句话总结" in listed[0]["prompt"]

    disabled = registry.set_enabled("paper-summary", False)
    assert disabled.enabled is False
    assert registry.get("paper-summary") is None
    assert registry.get("paper-summary", only_enabled=False) is not None
    assert registry.list_skills() == []
    assert len(registry.list_skills(include_disabled=True)) == 1

    assert registry.delete_skill("paper-summary") is True
    assert not (tmp_path / "paper-summary" / "SKILL.md").exists()
    assert registry.delete_skill("paper-summary") is False


def test_skill_registry_rejects_invalid_id(tmp_path):
    registry = SkillRegistry(skills_dir=tmp_path)
    with pytest.raises(ValueError):
        registry.save_skill(skill_id="../escape", name="bad", prompt="bad")
    with pytest.raises(ValueError):
        registry.save_skill(skill_id="bad id!", name="bad", prompt="bad")
