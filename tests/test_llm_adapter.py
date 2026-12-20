from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core import llm_factory
from app.core.llm_adapter import (
    DuplicateAdapterError,
    LlmAdapterRegistry,
    LlmSpec,
    build_default_llm_registry,
)
from app.services import llm_settings_service


def test_llm_adapter_registry_register_duplicate_and_dispose():
    registry = LlmAdapterRegistry()

    class _CustomAdapter:
        adapter_id = "custom_echo"
        label = "Custom"
        description = "test"
        protocols = ("custom",)

        def supports(self, spec: LlmSpec) -> bool:
            return spec.normalized_type == "custom"

        def create(self, spec: LlmSpec):
            return SimpleNamespace(model=spec.gen_model_name_or_path)

    dispose = registry.register_adapter(_CustomAdapter())
    assert len(registry.list_adapters()) == 1

    with pytest.raises(DuplicateAdapterError):
        registry.register_adapter(_CustomAdapter())

    created = registry.create_chat_model(
        LlmSpec(gen_model_type="custom", gen_model_name_or_path="echo-v1")
    )
    assert created.model == "echo-v1"

    dispose()
    assert registry.list_adapters() == []


def test_default_llm_registry_resolves_builtin_adapters(monkeypatch):
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        llm_factory,
        "_create_ollama_llm",
        lambda **kw: calls.append(("ollama", kw["model_name"])) or SimpleNamespace(kind="ollama"),
    )
    monkeypatch.setattr(
        llm_factory,
        "_create_openai_llm",
        lambda **kw: calls.append(("openai", kw["model_name"])) or SimpleNamespace(kind="openai"),
    )
    monkeypatch.setattr(
        llm_factory,
        "_create_anthropic_llm",
        lambda **kw: calls.append(("anthropic", kw["model_name"]))
        or SimpleNamespace(kind="anthropic"),
    )

    reg = build_default_llm_registry()
    assert reg.resolve(LlmSpec("ollama", "qwen2.5")).adapter_id == "ollama"
    assert reg.resolve(LlmSpec("deepseek", "deepseek-chat")).adapter_id == "deepseek"
    assert (
        reg.resolve(LlmSpec("api", "claude-3-7-sonnet", api_protocol="anthropic")).adapter_id
        == "anthropic"
    )
    assert (
        reg.resolve(
            LlmSpec("openai-compatible", "gpt-4o", api_base_url="https://api.openai.com/v1")
        ).adapter_id
        == "openai"
    )

    reg.create_chat_model(LlmSpec("deepseek", "deepseek-reasoner"))
    reg.create_chat_model(LlmSpec("api", "claude-sonnet", api_protocol="anthropic"))
    reg.create_chat_model(LlmSpec("ollama", "llama3"))
    assert calls == [
        ("openai", "deepseek-reasoner"),
        ("anthropic", "claude-sonnet"),
        ("ollama", "llama3"),
    ]


def test_list_available_llm_models_and_resolve_profile(monkeypatch):
    fake_state = {
        "active_id": "p1",
        "active": {},
        "profiles": [
            {
                "id": "p1",
                "name": "DeepSeek Chat",
                "gen_model_type": "deepseek",
                "gen_model_name": "deepseek-chat",
                "api_protocol": "openai",
                "api_base_url": "https://api.deepseek.com",
                "api_key": "sk-secret-1",
                "api_timeout": 120,
                "api_version": "",
                "ollama_host": "",
            },
            {
                "id": "p2",
                "name": "Claude Sonnet",
                "gen_model_type": "api",
                "gen_model_name": "claude-3-7-sonnet",
                "api_protocol": "anthropic",
                "api_base_url": "https://api.anthropic.com",
                "api_key": "sk-secret-2",
                "api_timeout": 120,
                "api_version": "2023-06-01",
                "ollama_host": "",
            },
        ],
    }
    monkeypatch.setattr(llm_settings_service, "load_llm_state", lambda: fake_state)
    monkeypatch.setattr(
        llm_settings_service,
        "_current_values",
        lambda _ctx: {
            "gen_model_type": "deepseek",
            "gen_model_name": "deepseek-chat",
            "api_protocol": "openai",
            "api_base_url": "https://api.deepseek.com",
        },
    )
    monkeypatch.setattr(
        llm_settings_service,
        "_create_llm_from_settings",
        lambda s, **_kw: SimpleNamespace(model_name=s["gen_model_name"]),
    )
    llm_settings_service._clear_profile_llm_cache()

    default_llm = SimpleNamespace(model_name="default-deepseek")
    ctx = SimpleNamespace(
        model=SimpleNamespace(llm=default_llm),
        config=SimpleNamespace(model_init_kwargs={}),
    )

    catalog = llm_settings_service.list_available_llm_models(ctx)
    assert catalog["active_profile_id"] == "p1"
    assert len(catalog["models"]) == 2
    assert catalog["models"][0]["adapter_id"] == "deepseek"
    assert catalog["models"][1]["adapter_id"] == "anthropic"
    assert "api_key" not in catalog["models"][0]

    resolved_default, _ = llm_settings_service.resolve_llm_for_profile(ctx, "p1")
    assert resolved_default is default_llm

    resolved_p2, name_p2 = llm_settings_service.resolve_llm_for_profile(ctx, "p2")
    assert resolved_p2.model_name == "claude-3-7-sonnet"
    assert name_p2 == "claude-3-7-sonnet"


def test_deepseek_adapter_forwards_thinking_and_reasoning_effort(monkeypatch):
    captured: list[dict] = []
    monkeypatch.setattr(
        llm_factory,
        "_create_openai_llm",
        lambda **kw: captured.append(kw) or SimpleNamespace(**kw),
    )

    reg = build_default_llm_registry()
    reg.create_chat_model(
        LlmSpec(
            "deepseek",
            "deepseek-flash",
            api_base_url="https://api.deepseek.com",
            api_key="sk-test",
            thinking_enabled=True,
            reasoning_effort="high",
        )
    )
    assert len(captured) == 1
    assert captured[0]["model_name"] == "deepseek-flash"
    assert captured[0]["extra_body"] == {
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
    }

    fake_state = {"active_id": "p1", "active": {}, "profiles": []}
    monkeypatch.setattr(llm_settings_service, "load_llm_state", lambda: fake_state)
    monkeypatch.setattr(
        llm_settings_service,
        "_current_values",
        lambda _ctx: {
            "gen_model_type": "deepseek",
            "gen_model_name": "deepseek-chat",
            "api_protocol": "openai",
            "api_base_url": "https://api.deepseek.com",
            "api_timeout": 120,
            "api_version": "",
            "ollama_host": "",
        },
    )
    monkeypatch.setattr(llm_settings_service, "_current_api_key", lambda _ctx: "sk-test")
    llm_settings_service._clear_profile_llm_cache()

    ctx = SimpleNamespace(
        model=SimpleNamespace(llm=SimpleNamespace(model_name="deepseek-chat")),
        config=SimpleNamespace(model_init_kwargs={}),
    )
    override, resolved_name = llm_settings_service.resolve_llm_for_profile(
        ctx,
        "__default__",
        model_name="deepseek-flash",
        thinking_enabled=True,
        reasoning_effort="high",
    )
    assert resolved_name == "deepseek-flash"
    assert override.model_name == "deepseek-flash"
    assert override.extra_body == {
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
    }


def test_deepseek_presets_include_v4_pro_and_merge_remote_models():
    reg = build_default_llm_registry()
    presets = reg.preset_models_for("deepseek")
    by_id = {item["id"]: item for item in presets}
    assert "deepseek-v4-pro" in by_id
    assert "deepseek-reasoner" not in by_id
    assert by_id["deepseek-v4-pro"]["supports_thinking"] is True
    assert by_id["deepseek-v4-pro"]["supports_reasoning_effort"] is True

    merged = llm_settings_service._merge_preset_and_remote_models(
        "deepseek",
        presets,
        ["deepseek-v4-pro", "deepseek-v4-lite", "deepseek-coder", "deepseek-reasoner"],
    )
    merged_by_id = {item["id"]: item for item in merged}
    assert "deepseek-reasoner" not in merged_by_id
    assert len([item for item in merged if item["id"] == "deepseek-v4-pro"]) == 1
    assert merged_by_id["deepseek-v4-lite"]["supports_thinking"] is True
    assert merged_by_id["deepseek-v4-lite"]["supports_reasoning_effort"] is True
    assert merged_by_id["deepseek-coder"]["supports_thinking"] is True
    assert merged_by_id["deepseek-coder"]["supports_reasoning_effort"] is False
