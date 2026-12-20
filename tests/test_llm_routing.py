from __future__ import annotations

from app.core.intent_classifier import _build_hint, classify_intent
from app.core.mode_registry import ModeContext, default_mode_registry
from app.services.chat_service import ChatService


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeLLM:
    def __init__(self, content: str) -> None:
        self.content = content
        self.last_messages = None

    def bind(self, **kwargs):  # noqa: ARG002
        return self

    def invoke(self, messages):
        self.last_messages = messages
        return _FakeResponse(self.content)


def test_deep_mode_with_llm_kb_qa_does_not_hijack_to_reading():
    spec = default_mode_registry.resolve(
        ModeContext(
            message="哪篇文章讲了react",
            kb_retrieval_enabled=True,
            selected_count=0,
            deep_mode=True,
            llm_intent="kb_qa",
        )
    )
    assert spec.mode_id == "kb_qa"


def test_deep_mode_with_llm_reading_routes_to_reading_even_without_selection():
    spec = default_mode_registry.resolve(
        ModeContext(
            message="帮我精读一下 ReAct 这篇论文",
            kb_retrieval_enabled=True,
            selected_count=0,
            deep_mode=True,
            llm_intent="reading",
        )
    )
    assert spec.mode_id == "reading"


def test_fallback_without_llm_only_routes_reading_when_single_paper_selected():
    unselected = default_mode_registry.resolve(
        ModeContext(
            message="哪篇文章讲了react",
            kb_retrieval_enabled=True,
            selected_count=0,
            deep_mode=True,
            llm_intent=None,
        )
    )
    assert unselected.mode_id == "kb_qa"

    selected_one = default_mode_registry.resolve(
        ModeContext(
            message="详细推导这篇文章的方法",
            kb_retrieval_enabled=True,
            selected_count=1,
            deep_mode=True,
            llm_intent=None,
        )
    )
    assert selected_one.mode_id == "reading"


def test_intent_classifier_hint_no_longer_biases_deep_mode_to_reading():
    hint = _build_hint(
        has_attachment=False,
        selected_count=0,
        kb_retrieval_enabled=True,
        deep_mode=True,
        compare_mode=False,
    )
    assert "深度精读" not in hint
    assert "深度推导" in hint

    fake_llm = _FakeLLM(
        '{"intent": "kb_qa", "confidence": 0.94, "reason": "用户在查询哪篇论文提出或讲解了 ReAct"}'
    )
    result = classify_intent(
        fake_llm,
        "哪篇文章讲了react",
        deep_mode=True,
    )
    assert result is not None
    assert result["intent"] == "kb_qa"
    assert result["confidence"] == 0.94


def test_chat_service_builds_routing_trajectory_step():
    step = ChatService._build_routing_step(
        {"intent": "kb_qa", "confidence": 0.95, "reason": "文献定位查询"}
    )
    assert step is not None
    assert step["kind"] == "intent"
    assert "知识库检索" in step["label"]
    assert "文献定位查询" in step["detail"]
