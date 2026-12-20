from __future__ import annotations

from types import SimpleNamespace

from app.api.routes.chat_routes import _is_single_paper_pronoun_followup
from app.services.chat_service import _filter_reference_images
from app.services.research_agent import UnifiedResearchAgent


def test_research_agent_search_corpus_passes_intent_and_balances_selected_papers():
    calls: list[tuple[set[str] | None, str | None]] = []

    class _FakeRetriever:
        def get_paper_catalog(self):
            return [
                {"doc_hash": "h_react", "title": "ReAct", "file_name": "react.pdf", "year": "2023"},
                {"doc_hash": "h_selfrag", "title": "Self-RAG", "file_name": "selfrag.pdf", "year": "2023"},
            ]

        def retrieve_child_candidates(self, *, query, topn, allowed_doc_hashes=None, intent=None):
            calls.append((set(allowed_doc_hashes) if allowed_doc_hashes else None, intent))
            if allowed_doc_hashes == {"h_react"}:
                return [
                    SimpleNamespace(
                        page_content="ReAct interleaves reasoning and acting.",
                        metadata={"doc_hash": "h_react", "title": "ReAct", "page": 5, "section_title": "Method"},
                    )
                ]
            if allowed_doc_hashes == {"h_selfrag"}:
                return [
                    SimpleNamespace(
                        page_content="Self-RAG uses reflection tokens.",
                        metadata={"doc_hash": "h_selfrag", "title": "Self-RAG", "page": 3, "section_title": "Approach"},
                    )
                ]
            return []

    agent = UnifiedResearchAgent(
        _FakeRetriever(),
        llm=None,
        selected_doc_hashes=["h_react", "h_selfrag"],
    )
    text, _ = agent._tool_search_corpus({"query": "hallucination reduction", "top_k": 4})

    assert all(intent == "fact_qa" for _, intent in calls)
    assert ({"h_react"}, "fact_qa") in calls
    assert ({"h_selfrag"}, "fact_qa") in calls
    assert "ReAct" in text
    assert "Self-RAG" in text


def test_single_paper_pronoun_followup_detection():
    session_with_history = {
        "messages": [{"role": "user", "content": "哪篇论文讲了残差连接的改进？"}],
        "meta": {"memory": {"active_papers": [{"doc_hash": "h1", "title": "Attention Residuals"}]}},
    }
    assert _is_single_paper_pronoun_followup("它相比标准 ResNet 在实验上有哪些主要提升？", session_with_history) is True
    assert _is_single_paper_pronoun_followup("该方法相比基线有什么优势？", session_with_history) is True
    assert _is_single_paper_pronoun_followup("对比 Self-RAG 和 ReAct 的差异", session_with_history) is False
    assert _is_single_paper_pronoun_followup("它相比标准 ResNet 有哪些提升？", {"messages": [], "meta": {}}) is False


def test_filter_reference_images_drops_unrelated_papers_and_abstained():
    sources = [
        {"doc_hash": "hash_transformer", "doc_title": "Attention Is All You Need"},
    ]
    images = [
        {"url": "/api/kb/figures/hash_transformer/p003_01.png", "doc_title": "Attention Is All You Need"},
        {"url": "/api/kb/figures/hash_gpt3/p015_09.png", "doc_title": "Language Models are Few-Shot Learners"},
    ]
    kept = _filter_reference_images(images, sources, abstained=False)
    assert len(kept) == 1
    assert kept[0]["doc_title"] == "Attention Is All You Need"

    assert _filter_reference_images(images, sources, abstained=True) == []


def test_chat_service_aborts_immediately_on_fatal_llm_failure(tmp_path):
    import json
    import threading

    from app.services.chat_service import ChatService
    from app.services.session_store import SessionStore

    store = SessionStore(tmp_path / "sessions")
    service = ChatService(store)
    sessions = {}
    lock = threading.Lock()
    predict_called = False

    class _FakeModel:
        def predict_stream(self, *_args, **_kwargs):
            nonlocal predict_called
            predict_called = True
            yield "should not fallback"

    def _run_fatal_target(mode_id: str, **kwargs):
        frames = list(
            service.stream_events(
                model=_FakeModel(),
                sessions=sessions,
                session_lock=lock,
                background_tasks=SimpleNamespace(add_task=lambda *a, **kw: None),
                session_id="s-fatal",
                message="test",
                max_length=512,
                context_len=2048,
                temperature=0.2,
                kb_retrieval_enabled=True,
                mode_id=mode_id,
                **kwargs,
            )
        )
        payloads = [
            json.loads(line[6:].strip())
            for line in frames
            if isinstance(line, str) and line.startswith("data: ")
        ]
        assert any(p.get("type") == "error" for p in payloads)
        assert not predict_called

    def _fatal_research(*_a, **_kw):
        raise RuntimeError("Error code: 402 - Insufficient Balance")
        yield {}

    def _fatal_reading(*_a, **_kw):
        raise ValueError("LLM_FATAL: API 余额不足")

    def _fatal_comparison():
        raise RuntimeError("Error code: 401 - invalid api key")
        yield {}

    _run_fatal_target("research", research_target=_fatal_research)
    _run_fatal_target("reading", reading_target=_fatal_reading)
    _run_fatal_target("comparison", comparison_target=_fatal_comparison)
