from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import BackgroundTasks

from app.core.hierarchical_types import FusedResult, RetrievalResult
from app.services.chat_service import ChatService
from app.services.research_agent import UnifiedResearchAgent

DOC_REACT = "a" * 32
DOC_DDPM = "b" * 32


class _FakeRetriever:
    def __init__(self) -> None:
        self.papers = [
            {
                "id": f"{DOC_REACT}_paper",
                "metadata": {
                    "doc_hash": DOC_REACT,
                    "title": "ReAct: Synergizing Reasoning and Acting in Language Models",
                    "file_name": "react.pdf",
                    "year": 2023,
                },
            },
            {
                "id": f"{DOC_DDPM}_paper",
                "metadata": {
                    "doc_hash": DOC_DDPM,
                    "title": "Denoising Diffusion Probabilistic Models",
                    "file_name": "ddpm.pdf",
                    "year": 2020,
                },
            },
        ]
        self.sections_by_doc = {
            DOC_REACT: [
                {
                    "id": f"{DOC_REACT}_sec_1",
                    "document": "ReAct interleaves reasoning traces and task-specific actions.",
                    "metadata": {
                        "doc_hash": DOC_REACT,
                        "section_id": "s1",
                        "section_title": "1 Introduction",
                        "section_number": "1",
                        "page_start": 1,
                        "page_end": 2,
                        "images": json.dumps(
                            [{"url": "/api/corpus/image/react_fig1.png", "caption": "Figure 1", "page": 2}]
                        ),
                    },
                }
            ]
        }
        self.elements_by_doc = {
            DOC_REACT: [
                {
                    "id": f"{DOC_REACT}_tbl_1",
                    "document": "| Method | HotpotQA EM |\n| ReAct | 27.4 |",
                    "metadata": {
                        "doc_hash": DOC_REACT,
                        "element_id": "tbl_1",
                        "element_type": "table",
                        "section_id": "s1",
                        "section_title": "Table 1",
                        "page": 4,
                        "bboxes": [{"page": 4, "l": 10, "t": 20, "r": 100, "b": 80}],
                    },
                }
            ]
        }

    def list_paper_records(self):
        return list(self.papers)

    def list_section_records(self, doc_hash: str):
        return list(self.sections_by_doc.get(doc_hash, []))

    def list_element_records(self, doc_hash: str):
        return list(self.elements_by_doc.get(doc_hash, []))

    def retrieve_child_candidates(self, query: str, topn: int = 6, allowed_doc_hashes=None):  # noqa: ARG002
        return [
            FusedResult(
                result=RetrievalResult(
                    id="c1",
                    content="ReAct proposes interleaving reasoning and acting in LLMs.",
                    score=0.95,
                    level="child",
                    metadata={
                        "doc_hash": DOC_REACT,
                        "title": "ReAct: Synergizing Reasoning and Acting in Language Models",
                        "section_title": "Abstract",
                        "page": 1,
                        "element_type": "text",
                        "bboxes": [{"page": 1, "l": 1, "t": 2, "r": 3, "b": 4}],
                    },
                ),
                fused_score=0.95,
                source_scores={"dense": 0.95},
            )
        ]


class _ScriptedLLM:
    def __init__(self, responses: list[str], stream_chunks: list[str] | None = None) -> None:
        self._responses = list(responses)
        self._stream_chunks = stream_chunks
        self.invoked_messages = []
        self.stream_messages = None

    def bind(self, **kwargs):  # noqa: ARG002
        return self

    def invoke(self, messages):
        self.invoked_messages.append(messages)
        content = self._responses.pop(0) if self._responses else '{"action": "answer"}'
        return SimpleNamespace(content=content)

    def stream(self, messages):
        self.stream_messages = messages
        if self._stream_chunks is None:
            return
        for chunk in self._stream_chunks:
            yield SimpleNamespace(content=chunk)


def test_unified_research_agent_locate_paper_in_one_step():
    llm = _ScriptedLLM(
        [
            json.dumps(
                {
                    "action": "tools",
                    "thought": "先查文献目录定位 ReAct 论文",
                    "calls": [{"tool": "list_papers", "args": {"keyword": "react"}}],
                }
            ),
            json.dumps(
                {
                    "action": "tools",
                    "thought": "检索核心片段作为引用依据",
                    "calls": [{"tool": "search_corpus", "args": {"query": "ReAct", "paper_id": "P1"}}],
                }
            ),
            json.dumps({"action": "answer", "thought": "已定位论文与依据"}),
        ],
        stream_chunks=["讲 ReAct 的论文是 ", "《ReAct: Synergizing Reasoning and Acting in Language Models》[1]。"],
    )
    retriever = _FakeRetriever()
    retriever.sections_by_doc[DOC_REACT].append(
        {
            "id": f"{DOC_REACT}_s2",
            "document": "Method details.",
            "metadata": {
                "doc_hash": DOC_REACT,
                "section_id": "s2",
                "section_title": "2 Method",
                "section_number": "2",
                "start_page": 2,
                "end_page": 3,
            },
        }
    )
    agent = UnifiedResearchAgent(retriever, llm)
    events = list(agent.stream_run("哪篇文章讲了react"))

    deltas = "".join(ev["content"] for ev in events if ev.get("type") == "delta")
    done = next(ev for ev in events if ev.get("type") == "done")
    assert "ReAct: Synergizing Reasoning and Acting in Language Models" in deltas
    assert "贡献与主张" not in deltas
    assert len(done["sources"]) == 1
    assert done["sources"][0]["doc_hash"] == DOC_REACT
    assert any("浏览文献目录" in step["label"] for step in done["trajectory"])


def test_unified_research_agent_reads_outline_section_and_table():
    llm = _ScriptedLLM(
        [
            json.dumps(
                {
                    "action": "tools",
                    "thought": "查看目录",
                    "calls": [{"tool": "get_paper_outline", "args": {"paper_id": "P1"}}],
                }
            ),
            json.dumps(
                {
                    "action": "tools",
                    "thought": "读取第1节与实验表",
                    "calls": [
                        {"tool": "read_sections", "args": {"paper_id": "P1", "section_ids": ["s1"]}},
                        {"tool": "read_table", "args": {"paper_id": "P1", "element_id": "tbl_1"}},
                    ],
                }
            ),
            json.dumps({"action": "answer", "thought": "证据充足"}),
        ],
        stream_chunks=["ReAct 在第 1 节提出推理与行动交替 [1]，表 1 显示 HotpotQA EM 为 27.4 [2]。"],
    )
    retriever = _FakeRetriever()
    retriever.sections_by_doc[DOC_REACT].append(
        {
            "id": f"{DOC_REACT}_s2",
            "document": "Method details.",
            "metadata": {
                "doc_hash": DOC_REACT,
                "section_id": "s2",
                "section_title": "2 Method",
                "section_number": "2",
                "start_page": 2,
                "end_page": 3,
            },
        }
    )
    agent = UnifiedResearchAgent(retriever, llm)
    events = list(agent.stream_run("精读 ReAct 的第 1 节和表 1"))
    done = next(ev for ev in events if ev.get("type") == "done")

    assert len(done["sources"]) == 2
    assert done["sources"][1]["element_type"] == "table"
    assert done["sources"][1]["bboxes"]
    assert len(done["images"]) == 1
    assert done["images"][0]["url"] == "/api/corpus/image/react_fig1.png"


def test_unified_research_agent_direct_answer_and_skill_prompt():
    llm = _ScriptedLLM(
        [json.dumps({"action": "answer", "thought": "无需查库，直接作答"})],
        stream_chunks=["你好！我可以帮你检索、精读或对比文献。"],
    )
    retriever = _FakeRetriever()
    retriever.sections_by_doc[DOC_REACT].append(
        {
            "id": f"{DOC_REACT}_s2",
            "document": "Method details.",
            "metadata": {
                "doc_hash": DOC_REACT,
                "section_id": "s2",
                "section_title": "2 Method",
                "section_number": "2",
                "start_page": 2,
                "end_page": 3,
            },
        }
    )
    agent = UnifiedResearchAgent(retriever, llm)
    events = list(agent.stream_run("你好", skill_prompt="请保持学术精炼风格"))
    done = next(ev for ev in events if ev.get("type") == "done")

    assert done["sources"] == []
    assert "请保持学术精炼风格" in llm.stream_messages[0].content


def test_chat_service_research_mode_falls_back_cleanly_on_early_error():
    store = MagicMock()
    store.ensure_session.return_value = {"history": [], "summary": "", "meta": {}}
    store.store_chat_turn.return_value = []
    service = ChatService(store)

    def fake_predict_stream(*args, **kwargs):  # noqa: ARG001
        yield "回退常规检索答案"
        yield {
            "history": [],
            "history_summary": "",
            "sources": [],
            "images": [],
            "retrieval_trail": {"intent": "fact_qa", "strategy_id": "fact_lookup"},
        }

    model = SimpleNamespace(
        query_expander=SimpleNamespace(plan_query=lambda *a, **kw: {"intent": "fact_qa", "queries": ["q"]}),
        query_expansion=True,
        predict_stream=fake_predict_stream,
    )

    def failing_research(_msg, **_kw):
        if False:
            yield {}
        raise RuntimeError("research unavailable")

    events = list(
        service.stream_events(
            model=model,
            sessions={},
            session_lock=threading.Lock(),
            background_tasks=BackgroundTasks(),
            message="测试回退",
            session_id="s-fallback",
            max_length=512,
            context_len=2048,
            temperature=0.1,
            research_target=failing_research,
            mode_id="research",
        )
    )
    payloads = [json.loads(line.removeprefix("data: ").strip()) for line in events if line.startswith("data: ")]
    done = next(p for p in payloads if p.get("type") == "done")
    assert done["mode_id"] == "kb_qa"
    assert any(p.get("type") == "delta" and "回退常规检索答案" in p.get("content", "") for p in payloads)


def test_unified_research_agent_open_paper_emits_ui_actions():
    llm = _ScriptedLLM(
        [
            json.dumps(
                {
                    "action": "tools",
                    "thought": "同时打开 ReAct 和 CoT 两篇论文的预览标签页",
                    "calls": [
                        {"tool": "open_paper", "args": {"paper_id": "react", "section_query": "Method"}},
                        {"tool": "open_paper", "args": {"paper_id": "P2", "page": 3}},
                    ],
                }
            ),
            json.dumps({"action": "answer", "thought": "已打开指定论文"}),
        ],
        stream_chunks=["已在右侧为你打开两篇论文的原文预览。"],
    )
    retriever = _FakeRetriever()
    retriever.sections_by_doc[DOC_REACT].append(
        {
            "id": f"{DOC_REACT}_s2",
            "document": "Method details.",
            "metadata": {
                "doc_hash": DOC_REACT,
                "section_id": "s2",
                "section_title": "2 Method",
                "section_number": "2",
                "start_page": 2,
                "end_page": 3,
            },
        }
    )
    agent = UnifiedResearchAgent(retriever, llm)
    events = list(agent.stream_run("帮我打开 ReAct 和 CoT 两篇论文"))

    ui_actions = [ev for ev in events if ev.get("type") == "ui_action"]
    assert len(ui_actions) == 2
    assert ui_actions[0]["action"] == "open_paper"
    assert ui_actions[0]["payload"]["doc_hash"] == DOC_REACT
    assert ui_actions[0]["payload"]["page"] == 2
    assert ui_actions[0]["payload"]["section_title"] == "2 Method"

    assert ui_actions[1]["action"] == "open_paper"
    assert ui_actions[1]["payload"]["doc_hash"] == DOC_DDPM
    assert ui_actions[1]["payload"]["page"] == 3
