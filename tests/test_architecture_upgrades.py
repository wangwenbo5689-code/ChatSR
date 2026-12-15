from __future__ import annotations

import json
import threading
import time

from fastapi import BackgroundTasks

from app.core.rag_config import (
    DoclingConfig,
    EmbeddingConfig,
    HistoryConfig,
    LlmConfig,
    RagConfig,
    RerankConfig,
)
from app.services.chat_service import ChatService
from app.services.session_store import SessionStore
from app.services.upload_job_manager import BufferedUpload, UploadJobManager


def test_upload_job_manager_runs_and_evicts_oldest_finished() -> None:
    manager = UploadJobManager(max_jobs=2)

    class FakeCorpusService:
        def ingest_uploads(self, **kwargs):
            return {"added": len(kwargs["files"]), "skipped_duplicate": 0}

    class FakeKbService:
        def __init__(self):
            self.invalidated = 0

        def invalidate_storage_cache(self):
            self.invalidated += 1

    corpus = FakeCorpusService()
    kb_service = FakeKbService()
    lock = threading.RLock()
    job_ids: list[str] = []
    for idx in range(3):
        started = manager.start_job(
            corpus_service=corpus,
            kb_service=kb_service,
            model=object(),
            rag_lock=lock,
            buffered=[BufferedUpload(filename=f"doc_{idx}.pdf", data=b"%PDF-1.4")],
        )
        assert started["ok"] is True
        job_ids.append(started["job_id"])
        for _ in range(50):
            snapshot = manager.get_job(started["job_id"])
            if snapshot and snapshot["status"] in {"done", "error"}:
                break
            time.sleep(0.01)

    assert manager.get_job(job_ids[0]) is None
    latest = manager.get_job(job_ids[-1])
    assert latest is not None
    assert latest["status"] == "done"
    assert latest["added"] == 1
    assert kb_service.invalidated == 3


def test_rag_config_to_init_kwargs_maps_nested_sections() -> None:
    cfg = RagConfig(
        chunk_size=640,
        chunk_overlap=96,
        llm=LlmConfig(
            generate_model_type="openai",
            generate_model_name_or_path="gpt-4o-mini",
            api_base_url="https://example.invalid/v1",
            api_key="sk-test",
            api_timeout=45,
        ),
        embedding=EmbeddingConfig(
            embedding_provider="api",
            embedding_model_name_or_path="text-embedding-3-small",
            embedding_batch_size=8,
        ),
        rerank=RerankConfig(
            rerank_provider="local",
            rerank_model_name_or_path="BAAI/bge-reranker-base",
            rerank_fallback_local=False,
        ),
        docling=DoclingConfig(
            docling_use_ocr=False,
            docling_table_structure=True,
            docling_formula_enrichment=False,
        ),
        history=HistoryConfig(
            history_summary_turns=8,
            history_keep_last_turns=3,
        ),
    )
    kwargs = cfg.to_init_kwargs()
    assert kwargs["chunk_size"] == 640
    assert kwargs["chunk_overlap"] == 96
    assert kwargs["generate_model_type"] == "openai"
    assert kwargs["generate_model_name_or_path"] == "gpt-4o-mini"
    assert kwargs["api_base_url"] == "https://example.invalid/v1"
    assert kwargs["api_key"] == "sk-test"
    assert kwargs["api_timeout"] == 45
    assert kwargs["embedding_provider"] == "api"
    assert kwargs["embedding_model_name_or_path"] == "text-embedding-3-small"
    assert kwargs["embedding_batch_size"] == 8
    assert kwargs["rerank_provider"] == "local"
    assert kwargs["rerank_model_name_or_path"] == "BAAI/bge-reranker-base"
    assert kwargs["rerank_fallback_local"] is False
    assert kwargs["docling_use_ocr"] is False
    assert kwargs["docling_table_structure"] is True
    assert kwargs["docling_formula_enrichment"] is False
    assert kwargs["history_summary_turns"] == 8
    assert kwargs["history_keep_last_turns"] == 3


def test_session_cache_evicts_lru_and_reloads_from_sqlite(tmp_path) -> None:
    store = SessionStore(tmp_path / "sessions.db")
    cache = store.create_cache(max_entries=2)

    for idx in range(3):
        sid = f"s-{idx}"
        session = store.ensure_session(cache, sid)
        session["title"] = f"Title {idx}"
        session["history"] = [[f"Q{idx}", f"A{idx}"]]
        store.save_session(sid, session)

    assert len(cache) == 3
    assert set(cache.keys()) == {"s-0", "s-1", "s-2"}
    reloaded = store.get_session("s-0")
    assert reloaded is not None
    assert reloaded["title"] == "Title 0"
    assert cache["s-0"]["history"] == [["Q0", "A0"]]

    listed = store.list_sessions(cache)
    assert {item["id"] for item in listed} == {"s-0", "s-1", "s-2"}


def test_session_summaries_filter_by_owner_and_cache_delitem_removes_row(tmp_path) -> None:
    store = SessionStore(tmp_path / "sessions.db")
    cache = store.create_cache(max_entries=8)

    def _seed(sid: str, owner: str, title: str) -> None:
        store.ensure_session(cache, sid, user_id=owner)
        store.save_session(
            sid,
            {
                "title": title,
                "user_id": owner,
                "history": [["q", "a"]],
            },
        )

    _seed("s-a", "user-a", "甲会话")
    _seed("s-b", "user-b", "乙会话")

    a_items = store.list_session_summaries("user-a")
    assert [item["id"] for item in a_items] == ["s-a"]
    b_items = store.list_session_summaries("user-b")
    assert [item["id"] for item in b_items] == ["s-b"]
    all_items = store.list_session_summaries()
    assert {item["id"] for item in all_items} == {"s-a", "s-b"}

    # 缓存删除同步删除 SQLite 行，不再留孤儿记录
    del cache["s-a"]
    assert store.get_session_row("s-a") is None
    assert store.get_session_row("s-b") is not None


def test_chat_service_dual_kb_sources_unifies_and_indexes_personal_hits() -> None:
    existing = [
        {"index": 1, "source": "paper.pdf", "doc_title": "Paper A", "text": "lit 1"},
        {"index": 3, "source": "paper.pdf", "doc_title": "Paper A", "text": "lit 2"},
    ]
    personal_hits = [
        {
            "doc_title": "我的实验笔记",
            "heading_path": "超参记录",
            "category": "实验记录",
            "text": "学习率 3e-4 效果最好",
        }
    ]
    merged = ChatService._build_dual_kb_sources(existing, personal_hits)
    assert len(existing) == 2
    assert len(merged) == 3
    assert merged[2]["index"] == 4
    assert merged[2]["source"] == "personal_kb"
    assert merged[2]["doc_title"] == "我的实验笔记"
    assert merged[2]["section_title"] == "实验记录 · 超参记录"
    assert merged[2]["text"] == "学习率 3e-4 效果最好"


def test_chat_service_dual_kb_stream_includes_personal_sources_and_trajectory(tmp_path) -> None:
    store = SessionStore(tmp_path / "chat.db")
    sessions = store.create_cache(max_entries=16)
    service = ChatService(store)

    class FakeExpander:
        def plan_and_gate(self, message, **kwargs):
            return {"use_kb": True, "intent": "fact_qa", "queries": ["test query"]}

    class FakeModel:
        query_expansion = True
        query_expander = FakeExpander()

        def predict_stream(self, message, **kwargs):
            assert "个人知识库补充参考" in (kwargs.get("memory_block") or "")
            yield "融合回答"
            yield {
                "history": [[message, "融合回答"]],
                "history_summary": "",
                "sources": [
                    {
                        "index": 1,
                        "source": "paper.pdf",
                        "doc_title": "Paper A",
                        "section_title": "Method",
                        "text": "literature snippet",
                    }
                ],
                "images": [],
                "abstained": False,
                "abstain_reason": "",
            }

    class FakePersonalKb:
        def search(self, model, query, top_k=3):
            return [
                {
                    "doc_title": "读书笔记",
                    "heading_path": "核心结论",
                    "category": "笔记",
                    "text": "个人笔记片段",
                }
            ]

    events = list(
        service.stream_events(
            model=FakeModel(),
            sessions=sessions,
            session_lock=threading.RLock(),
            background_tasks=BackgroundTasks(),
            message="结合我的笔记总结方法",
            session_id="dual-1",
            max_length=512,
            context_len=4096,
            temperature=0.2,
            kb_source="both",
            personal_kb_service=FakePersonalKb(),
        )
    )
    parsed = [json.loads(item[6:].strip()) for item in events if item.startswith("data: ")]
    done = next(ev for ev in parsed if ev.get("type") == "done")
    assert [s["source"] for s in done["sources"]] == ["paper.pdf", "personal_kb"]
    assert done["sources"][1]["index"] == 2
    assert any(step.get("label") == "个人知识库补充检索" for step in done["trajectory"])


def test_api_embedding_function_supports_chromadb_embed_query() -> None:
    from app.core.chroma_similarity import ApiEmbeddingFunction

    fn = ApiEmbeddingFunction(model_name="BAAI/bge-m3", api_key="sk-test")
    captured: list[list[str]] = []

    def fake_encode(texts: list[str]) -> list[list[float]]:
        captured.append(texts)
        return [[0.1, 0.2] for _ in texts]

    fn._encode_batch_resilient = fake_encode  # type: ignore[method-assign]
    assert fn.embed_query(["hello"]) == [[0.1, 0.2]]
    assert fn.embed_query("world") == [[0.1, 0.2]]
    assert captured == [["hello"], ["world"]]
