"""个人知识库（结构化分块、独立 SQLite+FTS5+Chroma 存储、问答分流与 MCP 工具）测试。"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import BackgroundTasks

from app.mcp.server import ChatSRMcpServer, _ReaderCache
from app.services.chat_service import ChatService
from app.services.personal_kb_chunker import chunk_personal_document
from app.services.personal_kb_service import PersonalKbService
from app.services.session_store import SessionStore


class PersonalKbChunkerTests(unittest.TestCase):
    def test_heading_breadcrumbs_and_atomic_code_table_blocks(self):
        doc = """# 系统架构

## 缓存策略
采用字节级稳定前缀缓存，命中率可达 90%。

```python
def stable_prefix(sys_prompt: str, tools: list[str]) -> list[str]:
    # very long code block that must stay intact
    return [sys_prompt] + sorted(tools)
```

## 指标对比
| 方案 | 延迟 | 命中率 |
| --- | --- | --- |
| 旧版 | 3.2s | 10% |
| 新版 | 0.9s | 90% |
"""
        chunks = chunk_personal_document(doc, title="设计文档", category="架构笔记", target_chars=180)
        self.assertGreaterEqual(len(chunks), 2)
        paths = [c["heading_path"] for c in chunks]
        self.assertTrue(any("系统架构 > 缓存策略" in p for p in paths))
        self.assertTrue(any("系统架构 > 指标对比" in p for p in paths))
        # 代码块与表格必须保持完整原子性，不被拆断
        code_chunks = [c for c in chunks if "def stable_prefix" in c["text"]]
        self.assertEqual(len(code_chunks), 1)
        self.assertIn("```python", code_chunks[0]["text"])
        self.assertIn("```", code_chunks[0]["text"].split("```python", 1)[1])
        table_chunks = [c for c in chunks if "| 方案 | 延迟 | 命中率 |" in c["text"]]
        self.assertEqual(len(table_chunks), 1)
        self.assertIn("| 新版 | 0.9s | 90% |", table_chunks[0]["text"])
        self.assertIn("【个人资料：设计文档 | 分类：架构笔记", chunks[0]["indexed_text"])


class PersonalKbServiceAndChatTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="chatsr_pkb_")
        self.pkb = PersonalKbService(Path(self._tmp.name) / "personal_kb")
        self.store = SessionStore(str(Path(self._tmp.name) / "sessions.sqlite"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_crud_and_fts_hybrid_search(self):
        created = self.pkb.create_note(
            None,
            title="显存优化实验记录",
            content="# 实验一\n开启 Gradient Checkpointing 后显存从 24GB 降至 11GB。",
            category="实验记录",
            tags=["显存", "优化"],
        )
        doc_id = created["doc_id"]
        self.assertEqual(created["chunk_count"], 1)

        ov = self.pkb.overview(None)
        self.assertEqual(ov["documents"], 1)
        self.assertEqual(ov["chunks"], 1)

        hits = self.pkb.search(None, "Gradient Checkpointing 显存", top_k=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["doc_id"], doc_id)
        self.assertIn("11GB", hits[0]["text"])

        updated = self.pkb.update_document(
            None,
            doc_id,
            content="# 实验一\n开启 Gradient Checkpointing 与 FP16 后显存降至 9GB。",
        )
        self.assertIn("9GB", updated["content"])
        hits2 = self.pkb.search(None, "FP16 显存", top_k=3)
        self.assertIn("9GB", hits2[0]["text"])

        self.assertTrue(self.pkb.delete_document(None, doc_id))
        self.assertEqual(self.pkb.overview(None)["documents"], 0)

    def test_chat_service_personal_and_both_modes(self):
        self.pkb.create_note(
            None,
            title="我的基线记录",
            content="## 实验配置\n本地基线模型在 WMT14 上达到了 29.4 BLEU。",
            category="实验笔记",
        )
        captured: dict = {}

        def fake_stream_gen(**kwargs):
            captured["gen_kwargs"] = kwargs
            yield "根据你的笔记，本地基线达到了 29.4 BLEU [1]。"

        def fake_predict_stream(msg, **kwargs):
            captured["predict_kwargs"] = kwargs
            yield "双库联合回答"
            yield {"history": [], "history_summary": "", "sources": [], "images": []}

        model = SimpleNamespace(
            _generation_service=SimpleNamespace(stream_generate_answer=fake_stream_gen),
            predict_stream=fake_predict_stream,
            compress_history_if_needed=lambda h, s: (h, s),
            query_expander=None,
        )
        chat_svc = ChatService(self.store)
        sessions: dict = {}

        # 1) kb_source="personal"
        events = list(
            chat_svc.stream_events(
                model=model,
                sessions=sessions,
                session_lock=threading.Lock(),
                background_tasks=BackgroundTasks(),
                message="本地基线 BLEU 是多少",
                session_id="11111111-1111-1111-1111-111111111111",
                max_length=512,
                context_len=4096,
                temperature=0.2,
                kb_source="personal",
                personal_kb_service=self.pkb,
            )
        )
        done = [
            json.loads(line[6:])
            for line in events
            if line.startswith("data:") and '"type": "done"' in line
        ][-1]
        self.assertEqual(done["mode_id"], "personal_kb")
        self.assertEqual(done["sources"][0]["source"], "personal_kb")
        self.assertIn("29.4 BLEU", captured["gen_kwargs"]["history"][-1][0])

        # 2) kb_source="both"
        list(
            chat_svc.stream_events(
                model=model,
                sessions=sessions,
                session_lock=threading.Lock(),
                background_tasks=BackgroundTasks(),
                message="对比 WMT14 基线",
                session_id="11111111-1111-1111-1111-111111111111",
                max_length=512,
                context_len=4096,
                temperature=0.2,
                kb_source="both",
                personal_kb_service=self.pkb,
            )
        )
        self.assertIn("个人知识库补充参考", captured["predict_kwargs"]["memory_block"])

    def test_scoped_search_filters_at_recall_not_after_fusion(self):
        """指定 doc_ids 时过滤必须下推，否则别家片段挤满候选池会让目标文档召回为空。"""
        noise_ids = []
        for idx in range(20):
            note = self.pkb.create_note(
                None,
                title=f"缓存策略噪声 {idx}",
                content="## 缓存\n缓存 策略 缓存 策略 缓存 策略 缓存 策略 缓存 策略。",
                category="噪声",
            )
            noise_ids.append(note["doc_id"])
        target = self.pkb.create_note(
            None,
            title="目标笔记",
            content="## 缓存\n缓存 策略 只在这份文稿里出现一次。",
            category="目标",
        )

        scoped = self.pkb.search(None, "缓存 策略", top_k=3, doc_ids=[target["doc_id"]])
        self.assertTrue(scoped)
        self.assertEqual({hit["doc_id"] for hit in scoped}, {target["doc_id"]})

        unscoped = self.pkb.search(None, "缓存 策略", top_k=3)
        self.assertTrue(unscoped)
        # 不加限制时噪声文档应当占满候选，说明上面那次是真的靠下推过滤命中的
        self.assertTrue({hit["doc_id"] for hit in unscoped} & set(noise_ids))

    def test_personal_chat_reports_model_unavailable_instead_of_empty_answer(self):
        self.pkb.create_note(None, title="待答笔记", content="## 结论\n缓存命中率 90%。")
        chat_svc = ChatService(self.store)
        events = list(
            chat_svc.stream_events(
                model=SimpleNamespace(compress_history_if_needed=lambda h, s: (h, s), query_expander=None),
                sessions={},
                session_lock=threading.Lock(),
                background_tasks=BackgroundTasks(),
                message="缓存命中率多少",
                session_id="22222222-2222-2222-2222-222222222222",
                max_length=512,
                context_len=4096,
                temperature=0.2,
                kb_source="personal",
                personal_kb_service=self.pkb,
            )
        )
        payloads = [json.loads(line[6:]) for line in events if line.startswith("data:")]
        self.assertFalse(any(p.get("type") == "delta" for p in payloads))
        self.assertFalse(any(p.get("type") == "done" for p in payloads))
        errors = [p for p in payloads if p.get("type") == "error"]
        self.assertTrue(errors)
        self.assertEqual(errors[0]["error_code"], "MODEL_UNAVAILABLE")

    def test_mcp_reader_cache_reuses_parsed_reader_per_document(self):
        cache = _ReaderCache(ttl_seconds=60, max_entries=2)
        fake_reader = SimpleNamespace(doc_hash="a" * 32)
        with patch("app.mcp.server.DocumentReader", return_value=fake_reader) as ctor:
            first, first_lock = cache.acquire(object(), "a" * 32)
            second, second_lock = cache.acquire(object(), "A" * 32)
            self.assertIs(first, second)
            self.assertIs(first_lock, second_lock)
            self.assertEqual(ctor.call_count, 1)

            cache.acquire(object(), "b" * 32)
            self.assertEqual(ctor.call_count, 2)

    def test_mcp_exposes_personal_kb_tools(self):
        self.pkb.create_note(None, title="MCP 测试笔记", content="## 结论\n个人知识库可被外部 Agent 检索。")
        mcp = ChatSRMcpServer(
            SimpleNamespace(kb_service=MagicMock(), personal_kb_service=self.pkb, model=None)
        )
        tools_res = mcp.handle_payload({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert tools_res is not None
        names = {t["name"] for t in tools_res["result"]["tools"]}
        self.assertIn("list_personal_docs", names)
        self.assertIn("search_personal_kb", names)
        self.assertIn("create_personal_note", names)

        create_res = mcp.handle_payload(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "create_personal_note",
                    "arguments": {
                        "title": "MCP 新建笔记",
                        "content": "## 要点\n支持通过 MCP 写入个人知识库。",
                        "category": "实验记录",
                        "tags": ["MCP", "测试"],
                    },
                },
            }
        )
        assert create_res is not None
        self.assertFalse(create_res["result"]["isError"])
        created = json.loads(create_res["result"]["content"][0]["text"])
        self.assertEqual(created["document"]["title"], "MCP 新建笔记")

        search_res = mcp.handle_payload(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "search_personal_kb", "arguments": {"query": "外部 Agent 检索"}},
            }
        )
        assert search_res is not None
        data = json.loads(search_res["result"]["content"][0]["text"])
        self.assertEqual(data["count"], 1)


if __name__ == "__main__":
    unittest.main()
